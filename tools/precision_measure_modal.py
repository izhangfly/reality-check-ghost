"""RC_PRECISION truth measurement / paired arms on Modal GPU, in-process (tools/eval_teacher_submission.py,
perception state, the package's own teacher) with tools/precision_hooks.py truth logging.

    RC_ENGINE=.../engine RC_WEIGHTS_DIR=.../weights modal run tools/precision_measure_modal.py --spec S.json --out P

S.json: {"pack": "/abs/census_one", "arms": {"off": "", "on": "precision=True"},
         "jobs": [["bolt_and_nut_to_fixture", 9100000, "public"], ...]}
Rows stream to P.<arm>.jsonl; finished (arm, task, seed, profile) rows are skipped on a re-run."""
from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ["RC_ENGINE"])
WEIGHTS = Path(os.environ["RC_WEIGHTS_DIR"])
PACK = Path(os.environ.get("RC_PACK", "/pack"))
GPU = os.environ.get("RC_MODAL_GPU", "L40S")
PROCS = int(os.environ.get("RC_MODAL_PROCS", "10"))
GPUS = int(os.environ.get("RC_MODAL_GPUS", "4"))
IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4", ".cache",
          "**/.cache", "notes", "portal"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.15.0", "torchvision==0.29.2")
    .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                 "scipy==1.18.1", "pyyaml==6.0.4", "ultralytics==8.4.216")
    .env({"RC_ENGINE": "/engine", "RC_WEIGHTS_DIR": "/weights", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "2",
          "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "YOLO_OFFLINE": "1",
          "RC_ENGINE_PUBLISHED_FROM": os.environ.get("RC_ENGINE_PUBLISHED_FROM", "")})
    .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
    .add_local_dir(str(WEIGHTS), "/weights", ignore=IGNORE)
    .add_local_dir(str(PACK), "/pack", ignore=IGNORE)
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)
app = modal.App(os.environ.get("RC_APP_NAME", "tng-precision"), image=image)


def _paths():
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools", "/repo/submission/teacher"):
        if p not in sys.path:
            sys.path.insert(0, p)


def _pool_init(profile, cfg):
    _paths()
    import eval_teacher_submission as m
    m._init("perception", "/pack", True, cfg=cfg, profile=profile)
    import precision_hooks
    precision_hooks.install()


def _pool_run(job):
    _paths()
    import traceback
    import eval_teacher_submission as m
    import precision_hooks
    precision_hooks.reset()
    task, seed, profile = job
    try:
        r = m.run_one((task, int(seed), True))
    except Exception as exc:  # noqa: BLE001
        r = {"task": task, "seed": int(seed), "error": repr(exc), "trace": traceback.format_exc()[-1500:],
             "points": 0.0, "success": False, "steps": 0}
    r["profile"] = profile
    try:
        r["prec"] = precision_hooks.collect(m._W["cell"].env)
    except Exception as exc:  # noqa: BLE001
        r["prec"] = {"error": repr(exc)}
    for k in ("phases", "phase_errors"):
        r.pop(k, None)
    return r


@app.function(cpu=float(PROCS + 2), memory=4096 * PROCS, timeout=7200, gpu=GPU, max_containers=GPUS)
def batch(jobs: list, arms: dict):
    from multiprocessing import get_context
    _paths()
    for profile in sorted({j[2] for j in jobs}):
        sub = [j for j in jobs if j[2] == profile]
        for arm, cfg in arms.items():
            with get_context("spawn").Pool(PROCS, initializer=_pool_init, initargs=(profile, cfg),
                                           maxtasksperchild=6) as pool:
                for r in pool.imap_unordered(_pool_run, sub):
                    r["arm"] = arm
                    yield r


@app.local_entrypoint()
def main(spec: str, out: str):
    sp = json.loads(Path(spec).read_text())
    arms, jobs = sp["arms"], sp["jobs"]
    files = {a: Path(f"{out}.{a}.jsonl") for a in arms}
    done = set()
    for a, f in files.items():
        if f.exists():
            for line in f.read_text().splitlines():
                r = json.loads(line)
                done.add((a, r["task"], int(r["seed"]), r.get("profile")))
    todo = [j for j in jobs if any((a, j[0], int(j[1]), j[2]) not in done for a in arms)]
    print(f"[prec] {len(jobs)} jobs x {len(arms)} arms ({len(todo)} to run) gpu={GPU} x{GPUS}", flush=True)
    order = sorted(todo, key=lambda j: (j[2], j[0], j[1]))
    chunks = [order[i::GPUS] for i in range(GPUS)]
    q: queue.Queue = queue.Queue()

    def pump(chunk):
        try:
            for r in batch.remote_gen(chunk, arms):
                q.put(r)
        except Exception as exc:  # noqa: BLE001
            q.put(exc)
        q.put(None)
    threads = [threading.Thread(target=pump, args=(c,), daemon=True) for c in chunks if c]
    for t in threads:
        t.start()
    left, n, t0 = len(threads), 0, time.time()
    fhs = {a: f.open("a") for a, f in files.items()}
    while left:
        r = q.get()
        if r is None:
            left -= 1
            continue
        if isinstance(r, Exception):
            print(f"[prec] container error: {r!r}", flush=True)
            continue
        key = (r["arm"], r["task"], int(r["seed"]), r.get("profile"))
        if key in done:
            continue
        done.add(key)
        fhs[r["arm"]].write(json.dumps(r, default=str) + "\n")
        fhs[r["arm"]].flush()
        n += 1
        print(f"[prec] {n:4d} {r['arm']:4s} {r['task']:34s} s{r['seed']} {r.get('profile', ''):6s} "
              f"{'OK ' if r.get('success') else 'no '} {float(r.get('points') or 0):6.1f} {int(r.get('steps') or 0):4d} "
              f"q={r.get('quality')} {r.get('quality_limit')} {r.get('error', '')}", flush=True)
    print(f"[prec] DONE {n} rows in {time.time() - t0:.0f} s", flush=True)
