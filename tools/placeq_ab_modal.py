"""(#120 placement precision: + placeq_hooks diagnostics) Paired multi-arm A/B on Modal GPU: every (pack, task, seed, profile) job runs under EVERY arm (TeacherConfig
override string) in the SAME container, so arms share host, GPU type and rendering stack.

    RC_ENGINE=... RC_WEIGHTS_DIR=... modal run tools/ab_pair_modal.py --spec SPEC.json --out OUT_PREFIX

SPEC.json: {"arms": {"base": "laydown_cap=2", "on": "laydown_cap=2,two_goal=True"},
            "jobs": [["configs/fastener_tasks_hl1", "tr022_nut_pocket", 2700, "public"], ...]}
Rows stream to OUT_PREFIX.<arm>.jsonl (re-running skips finished (task, seed, profile, arm) rows).
"""
from __future__ import annotations

import json
import os
import sys
import threading
import queue
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ["RC_ENGINE"])
WEIGHTS = Path(os.environ["RC_WEIGHTS_DIR"])
GPU = os.environ.get("RC_MODAL_GPU", "L40S")
GPU_SPEC = GPU.split(",") if "," in GPU else GPU
PROCS = int(os.environ.get("RC_MODAL_PROCS", "12"))
GPUS = int(os.environ.get("RC_MODAL_GPUS", "4"))
IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4", ".cache",
          "**/.cache", "notes"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.15.0", "torchvision==0.29.2")
    .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                 "scipy==1.18.1", "pyyaml==6.0.4", "ultralytics==8.4.216")
    .env({"RC_ENGINE": "/engine", "RC_WEIGHTS_DIR": "/weights", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "2",
          "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "YOLO_OFFLINE": "1"})
    .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
    .add_local_dir(str(WEIGHTS), "/weights", ignore=IGNORE)
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)
app = modal.App(os.environ.get("RC_APP_NAME", "alex-placeq-ab"), image=image)


def _paths():
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools", "/repo/submission/teacher"):
        if p not in sys.path:
            sys.path.insert(0, p)


def _pool_init(pack, cfg):
    _paths()
    import eval_suite_fastener as s
    s.init_worker("perception", pack, True, cfg, 0.0, "")
    import placeq_hooks
    placeq_hooks.install()


def _pool_run(job):
    _paths()
    import eval_suite_fastener as s
    import traceback
    import placeq_hooks
    placeq_hooks.reset()
    try:
        r = s.run_job(job)
    except Exception as exc:  # noqa: BLE001
        r = {"task": job[0], "seed": int(job[1]), "profile": job[2], "error": repr(exc),
             "trace": traceback.format_exc()[-1500:], "points": 0.0, "success": False, "steps": 0}
    r["host"] = os.uname().nodename
    try:
        r["pq"] = placeq_hooks.collect(s._S["mod"]._W["cell"].env)
    except Exception as exc:  # noqa: BLE001
        r["pq"] = {"error": repr(exc)}
    for k in ("events", "phase_errors", "plan"):      # keep rows small
        r.pop(k, None)
    return r


@app.function(cpu=float(PROCS + 2), memory=4096 * PROCS, timeout=7200, gpu=GPU_SPEC, max_containers=GPUS)
def batch(jobs: list, arms: dict):
    from multiprocessing import get_context
    _paths()
    packs = sorted({j[0] for j in jobs})
    for pack in packs:
        sub = [[j[1], j[2], j[3]] for j in jobs if j[0] == pack]
        for arm, cfg in arms.items():
            with get_context("spawn").Pool(PROCS, initializer=_pool_init, initargs=(pack, cfg),
                                           maxtasksperchild=8) as pool:
                for r in pool.imap_unordered(_pool_run, sub):
                    r["arm"], r["pack"] = arm, pack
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
                done.add((a, r["task"], int(r["seed"]), r.get("profile", "public")))
    todo = [j for j in jobs if any((a, j[1], int(j[2]), j[3]) not in done for a in arms)]
    print(f"[pq] {len(jobs)} jobs x {len(arms)} arms ({len(todo)} jobs to run) gpu={GPU} x{GPUS} procs={PROCS}",
          flush=True)
    # spread tasks across containers (round-robin over a task-sorted list)
    order = sorted(todo, key=lambda j: (j[3] != "eval", j[1], j[2]))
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
            print(f"[pq] container error: {r!r}", flush=True)
            continue
        key = (r["arm"], r["task"], int(r["seed"]), r.get("profile", "public"))
        if key in done:
            continue
        done.add(key)
        fhs[r["arm"]].write(json.dumps(r, default=str) + "\n")
        fhs[r["arm"]].flush()
        n += 1
        print(f"[pq] {n:4d} {r['arm']:6s} {r['task']:30s} s{r['seed']} {r.get('profile', ''):6s} "
              f"{'OK ' if r.get('success') else 'no '} {float(r.get('points') or 0):6.1f} {int(r.get('steps') or 0):4d} st "
              f"{r.get('end_reason', '')} {r.get('error', '')}", flush=True)
    print(f"[pq] DONE {n} rows in {time.time() - t0:.0f} s", flush=True)
