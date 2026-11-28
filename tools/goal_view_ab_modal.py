"""Paired camera-path A/B of the goal-view cross-check: every job runs with RC_GOAL_VIEWS off AND on in the same
worker process of the same GPU container (cross-container re-runs flip ~27% of pairs; same-container SD 3.9).

    MODAL_PROFILE=... RC_MODAL_GPU=L40S modal run tools/goal_view_ab_modal.py \
        --pack configs/fastener_tasks_hl1 --jobs-file hl1_jobs.json --out /tmp/ab_hl1.jsonl

One GPU container per pack chunk (RC_MODAL_PROCS episode processes sharing the GPU). Rows: {task, seed, profile,
off: <eval_suite row>, on: <eval_suite row>}. Arm order alternates by job so neither arm always runs first.
Needs PR #55's tools/eval_suite_fastener.py.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ.get("RC_ENGINE", "/home/deploy/team/pack-60b22ac/x/reality-check-practice/engine"))
WEIGHTS = Path(os.environ.get("RC_WEIGHTS_DIR", "/home/deploy/team/weights-det-real-v3/det_real_v3"))
GPU = os.environ.get("RC_MODAL_GPU", "L40S")
GPU_SPEC = GPU.split(",") if "," in GPU else GPU          # a fallback list: the first type with capacity
PROCS = int(os.environ.get("RC_MODAL_PROCS", "20"))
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
app = modal.App(os.environ.get("RC_MODAL_APP", "alex-goalview-ab"), image=image)


def _paths():
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools", "/repo/submission/teacher"):
        if p not in sys.path:
            sys.path.insert(0, p)


def _pool_init(pack):
    _paths()
    import eval_suite_fastener as s
    s.init_worker("perception", pack, True)


def _arm(job, on: bool) -> dict:
    import eval_suite_fastener as s
    import policy.teacher as T
    T.GOAL_VIEWS = on
    try:
        from ghost import perception
        if perception._EST is not None:
            perception._EST.__dict__.pop("_measure_kit", None)
    except Exception:  # noqa: BLE001
        pass
    try:
        return s.run_job(job)
    except Exception as exc:  # noqa: BLE001
        return {"task": job[0], "seed": job[1], "profile": job[2], "error": f"worker {exc!r}", "points": 0.0,
                "success": False, "steps": 0}


def _pool_run(job):
    import zlib
    first_on = zlib.crc32(f"{job[0]}:{job[1]}".encode()) % 2 == 1
    out = {"task": job[0], "seed": int(job[1]), "profile": job[2], "first": "on" if first_on else "off",
           "host": os.uname().nodename}
    for on in ((True, False) if first_on else (False, True)):
        out["on" if on else "off"] = _arm(job, on)
    return out


@app.function(cpu=float(PROCS + 2), memory=4096 * PROCS, timeout=6 * 3600, gpu=GPU_SPEC, max_containers=8)
def batch(jobs: list, pack: str):
    from multiprocessing import get_context
    _paths()
    with get_context("spawn").Pool(PROCS, initializer=_pool_init, initargs=(pack,), maxtasksperchild=6) as pool:
        for r in pool.imap_unordered(_pool_run, jobs):
            yield r


@app.local_entrypoint()
def main(pack: str = "configs/fastener_tasks_hl1", jobs_file: str = "", chunks: int = 1, out: str = "/tmp/gv_ab.jsonl"):
    import queue
    import threading
    jobs = json.loads(Path(jobs_file).read_text())
    path = Path(out)
    done = set()
    if path.exists():
        done = {(r["task"], int(r["seed"]), r["profile"]) for r in map(json.loads, path.read_text().splitlines())}
    todo = [j for j in jobs if (j[0], int(j[1]), j[2]) not in done]
    print(f"[gv-ab] {len(jobs)} jobs, {len(todo)} to run, pack={pack!r}, gpu={GPU} x{chunks}, procs={PROCS}", flush=True)
    q: queue.Queue = queue.Queue()

    def pump(chunk):
        try:
            for r in batch.remote_gen(chunk, pack):
                q.put(r)
        except Exception as exc:  # noqa: BLE001
            q.put(exc)
        q.put(None)
    parts = [todo[i::chunks] for i in range(chunks)]
    threads = [threading.Thread(target=pump, args=(c,), daemon=True) for c in parts if c]
    for t in threads:
        t.start()
    left, n, t0 = len(threads), 0, time.time()
    with path.open("a") as fh:
        while left:
            r = q.get()
            if r is None:
                left -= 1
                continue
            if isinstance(r, Exception):
                print(f"[gv-ab] container error {r!r}", flush=True)
                continue
            fh.write(json.dumps(r, default=str) + "\n")
            fh.flush()
            n += 1
            a, b = r["off"], r["on"]
            print(f"[gv-ab] {n:4d} {r['task']:28s} s{r['seed']} {r['profile']:6s} off {a.get('points', 0):6.1f} "
                  f"on {b.get('points', 0):6.1f} {b.get('plan_notes') or ''} {a.get('error', '')}{b.get('error', '')}",
                  flush=True)
    print(f"[gv-ab] DONE {n} in {time.time() - t0:.0f} s", flush=True)
