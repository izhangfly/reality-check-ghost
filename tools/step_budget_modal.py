"""Modal fan-out for tools/step_budget.py: camera-path episodes with per-step phase/primitive tags, on GPU containers
(EGL rendering + the detector), RC_MODAL_PROCS episode processes per container, at most RC_MODAL_GPUS containers.

    RC_ENGINE=... RC_WEIGHTS_DIR=... RC_MODAL_GPU=L40S modal run tools/step_budget_modal.py \
        --jobs-file jobs.json --packs configs/fastener_tasks_v3,/abs/hl1 --eval-pack /abs/hl1 --out runs/sb_a.json
    ... --arms ";transit_adaptive=true"   # paired A/B: every job runs each arm back to back in one worker

jobs.json: [[task, seed, profile], ...]. Extra pack folders outside the repo are mounted under /packs/<name>.
Rows stream to <out>.jsonl; re-running with the same --out skips finished jobs.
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
WEIGHTS = Path(os.environ.get("RC_WEIGHTS_DIR", "/home/deploy/team/weights-kestrel-eb4a01b"))
EXTRA = [Path(p) for p in os.environ.get("RC_SB_EXTRA_PACKS", "").split(",") if p]
GPU = os.environ.get("RC_MODAL_GPU", "L40S") or None
STATE = os.environ.get("RC_SB_STATE", "perception")      # "truth": physics only (no rendering, CPU containers)
PROCS = int(os.environ.get("RC_MODAL_PROCS", "12"))
GPUS = int(os.environ.get("RC_MODAL_GPUS", "3"))
APP = os.environ.get("RC_SB_APP", "ghost-step-budget")

IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4", ".cache",
          "**/.cache", "notes"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.15.0", "torchvision==0.29.2",
                 index_url="https://download.pytorch.org/whl/cpu" if GPU is None else None)
    .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                 "scipy==1.18.1", "pyyaml==6.0.4", "ultralytics==8.4.216")
    .env({"RC_ENGINE": "/engine", "RC_WEIGHTS_DIR": "/weights", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "1",
          "MUJOCO_GL": "egl" if GPU else "osmesa", "PYOPENGL_PLATFORM": "egl" if GPU else "osmesa",
          "YOLO_OFFLINE": "1", "RC_SB_STATE": STATE,
          "RC_TEACHER_LEAN_S": os.environ.get("RC_TEACHER_LEAN_S", "175"),
          "RC_TEACHER_HOLD_S": os.environ.get("RC_TEACHER_HOLD_S", "250")})
    .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
    .add_local_dir(str(WEIGHTS), "/weights", ignore=IGNORE)
)
for _x in EXTRA:
    image = image.add_local_dir(str(_x), f"/packs/{_x.name}", ignore=IGNORE)
image = image.add_local_dir(str(ROOT), "/repo", ignore=IGNORE)

app = modal.App(APP, image=image)


def _remote_pack(p: str) -> str:
    if not p:
        return ""
    pp = Path(p)
    return f"/packs/{pp.name}" if pp.is_absolute() else f"/repo/{p}"


def _pool_init(packs, eval_pack, cfg):
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools", "/repo/submission/teacher"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import step_budget as sb
    sb.init_worker(packs, eval_pack, cfg, os.environ.get("RC_SB_STATE", "perception"))


def _pool_run(item):
    """One job under every arm, back to back in the same worker process (paired: same container, same GPU)."""
    import step_budget as sb
    job, arms = item
    out = []
    for ai, cfg in enumerate(arms):
        try:
            r = sb.run_job(job, cfg)
        except Exception as exc:  # noqa: BLE001
            import traceback
            r = {"task": job[0], "seed": job[1], "profile": job[2], "error": f"worker {exc!r}",
                 "trace": traceback.format_exc()[-1500:], "points": 0.0, "success": False, "steps": 0}
        r["arm"], r["cfg"] = ai, cfg
        r["host"] = os.uname().nodename
        out.append(r)
    return out


@app.function(cpu=float(PROCS + 2), memory=int(os.environ.get("RC_SB_MEM_PER_PROC", "3584")) * PROCS, timeout=4 * 3600, gpu=GPU, max_containers=GPUS)
def batch(jobs: list, packs: str, eval_pack: str, arms: list):
    from multiprocessing import get_context
    with get_context("spawn").Pool(PROCS, initializer=_pool_init, initargs=(packs, eval_pack, arms[0]),
                                   maxtasksperchild=6) as pool:
        for rows in pool.imap_unordered(_pool_run, [(j, arms) for j in jobs]):
            yield rows


@app.local_entrypoint()
def main(jobs_file: str, packs: str = "", eval_pack: str = "", arms: str = "", out: str = ""):
    """--arms: TeacherConfig override strings separated by ';' (arm 0 first), e.g. ";transit_adaptive=true"."""
    import queue
    import threading
    jobs = json.loads(Path(jobs_file).read_text())
    rpacks = ",".join(_remote_pack(p) for p in packs.split(",")) if packs else ""
    reval = _remote_pack(eval_pack)
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    jl = path.with_suffix(".jsonl")
    done = {}
    if jl.exists():
        for line in jl.read_text().splitlines():
            r = json.loads(line)
            done[(r["task"], int(r["seed"]), r.get("profile", "public"), int(r.get("arm", 0)))] = r
    arm_list = arms.split(";") if arms else [""]
    todo = [j for j in jobs if any((j[0], int(j[1]), j[2], a) not in done for a in range(len(arm_list)))]
    print(f"[sb] {len(jobs)} jobs ({len(todo)} to run), arms={arm_list!r}, gpu={GPU}, x{GPUS} containers x{PROCS} procs, "
          f"engine={ENGINE}, weights={WEIGHTS}, packs={rpacks}", flush=True)
    t0 = time.time()
    q: queue.Queue = queue.Queue()
    order = sorted(todo, key=lambda j: (j[2] != "eval", j[0], j[1]))
    nch = GPUS * int(os.environ.get("RC_SB_CHUNKS_PER_GPU", "4"))     # more calls than containers: the tail balances
    chunks = [order[i::nch] for i in range(nch)]

    def pump(chunk):
        try:
            for rows in batch.remote_gen(chunk, rpacks, reval, arm_list):
                q.put(rows)
        except Exception as exc:  # noqa: BLE001
            q.put(exc)
        q.put(None)
    threads = [threading.Thread(target=pump, args=(c,), daemon=True) for c in chunks if c]
    for t in threads:
        t.start()
    left = len(threads)
    with jl.open("a") as fh:
        while left:
            r = q.get()
            if r is None:
                left -= 1
                continue
            if isinstance(r, Exception):
                print(f"[sb] container error: {r!r}", flush=True)
                continue
            for x in r:
                done[(x["task"], int(x["seed"]), x.get("profile", "public"), int(x.get("arm", 0)))] = x
                fh.write(json.dumps(x, default=str) + "\n")
            fh.flush()
            print(f"[sb] {len(done):4d} {r[0]['task']:28s} s{r[0]['seed']} {r[0].get('profile', ''):6s} " + " | ".join(
                f"a{x.get('arm')} {'OK ' if x.get('success') else 'no '}{x.get('points', 0):6.1f} {x.get('steps', 0):4d}st "
                f"Q {x.get('quality')} {x.get('end_reason', '')} {x.get('error', '')}" for x in r), flush=True)
    rows = list(done.values())
    n_ok = sum(bool(r.get("success")) for r in rows)
    print(f"[sb] DONE {n_ok}/{len(rows)} success, mean "
          f"{sum(float(r.get('points') or 0) for r in rows) / max(1, len(rows)):.2f} pts, {time.time() - t0:.0f} s",
          flush=True)
