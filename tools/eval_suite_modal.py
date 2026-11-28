"""Modal fan-out for the hidden-like suite (tools/eval_suite_fastener.py): one container call per (task, seed, profile)
job of a pack's meta/jobs.json, through the judged-like package path, with the suite's diagnostics.

    modal run tools/eval_suite_modal.py --state perception --pack configs/fastener_tasks_hl1
    modal run tools/eval_suite_modal.py --state truth --pack configs/fastener_tasks_hl1 --limit 8
    modal run tools/eval_suite_modal.py --pack configs/judged_like_v1/build/jlv1_w20 --jobs JOBS.json   # jl-run
    RC_MODAL_GPU=L40S modal run tools/eval_suite_modal.py --state perception --limit 8     # EGL on a GPU

The image bakes RC_ENGINE (default: the event pack f864e36, team default tool mount 7pi/8), RC_WEIGHTS_DIR (the
det_real_v2 snapshot, kestrel-loop@eb4a01b) and this working tree. Rows stream to <out>.jsonl as they finish, so a
cut run keeps its results (re-running with the same --out skips finished jobs).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
# #120: the engine is never guessed (RC_ENGINE must be the 60b22ac / b19c5a6 pack engine), the image carries the judged
# policy-side pins (rc-policy v13 lock, as PR #102; RC_MODAL_PINS=legacy = the old image) and RC_TIME_SCALE (default 5:
# tools/eval_timing.py scales the package's compute guards; the harness is 3-7x slower than the judge's GPU).
ENGINE = Path(os.environ.get("RC_ENGINE") or "/nonexistent-set-RC_ENGINE")
if modal.is_local() and (ROOT / "tools" / "eval_timing.py").is_file():   # not in spawned container workers
    sys.path.insert(0, str(ROOT / "tools"))
    import eval_timing as _et
    ENGINE_SHA = _et.require_engine(str(ENGINE))
    TIME_SCALE = repr(_et.scale())
else:
    ENGINE_SHA, TIME_SCALE = os.environ.get("RC_ENGINE_PUBLISHED_FROM", ""), os.environ.get("RC_TIME_SCALE", "5")
WEIGHTS = Path(os.environ.get("RC_WEIGHTS_DIR", "/home/deploy/team/weights-kestrel-eb4a01b"))
GPU = os.environ.get("RC_MODAL_GPU", "") or None
# a comma list is a fallback list (Modal schedules the first type with capacity), e.g. "L40S,A10G,L4"
GPU_SPEC = (GPU.split(",") if GPU and "," in GPU else GPU)
CPU = float(os.environ.get("RC_MODAL_CPU", "2"))
MAXC = int(os.environ.get("RC_MODAL_MAX", "100"))
# GPU batch mode (RC_MODAL_GPU set): one container per chunk of jobs, RC_MODAL_PROCS episode processes sharing one GPU
# (EGL rendering + the detector), at most RC_MODAL_GPUS containers.
PROCS = int(os.environ.get("RC_MODAL_PROCS", "12"))
GPUS = int(os.environ.get("RC_MODAL_GPUS", "4"))

IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4", ".cache",
          "**/.cache", "notes"]

_PINS = {"judged": dict(torch="2.14.1", torchvision="0.29.1", numpy="2.2.6",
                        cv="opencv-contrib-python-headless==4.13.0.92"),
         "legacy": dict(torch="2.15.0", torchvision="0.29.2", numpy="2.5.5", cv="opencv-python-headless==5.1.0.95")}
_pin = _PINS[os.environ.get("RC_MODAL_PINS", "judged")]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install(f"torch=={_pin['torch']}", f"torchvision=={_pin['torchvision']}",
                 index_url="https://download.pytorch.org/whl/cpu" if GPU is None else None)
    .pip_install("mujoco==4.0.1", f"numpy=={_pin['numpy']}", _pin["cv"], "pillow==13.0.0",
                 "scipy==1.18.1", "pyyaml==6.0.4", "ultralytics==8.4.216")
    .run_commands("pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python "
                  "opencv-contrib-python-headless", f"pip install --no-deps {_pin['cv']}",
                  "python -c \"import cv2, numpy, torch; print('pins', cv2.__version__, numpy.__version__, torch.__version__)\"")
    .env({"RC_ENGINE": "/engine", "RC_WEIGHTS_DIR": "/weights", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "2",
          "MUJOCO_GL": "egl" if GPU else "osmesa", "PYOPENGL_PLATFORM": "egl" if GPU else "osmesa",
          "YOLO_OFFLINE": "1", "RC_TIME_SCALE": TIME_SCALE, "RC_ENGINE_PUBLISHED_FROM": ENGINE_SHA})
    .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
    .add_local_dir(str(WEIGHTS), "/weights", ignore=IGNORE)
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)

# a distinct app name per fan-out (jl-run sets one per round/arm/pack), so stopping one run never stops another
app = modal.App(os.environ.get("RC_MODAL_APP", "ghost-hl-suite"), image=image)
_READY: dict = {}


@app.function(cpu=CPU, memory=6144, timeout=2400, gpu=GPU_SPEC, max_containers=MAXC, retries=1)
def episode(job: list, state: str, pack: str, cfg: str, stress: float = 0.0, perturb: str = "") -> dict:
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools", "/repo/submission/teacher"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import eval_suite_fastener as s
    key = (state, pack, cfg, stress, perturb)
    if _READY.get("key") != key:
        s.init_worker(state, pack, True, cfg, stress, perturb)
        _READY["key"] = key
    r = s.run_job(job)
    r["host"] = os.uname().nodename
    r["gpu"] = GPU or "cpu"
    return r


def _pool_init(state, pack, cfg, stress=0.0, perturb=""):
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools", "/repo/submission/teacher"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import eval_suite_fastener as s
    s.init_worker(state, pack, True, cfg, stress, perturb)


def _pool_run(job):
    import eval_suite_fastener as s
    try:
        r = s.run_job(job)
    except Exception as exc:  # noqa: BLE001
        r = {"task": job[0], "seed": job[1], "profile": job[2], "error": f"worker {exc!r}", "points": 0.0,
             "success": False, "steps": 0}
    r["host"] = os.uname().nodename
    r["gpu"] = GPU or "cpu"
    return r


@app.function(cpu=float(PROCS + 2), memory=4096 * PROCS, timeout=86400 // 4, gpu=GPU_SPEC, max_containers=GPUS)
def batch(jobs: list, state: str, pack: str, cfg: str, stress: float = 0.0, perturb: str = ""):
    """Several episodes at once on one GPU container (a spawn pool of PROCS workers); yields rows as they finish."""
    from multiprocessing import get_context
    with get_context("spawn").Pool(PROCS, initializer=_pool_init, initargs=(state, pack, cfg, stress, perturb),
                                   maxtasksperchild=8) as pool:
        for r in pool.imap_unordered(_pool_run, jobs):
            yield r


@app.local_entrypoint()
def main(state: str = "perception", pack: str = "configs/fastener_tasks_hl1", limit: int = 0, tasks: str = "",
         every: int = 1, cfg: str = "", stress: float = 0.0, perturb: str = "", seeds: str = "",
         profile: str = "public", jobs: str = "",
         out: str = ""):
    if jobs:                      # an explicit job list [[task, seed, profile], ...] (tools/judged_like.py jl-run)
        jobs = json.loads((ROOT / jobs).read_text())
    elif seeds:                     # any task pack: every task x these seeds on one profile (public | eval = wide)
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(ROOT / "tools"))
        from eval_fastener import parse_seeds
        from tools.fastener_pack import pack_ids
        ids = tasks.split(",") if tasks and not pack else pack_ids(ROOT / pack)
        jobs = [[t, s, profile] for t in ids for s in parse_seeds(seeds)]
    else:
        jobs = json.loads((ROOT / pack / "meta" / "jobs.json").read_text())
    jobs = [list(j) for j in jobs]
    if tasks and pack:
        jobs = [j for j in jobs if j[0] in tasks.split(",")]
    jobs = jobs[::every]
    if limit:
        jobs = jobs[:limit]
    path = Path(out or f"/home/deploy/team/hl_runs/hl_{state}_{int(time.time())}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    jl = path.with_suffix(".jsonl")
    done = {}
    if jl.exists():
        for line in jl.read_text().splitlines():
            r = json.loads(line)
            done[(r["task"], int(r["seed"]), r.get("profile", "public"))] = r
    todo = [j for j in jobs if (j[0], int(j[1]), j[2]) not in done]
    print(f"[hl-modal] {len(jobs)} jobs ({len(todo)} to run), state={state}, pack={pack}, gpu={GPU or 'cpu'}, "
          f"cpu={CPU}, engine={ENGINE}, weights={WEIGHTS}", flush=True)
    t0 = time.time()
    def stream():
        if GPU is None:
            yield from episode.map(todo, kwargs={"state": state, "pack": pack, "cfg": cfg, "stress": stress, "perturb": perturb},
                                   order_outputs=False,
                                   return_exceptions=True)
            return
        import queue
        import threading
        q: queue.Queue = queue.Queue()
        # longest-first by a cheap proxy (multi-goal / harder profile first) then round-robin into GPUS chunks
        order = sorted(todo, key=lambda j: (j[2] != "eval", j[0]))
        chunks = [order[i::GPUS] for i in range(GPUS)]

        def pump(chunk):
            try:
                for r in batch.remote_gen(chunk, state, pack, cfg, stress, perturb):
                    q.put(r)
            except Exception as exc:  # noqa: BLE001
                q.put(exc)
            q.put(None)
        threads = [threading.Thread(target=pump, args=(c,), daemon=True) for c in chunks if c]
        for t in threads:
            t.start()
        left = len(threads)
        while left:
            r = q.get()
            if r is None:
                left -= 1
                continue
            yield r

    with jl.open("a") as fh:
        for r in stream():
            if isinstance(r, Exception):
                print(f"[hl-modal] container error: {r!r}", flush=True)
                continue
            done[(r["task"], int(r["seed"]), r.get("profile", "public"))] = r
            fh.write(json.dumps(r, default=str) + "\n")
            fh.flush()
            print(f"[hl] {len(done):4d} {r['task']:28s} s{r['seed']} {r.get('profile', ''):6s} "
                  f"{'OK ' if r.get('success') else 'no '} {r.get('points', 0):6.1f} pts {r.get('steps', 0):4d} st "
                  f"wall {r.get('wall_s')} s act {r.get('act_total_s')} s {r.get('error', '')}", flush=True)
    rows = list(done.values())
    n_ok = sum(bool(r.get("success")) for r in rows)
    mean = sum(float(r.get("points") or 0) for r in rows) / max(len(rows), 1)
    walls = sorted(float(r.get("wall_s") or 0) for r in rows)
    print(f"[hl-modal] DONE {n_ok}/{len(rows)} success, mean {mean:.1f} pts, wall median "
          f"{walls[len(walls) // 2] if walls else 0:.0f} s, run {time.time() - t0:.0f} s", flush=True)
    path.write_text(json.dumps({"episodes": rows, "args": {"state": state, "pack": pack, "gpu": GPU or "cpu",
                                                          "cpu": CPU, "cfg": cfg, "stress": stress, "perturb": perturb, "engine": str(ENGINE),
                                                          "weights": str(WEIGHTS)}}, indent=1, default=str))
    print("wrote", path)
