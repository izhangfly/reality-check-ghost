"""Integration matrix on Modal (issue #58): every job of configs/integration_suite_v1.json for each named arm, on the
camera path, all arms in ONE app.

    IM_ARMS=BASE,P43,P17 modal run tools/intmatrix_modal.py
    IM_ARMS=BASE modal run tools/intmatrix_modal.py --limit 12         # smoke

GPU batch mode (default IM_GPU=L40S): one call = one chunk of one arm's jobs, run by a spawn pool of IM_PROCS episode
processes sharing the GPU (EGL rendering + detector); at most IM_GPUS containers. IM_GPU="" = CPU (OSMesa), one
episode per call (about 15x slower per step).

The image holds: the engine (IM_ENGINE, default 60b22ac), this tree as the FIXED harness (tools/eval_teacher_submission
run_one, rc/sim, official engine limits; its own submission/ is left out), the hash-checked suite task files
($IM_ROOT/suite, `tools/intmatrix.py materialise`), each arm's built judged package ($IM_ROOT/pkgs/<arm>,
`tools/intmatrix.py arm <arm>`) and the detector weights the arm names. Rows stream to $IM_ROOT/runs/<arm>.jsonl; a
re-run skips finished (task, seed, profile) keys.

Compute-guard emulation: the package's per-episode compute guards (PR #53: RC_TEACHER_LEAN_S 35 s, RC_TEACHER_HOLD_S
50 s) count wall time inside act(). Our harness computes ~IM_ACT_SCALE (5x: 12 episode processes per GPU, act
15-40 ms mean) slower per /act than the judged runner
(leaderboard: p50 3 ms, p95 8 ms), so both are scaled by IM_ACT_SCALE for every arm (a no-op for arms without them).
"""
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
IM = Path(os.environ.get("IM_ROOT", "/home/deploy/team/intmatrix"))
ENGINE = Path(os.environ.get("IM_ENGINE", "/home/deploy/team/pack-60b22ac/x/reality-check-practice/engine"))
# the module is imported again inside each container and each spawned pool worker: no local files there
LOCAL = modal.is_local() and (ROOT / "configs" / "integration_arms_v1.json").is_file()
ARMS_CFG = (json.loads((ROOT / "configs" / "integration_arms_v1.json").read_text()) if LOCAL
            else {"arms": [], "weights": {}})
ARMS = [a for a in os.environ.get("IM_ARMS", "BASE").split(",") if a] if LOCAL else []
GPU = os.environ.get("IM_GPU", "L40S") or None
GPU_SPEC = GPU.split(",") if GPU and "," in GPU else GPU
PROCS = int(os.environ.get("IM_PROCS", "12"))
GPUS = int(os.environ.get("IM_GPUS", "6"))
CHUNK = int(os.environ.get("IM_CHUNK", "36"))
ACT_SCALE = float(os.environ.get("IM_ACT_SCALE", "5"))
IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4", ".cache",
          "**/.cache", "notes", "submission", "portal", "configs/planner_stress", "configs/fastener_corpus_v1.json"]

_by = {a["name"]: a for a in ARMS_CFG["arms"]}
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.15.0", "torchvision==0.29.2",
                 index_url="https://download.pytorch.org/whl/cpu" if GPU is None else None)
    .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                 "scipy==1.18.1", "pyyaml==6.0.4", "ultralytics==8.4.216")
    .env({"RC_ENGINE": "/engine", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "2",
          "MUJOCO_GL": "egl" if GPU else "osmesa", "PYOPENGL_PLATFORM": "egl" if GPU else "osmesa",
          "YOLO_OFFLINE": "1", "RC_TEACHER_LEAN_S": str(35 * ACT_SCALE), "RC_TEACHER_HOLD_S": str(50 * ACT_SCALE)})
    .add_local_dir(str(ENGINE), "/engine", ignore=[".git", "**/__pycache__"], copy=True)
    .add_local_dir(str(IM / "suite"), "/suite", copy=True)
)
for w in sorted({_by[a]["weights"] for a in ARMS}):
    image = image.add_local_dir(ARMS_CFG["weights"][w], f"/weights/{w}", ignore=["**/*.mp4"], copy=True)
for a in ARMS:
    image = image.add_local_dir(str(IM / "pkgs" / a), f"/pkgs/{a}", ignore=["**/__pycache__"])
image = image.add_local_dir(str(ROOT), "/harness", ignore=IGNORE)

app = modal.App("ghost-intmatrix", image=image)
_W: dict = {}


def _setup(arm: str, weights: str, cfg: str) -> None:
    """Per process: the harness's cell + the arm's package on sys.path + both stand-in packs + the wide profile."""
    os.environ["RC_WEIGHTS_DIR"] = f"/weights/{weights}"
    os.chdir("/harness")
    for p in ("/harness", "/harness/tools"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import eval_teacher_submission as m
    sys.path[:] = [p for p in sys.path if not p.startswith("/harness/submission")]
    sys.path.insert(0, f"/pkgs/{arm}")
    m._init("perception", "", True, "official", False, cfg)
    from tools.fastener_pack import register_pack
    register_pack("/suite/v3")
    register_pack("/suite/v4")
    from rc_engine.tasks import variation
    variation.load_eval_profile("/suite/v4")
    import policy.teacher as pt
    assert pt.__file__.startswith(f"/pkgs/{arm}/"), pt.__file__
    try:
        import subprocess
        dev = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=20).stdout.strip().splitlines()[0]
    except Exception:  # noqa: BLE001
        dev = "cpu"
    _W.update(m=m, arm=arm, weights=weights, cfg=cfg, dev=dev)


def _episode(job: list) -> dict:
    import traceback
    task, seed, profile = job[0], int(job[1]), job[2]
    m = _W["m"]
    cell = m._W["cell"]
    base = {"task": task, "seed": seed, "profile": profile, "arm": _W["arm"], "weights": _W["weights"],
            "cfg": _W["cfg"], "host": os.uname().nodename, "gpu": _W.get("dev", GPU or "cpu")}
    t0 = time.time()
    try:
        cell._get(task).profile = profile
        r = m.run_one((task, seed, False))
        env = cell.env
        r["profile_played"] = getattr(getattr(env, "episode", None), "profile", None)
        ps = r.get("protective_stop") or getattr(env, "protective_stop", None)
        r["protective_stop"] = dict(ps) if ps else None
    except Exception as exc:  # noqa: BLE001
        r = {"points": 0.0, "success": False, "steps": 0, "error": f"harness {exc!r}",
             "trace": traceback.format_exc()[-1200:]}
    r.update(base)
    if r.get("error"):
        r["end_reason"] = "exception"
    elif r.get("protective_stop"):
        r["end_reason"] = "protective_stop"
    r["wall_s"] = round(time.time() - t0, 1)
    r["act_total_s"] = round(float(r.get("act_ms_mean") or 0) * int(r.get("steps") or 0) / 1000.0, 2)
    r.pop("phase_errors", None)
    return r


@app.function(cpu=float(PROCS + 2), memory=4096 * PROCS, timeout=3600 * 2, gpu=GPU_SPEC, max_containers=GPUS)
def batch(arm: str, weights: str, cfg: str, jobs: list):
    """One chunk of one arm's jobs on one GPU container (spawn pool of PROCS episode processes); yields rows."""
    from multiprocessing import get_context
    with get_context("spawn").Pool(min(PROCS, len(jobs)), initializer=_setup, initargs=(arm, weights, cfg)) as pool:
        for r in pool.imap_unordered(_episode, jobs):
            yield r


@app.function(cpu=2.0, memory=6144, timeout=3600, max_containers=150, retries=1)
def single(arm: str, weights: str, cfg: str, job: list) -> dict:
    if _W.get("arm") != arm:
        _setup(arm, weights, cfg)
    return _episode(job)


def _keys(path: Path) -> dict:
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done[(r["task"], int(r["seed"]), r.get("profile", "public"))] = r
    return done


@app.local_entrypoint()
def main(limit: int = 0):
    suite = json.loads((ROOT / "configs" / "integration_suite_v1.json").read_text())
    jobs = suite["jobs"][:limit] if limit else suite["jobs"]
    (IM / "runs").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    q: queue.Queue = queue.Queue()
    files, todo_n, done_n = {}, {}, {}
    work = []
    for name in ARMS:
        out = IM / "runs" / f"{name}.jsonl"
        files[name] = out.open("a")
        done = _keys(out)
        # harder first (wide profile), then spread round-robin so every chunk has a similar mix
        todo = sorted([j for j in jobs if (j[0], int(j[1]), j[2]) not in done], key=lambda j: (j[2] != "eval", j[0]))
        todo_n[name], done_n[name] = len(todo), 0
        a = _by[name]
        print(f"[im] {name}: {len(jobs)} jobs, {len(todo)} to run, weights {a['weights']}, cfg '{a.get('cfg', '')}'",
              flush=True)
        if not todo:
            continue
        n_chunks = max(1, -(-len(todo) // CHUNK))
        for i in range(n_chunks):
            work.append((name, a["weights"], a.get("cfg", ""), todo[i::n_chunks]))

    def pump(item):
        name, w, cfg, chunk = item
        try:
            if GPU:
                for r in batch.remote_gen(name, w, cfg, chunk):
                    q.put(r)
            else:
                for r in single.map([name] * len(chunk), [w] * len(chunk), [cfg] * len(chunk), chunk,
                                    order_outputs=False, return_exceptions=True):
                    q.put(r)
        except Exception as exc:  # noqa: BLE001
            q.put(exc)
        q.put(None)

    # a bounded number of chunks in flight (Modal queues the rest)
    sem = threading.Semaphore(max(1, GPUS + 2) if GPU else 8)

    def guarded(item):
        with sem:
            pump(item)
    threads = [threading.Thread(target=guarded, args=(w,), daemon=True) for w in work]
    for t in threads:
        t.start()
    left = len(threads)
    while left:
        r = q.get()
        if r is None:
            left -= 1
            continue
        if isinstance(r, Exception):
            print(f"[im] chunk error: {r!r}", flush=True)
            continue
        name = r["arm"]
        files[name].write(json.dumps(r, default=str) + "\n")
        files[name].flush()
        done_n[name] += 1
        if done_n[name] % 50 == 0 or done_n[name] == todo_n[name]:
            print(f"[im] {name} {done_n[name]}/{todo_n[name]} t={time.time() - t0:.0f}s", flush=True)
    for name in ARMS:
        files[name].close()
        rows = list(_keys(IM / "runs" / f"{name}.jsonl").values())
        ok = sum(bool(r.get("success")) for r in rows)
        mean = sum(float(r.get("points") or 0) for r in rows) / max(len(rows), 1)
        print(f"[im] DONE {name}: {len(rows)} rows, {ok} success, mean {mean:.1f} pts", flush=True)
    print(f"[im] ALL DONE {','.join(ARMS)} in {time.time() - t0:.0f}s", flush=True)
