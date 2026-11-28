"""Packed Modal evaluation: many `eval_teacher_submission.run_one` episodes per GPU container.

Same CLI and the same output JSON as tools/modal_eval.py (one episode per container call), plus a few fields. A
container gets a chunk of about PROCS jobs and runs them on a spawn Pool(PROCS) whose workers stay warm across
chunks (initializer = eval_teacher_submission._init, no worker respawn). Bench 28 Nov (48 camera-path episodes,
one L40S each way): modal_eval.py 29 steps/s, $0.020 per 1k steps; packed k=12 163 steps/s, k=12 + --eval-fast
266 steps/s, $0.0033 per 1k steps; identical rows. The pool is CPU-bound (GPU util 15-30% at k=12; 56% at k=24).

    RC_ENGINE=... RC_WEIGHTS_DIR=... modal run tools/modal_eval_packed.py --state perception --seeds 100-163
    modal run tools/modal_eval_packed.py --state perception --pack configs/fastener_tasks_hl1 --tasks all \
        --seeds 0-3 --eval-fast --order-from results/last_run.json
    RC_MODAL_GPU=none modal run tools/modal_eval_packed.py --state truth --seeds 0-63    # CPU packing (no render)

Options (as modal_eval.py): --state, --tasks, --pack, --seeds, --cfg, --nudge, --out. New:
  --eval-fast        harness-only lazy /act envelope (tools/eval_fast.py; default off; identical results)
  --order-from P     earlier out JSON/JSONL: schedule by its per-(task, seed) / per-task steps, longest first
  --jsonl P          stream rows here as chunks finish (default: <out>.jsonl)
  --chunk N          jobs per container call (default PROCS)
  --deterministic    pin numpy/OpenBLAS/OpenCV/torch SIMD paths so rows match across AVX-512 and AVX2 hosts
                     (verified on the truth path; rows differ from default rows produced on AVX-512 hosts)
Env (read at import, so they also size the container): RC_MODAL_GPU (one type, default L40S, no fallback list;
"none" = CPU/OSMesa), RC_MODAL_PROCS (default 12 -> cpu=14, memory 4 GiB/proc = 48 GiB), RC_MODAL_MAX (containers,
default 8), RC_MODAL_APP (app name; default rc-eval-packed-<pid>, distinct per caller), RC_EP_TIMEOUT (s without a
finished episode before a chunk is declared hung, default 900).

Rules: EGL (GPU) rows differ from OSMesa (CPU) rows, and GPU types may differ from each other: never mix backends or
GPU types inside one A/B; every row carries gpu_name, cpu_model, procs, eval_fast and state_hash so mixing is
visible. Physics bits also differ between containers on AVX-512 vs AVX2-only hosts (bench 28 Nov: one of two L40S
containers gave a different state_hash on 36/36 of its episodes, 19 with different points/steps, 2 success flips):
use --deterministic, or pair A/B arms on the same (task, seed) inside ONE container; never trust single
cross-container pairs.
Identity: same (task, seed) -> same rows and state_hash, EXCEPT episodes where the teacher's wall-clock-bounded orient
search (ghost.fastener_teacher, plan_soft_s 0.6 s) hits its limit: those can differ between any two runs, packed or
not (tools/eval_fast.py diff_runs flags them as timing_bound). act_ms is CPU-contended at PROCS=12: don't use
packed rows for latency audits.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
STORE = Path(os.environ.get("RC_STORE", str(Path.home() / "rc_store")))
# #120: the engine is never guessed (60b22ac / b19c5a6 pack only), and RC_TIME_SCALE (default 5) scales the package's
# compute guards in every worker (tools/eval_timing.py via eval_teacher_submission._init). Under PROCS-way packing the
# workers share CPUs, so /act time and guard fires grow with PROCS: every row carries guard_fires; drop or re-run rows
# with guard_fires.any=1 before an A/B, and never use packed rows for latency audits.
ENGINE = Path(os.environ.get("RC_ENGINE") or "/nonexistent-set-RC_ENGINE")
if modal.is_local() and (ROOT / "tools" / "eval_timing.py").is_file():   # not in spawned container workers
    sys.path.insert(0, str(ROOT / "tools"))
    import eval_timing as _et
    ENGINE_SHA = _et.require_engine(str(ENGINE))
    TIME_SCALE = repr(_et.scale())
else:
    ENGINE_SHA, TIME_SCALE = os.environ.get("RC_ENGINE_PUBLISHED_FROM", ""), os.environ.get("RC_TIME_SCALE", "5")
WEIGHTS = Path(os.environ.get("RC_WEIGHTS_DIR", str(STORE / "weights" / "det_real_v2" / "det_real_v2")))
_G = os.environ.get("RC_MODAL_GPU", "L40S").strip()
GPU = None if _G.lower() in ("", "none", "cpu") else _G
if GPU and "," in GPU:
    raise SystemExit("RC_MODAL_GPU: pin ONE GPU type (rows from different GPU types must not mix in an A/B)")
PROCS = max(1, int(os.environ.get("RC_MODAL_PROCS", "12")))
MAX_CONTAINERS = int(os.environ.get("RC_MODAL_MAX", "8"))
APP_NAME = os.environ.get("RC_MODAL_APP") or f"rc-eval-packed-{os.getpid()}"
EP_TIMEOUT = float(os.environ.get("RC_EP_TIMEOUT", "900"))

IGNORE = [".git", ".board", ".secrets", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4"]

# Judged policy-image pins (rc-policy v13 lock, as #102); RC_MODAL_PINS=legacy = the old modal_eval.py layers.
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

app = modal.App(APP_NAME, image=image)
_POOL: dict = {}
_LOCK = __import__("threading").Lock()
_T_IMPORT = time.time()          # ~ container start (in the container); used for the billed-seconds estimate


def _gpu_name() -> str:
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=10, check=False).stdout.strip()
        return out.splitlines()[0] if out else "none"
    except Exception:  # noqa: BLE001
        return "none"


def _cpu_model() -> str:
    """Host CPU model (+ avx512 flag): physics bits differ across host CPU types, so rows carry it."""
    try:
        txt = Path("/proc/cpuinfo").read_text()
        lines = txt.splitlines()

        def field(key):
            return next((ln.split(":", 1)[1].strip() for ln in lines if ln.startswith(key)), "?")
        name = field("model name")
        if name in ("?", "unknown"):            # gVisor hides the model name: vendor/family/model instead
            name = f"{field('vendor_id')} fam{field('cpu family')} model{field('model')}"
        flags = field("flags")
        return name + (" avx512" if "avx512f" in flags.split() else "")
    except Exception:  # noqa: BLE001
        return "?"


def _sampler(stop, out: list, pids: list) -> None:
    """Every 2 s: GPU util %, GPU memory MiB, and CPU cores in use by this container's pool workers + itself
    (utime+stime from /proc/<pid>/stat; /proc/stat would show the whole host)."""
    import subprocess
    tck = os.sysconf("SC_CLK_TCK")

    def ticks():
        t = 0
        for pid in pids:
            try:
                with open(f"/proc/{pid}/stat") as fh:
                    f = fh.read().rsplit(")", 1)[1].split()
                t += int(f[11]) + int(f[12])
            except Exception:  # noqa: BLE001
                pass
        return t
    prev = (time.time(), ticks())
    while not stop.wait(2.0):
        u = m = -1.0
        try:
            s = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
                               check=False).stdout
            u, m = (float(x) for x in s.strip().splitlines()[0].split(",")[:2])
        except Exception:  # noqa: BLE001
            pass
        now = (time.time(), ticks())
        cores = (now[1] - prev[1]) / tck / max(now[0] - prev[0], 1e-6)
        prev = now
        out.append((u, m, cores))


def _pool(state: str, pack: str, cfg: str, procs: int, eval_fast: bool, deterministic: bool = False):
    """One warm spawn pool per container, rebuilt only when the eval settings change (callers hold _LOCK)."""
    from multiprocessing import get_context
    key = (state, pack, cfg, procs, eval_fast, deterministic)
    if _POOL.get("key") != key:
        if _POOL.get("pool") is not None:
            _POOL["pool"].terminate()
        import eval_fast as ef
        for k in ef.DETERMINISTIC_KEYS:          # spawn children inherit this process's environment
            os.environ.pop(k, None)
        if deterministic:
            os.environ.update(ef.deterministic_env())
        _POOL["pool"] = get_context("spawn").Pool(procs, initializer=ef.worker_init,
                                                  initargs=(state, pack, cfg, eval_fast), maxtasksperchild=None)
        _POOL["key"] = key
        _POOL["cold"] = True
    return _POOL["pool"]


@app.function(gpu=GPU, cpu=float(PROCS + 2), memory=4096 * PROCS, timeout=3600, max_containers=MAX_CONTAINERS,
              scaledown_window=20)
@modal.concurrent(max_inputs=2, target_inputs=1)   # 1 chunk per container normally; a 2nd fills the 1st's tail
def batch(jobs: list, state: str, pack: str, cfg: str, procs: int, eval_fast: bool,
          deterministic: bool = False) -> dict:
    """Run a chunk of (task, seed, nudge) jobs on this container's warm Pool(procs); rows in finish order."""
    import multiprocessing as mp
    import threading
    t_call = time.time()
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools", "/repo/submission/teacher"):
        if p not in sys.path:
            sys.path.insert(0, p)
    with _LOCK:                   # two concurrent chunks share one pool (same settings within one run)
        pool = _pool(state, pack, cfg, procs, eval_fast, deterministic)
        cold = _POOL.pop("cold", False)
        gpu_name = _POOL.setdefault("gpu_name", _gpu_name())
        cpu_model = _POOL.setdefault("cpu_model", _cpu_model())
    import eval_fast as ef
    container = os.environ.get("MODAL_TASK_ID", os.uname().nodename)     # nodename is just "modal"
    samples: list = []
    stop = threading.Event()
    pids = [os.getpid()] + [p.pid for p in getattr(pool, "_pool", [])]
    th = threading.Thread(target=_sampler, args=(stop, samples, pids), daemon=True)
    th.start()
    rows, seen = [], set()
    it = pool.imap_unordered(ef.worker_run, [tuple(j) for j in jobs])
    hung = None
    while len(rows) < len(jobs):
        try:
            r = it.next(timeout=EP_TIMEOUT)
        except StopIteration:
            break
        except mp.TimeoutError:
            hung = f"packed: no episode finished for {EP_TIMEOUT:.0f}s (worker lost or hung)"
            break
        r.update(gpu_name=gpu_name, cpu_model=cpu_model, procs=procs, host=container)
        seen.add((r["task"], r["seed"], bool(r.get("nudge"))))
        rows.append(r)
    if hung:                      # a dead worker never returns its task: report the missing jobs and rebuild the pool
        with _LOCK:
            pool.terminate()
            if _POOL.get("pool") is pool:
                _POOL.clear()
        for j in jobs:
            if (j[0], j[1], bool(j[2])) not in seen:
                rows.append({"task": j[0], "seed": j[1], "nudge": bool(j[2]), "error": hung, "points": 0.0,
                             "success": False, "steps": 0, "gpu_name": gpu_name, "cpu_model": cpu_model,
                             "procs": procs, "eval_fast": eval_fast, "host": container})
    stop.set()
    th.join(timeout=3)
    gu = [s[0] for s in samples if s[0] >= 0]
    cu = [s[2] for s in samples if s[2] >= 0]
    return {"rows": rows, "stats": {"host": container, "gpu_name": gpu_name, "cpu_model": cpu_model, "cold": cold,
                                    "n": len(jobs),
                                    "steps": sum(int(r.get("steps") or 0) for r in rows), "t_call": t_call,
                                    "busy_s": round(time.time() - t_call, 1),
                                    "container_up_s": round(time.time() - _T_IMPORT, 1),
                                    "gpu_util_mean": round(sum(gu) / len(gu), 1) if gu else None,
                                    "gpu_mem_max_mib": max((s[1] for s in samples), default=None),
                                    "cpu_cores_mean": round(sum(cu) / len(cu), 2) if cu else None,
                                    "cpu_reserved": procs + 2}}


# ------------------------------------------------------------------------------------------------ scheduling
_PUBLIC_GOALS = {"bolt_to_tray": 1, "bolt_and_nut_to_fixture": 2}


def _goal_counts(pack: str) -> dict:
    out = dict(_PUBLIC_GOALS)
    if not pack:
        return out
    for path in sorted((ROOT / pack).glob("*.json")):
        try:
            doc = json.loads(path.read_text())
        except Exception:  # noqa: BLE001
            continue
        for t in ([doc] if isinstance(doc, dict) and "task_id" in doc else doc.get("tasks", [])):
            out[t["task_id"]] = len(t.get("goals") or [])
    return out


def _past_steps(paths: str) -> tuple[dict, dict]:
    """(task, seed, nudge) -> steps and task -> mean steps from earlier out JSON / JSONL files (comma list)."""
    per_ep, per_task = {}, {}
    for p in [x for x in paths.split(",") if x]:
        t = Path(p).read_text()
        rows = ([json.loads(x) for x in t.splitlines() if x.strip()] if p.endswith(".jsonl")
                else json.loads(t).get("episodes", []))
        for r in rows:
            if r.get("steps"):
                per_ep[(r["task"], r["seed"], bool(r.get("nudge")))] = int(r["steps"])
                per_task.setdefault(r["task"], []).append(int(r["steps"]))
    return per_ep, {k: sum(v) / len(v) for k, v in per_task.items()}


def order_jobs(jobs: list, pack: str = "", order_from: str = "") -> list:
    """Longest first: b&n / multi-goal / nudged (eval-profile) reps first, then by past steps when known."""
    goals = _goal_counts(pack)
    per_ep, per_task = _past_steps(order_from) if order_from else ({}, {})

    def key(j):
        task, seed, nudge = j[0], j[1], bool(j[2]) if len(j) > 2 else False
        tier = 2 * (task == "bolt_and_nut_to_fixture" or goals.get(task, 1) >= 2) + int(nudge)
        past = per_ep.get((task, seed, nudge), per_task.get(task, 0.0))
        return (-tier, -past, str(task), seed)
    return sorted(jobs, key=key)


@app.local_entrypoint()
def main(state: str = "perception", tasks: str = "bolt_to_tray,bolt_and_nut_to_fixture", pack: str = "",
         seeds: str = "100-111", cfg: str = "", nudge: bool = False, out: str = "", eval_fast: bool = False,
         order_from: str = "", jsonl: str = "", chunk: int = 0, deterministic: bool = False):
    sys.path.insert(0, str(ROOT / "tools"))
    from eval_fastener import parse_seeds, summarise
    task_list = tasks.split(",")
    if pack and task_list == ["all"]:
        sys.path.insert(0, str(ROOT))
        from tools.fastener_pack import pack_ids
        task_list = pack_ids(pack)
    jobs = order_jobs([(t, s, nudge) for t in task_list for s in parse_seeds(seeds)], pack, order_from)
    size = max(1, chunk or PROCS)
    chunks = [jobs[i:i + size] for i in range(0, len(jobs), size)]
    path = Path(out or STORE / "runs" / "fastener" / f"modal_packed_{state}_{int(time.time())}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    jpath = Path(jsonl) if jsonl else path.with_suffix(".jsonl")
    print(f"[modal-eval-packed] {len(jobs)} episodes in {len(chunks)} chunks of <= {size}, state={state}, "
          f"pack={pack or '-'}, gpu={GPU or 'cpu'} x procs={PROCS} (max {MAX_CONTAINERS} containers), "
          f"eval_fast={eval_fast}, deterministic={deterministic}, app={APP_NAME}, engine={ENGINE.name}/.., "
          f"weights={WEIGHTS.name}", flush=True)
    t0 = time.time()
    rows, stats = [], []
    with jpath.open("w") as jf:
        for res in batch.map(chunks, kwargs={"state": state, "pack": pack, "cfg": cfg, "procs": PROCS,
                                             "eval_fast": eval_fast, "deterministic": deterministic},
                         order_outputs=False, return_exceptions=True):
            if isinstance(res, Exception):
                print(f"[modal-eval-packed] container error: {res!r}", flush=True)
                continue
            stats.append(res["stats"])
            for r in res["rows"]:
                rows.append(r)
                jf.write(json.dumps(r, default=str) + "\n")
                g = " ".join(f"{x['part']}->{x['seat']}:{'ok' if x['met'] else x['distance']}"
                             for x in r.get("goals", []))
                print(f"[teacher-sub] {r['task']:26s} s{r['seed']:<3d} {'OK ' if r['success'] else 'no '} "
                      f"{r['points']:6.1f} pts {r.get('steps', 0):4d} st err {r.get('policy_errors', 0)} | {g} "
                      f"{r.get('error', '')}{' STOP ' + str(r['protective_stop']) if r.get('protective_stop') else ''}",
                      flush=True)
            jf.flush()
            s = res["stats"]
            print(f"[modal-eval-packed] chunk {len(stats)}/{len(chunks)} {s['n']} eps {s['steps']} steps in "
                  f"{s['busy_s']}s ({'cold' if s['cold'] else 'warm'}) {s['host'][-6:]} cpu {s['cpu_model']} "
                  f"gpu {s['gpu_name']} util {s['gpu_util_mean']}% "
                  f"cpu cores {s['cpu_cores_mean']}/{s['cpu_reserved']}", flush=True)
    for r in rows:
        r.setdefault("quality", None)
        r.setdefault("instruction", "")
    summ = summarise(rows)
    for t, v in summ.items():       # protective stops per task (a4979fc safety box), and the limit types
        stops = [r["protective_stop"]["limit"] for r in rows if r["task"] == t and r.get("protective_stop")]
        v["protective_stops"] = len(stops)
        v["stop_limits"] = {k: stops.count(k) for k in sorted(set(stops))}
    wall = time.time() - t0
    up: dict = {}
    for s in stats:                 # container lifetime ~ its last chunk's uptime (+ scaledown, not counted here)
        up[s["host"]] = max(up.get(s["host"], 0.0), s["container_up_s"])
    busy = sum(up.values())
    steps = sum(int(r.get("steps") or 0) for r in rows)
    packed = {"wall_s": round(wall, 1), "container_up_s": round(busy, 1), "containers": len(up), "steps": steps,
              "steps_per_container_s": round(steps / busy, 1) if busy else None, "chunks": stats}
    print(json.dumps(summ, indent=1))
    print(f"TOTAL {sum(v['success'] for v in summ.values())}/{len(rows)} of {len(jobs)} in {wall:.0f}s; "
          f"{steps} steps, {len(up)} containers up {busy:.0f}s -> {packed['steps_per_container_s']} steps/s per "
          f"container")
    path.write_text(json.dumps({"summary": summ, "episodes": rows,
                                "args": {"state": state, "tasks": tasks, "pack": pack, "seeds": seeds, "cfg": cfg,
                                         "gpu": GPU or "cpu", "procs": PROCS, "eval_fast": eval_fast,
                                         "deterministic": deterministic,
                                         "order_from": order_from, "chunk": size},
                                "packed": packed}, indent=1, default=str))
    print("wrote", path, "and", jpath)
