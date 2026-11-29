"""On-policy detector data (DAgger for perception, tools/onpolicy_det.py) via the packed sweep machinery: every episode
runs the camera-driven package policy; labelled frames are tarred per chunk to ghost-store:/det/<RC_ONPOLICY_RUN>/shards
(modal_gen_det layout: unpack with tools/modal_gen_det.py extract). Same CLI as below.

Packed random failure sweep on Modal: tools/modal_eval_packed.py (PR #124, ~12 episodes per L40S, warm pool) running
tools/sweep_worker.worker_run (run_one + the G2 stress diagnostics of tools/modal_stress.py), several packs and scene
profiles in ONE app, a distinct seed per (task, rep). Output rows match tools/modal_stress.py (+ pack, profile), so
tools/sweep_classify.py reads them directly.

    RC_ENGINE=... RC_WEIGHTS_DIR=... modal run tools/sweep_packed.py \
        --spec "configs/sweep/b2_standins:wide:41000:4,configs/sweep/b2_stress:wide:42000:3,configs/sweep/b2_evalprof:wide:43000:3" \
        --eval-fast --deterministic --out sweep_b2.json

--spec: comma list of PACK:PROFILE:SEED_BASE:REPS (PROFILE wide = the pack's profiles/eval.json, or public); job seed =
SEED_BASE + rep * n_tasks + task index. Same env knobs and rules as modal_eval_packed.py (one GPU type, RC_MODAL_PROCS,
RC_MODAL_MAX, RC_MODAL_APP; never mix EGL and OSMesa rows in an A/B; act_ms is CPU-contended: no latency audits).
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
ENGINE = Path(os.environ.get("RC_ENGINE", str(STORE / "org" / "reality-check-practice-f864e36" / "engine")))
WEIGHTS = Path(os.environ.get("RC_WEIGHTS_DIR", str(STORE / "weights" / "det_real_v2" / "det_real_v2")))
_G = os.environ.get("RC_MODAL_GPU", "L40S").strip()
GPU = None if _G.lower() in ("", "none", "cpu") else _G
if GPU and "," in GPU:
    raise SystemExit("RC_MODAL_GPU: pin ONE GPU type (rows from different GPU types must not mix in an A/B)")
PROCS = max(1, int(os.environ.get("RC_MODAL_PROCS", "12")))
MAX_CONTAINERS = int(os.environ.get("RC_MODAL_MAX", "8"))
APP_NAME = os.environ.get("RC_MODAL_APP") or f"rc-gen-onpolicy-{os.getpid()}"
RUN = os.environ.get("RC_ONPOLICY_RUN", "onpolicy_v1")
VOL = modal.Volume.from_name("ghost-store", create_if_missing=True)
EP_TIMEOUT = float(os.environ.get("RC_EP_TIMEOUT", "900"))

IGNORE = [".git", ".board", ".secrets", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4"]

# Same layers as tools/modal_eval.py (so packed and per-episode rows come from the same software).
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.15.0", "torchvision==0.29.2", index_url="https://download.pytorch.org/whl/cpu"
                 if GPU is None else None)
    .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                 "scipy==1.18.1", "pyyaml==6.0.4", "ultralytics==8.4.216")
    .env({"RC_ENGINE": "/engine", "RC_WEIGHTS_DIR": "/weights", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "2",
          "MUJOCO_GL": "egl" if GPU else "osmesa", "PYOPENGL_PLATFORM": "egl" if GPU else "osmesa",
          "YOLO_OFFLINE": "1", "RC_TEACHER_LEAN_S": os.environ.get("RC_TEACHER_LEAN_S", "175"),
          "RC_TEACHER_HOLD_S": os.environ.get("RC_TEACHER_HOLD_S", "250"),
          "RC_ONPOLICY_DET": "/tmp/op", "RC_DET_CLASSES": "/weights/perception/classes.json",
          "RC_ONPOLICY_RUN": os.environ.get("RC_ONPOLICY_RUN", "onpolicy_v1"),
          "RC_ONPOLICY_EVERY": os.environ.get("RC_ONPOLICY_EVERY", "16")})     # judge-timing x5 (#122)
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


def _pool(packs: list, cfg: str, procs: int, eval_fast: bool, deterministic: bool = False):
    """One warm spawn pool per container, rebuilt only when the eval settings change (callers hold _LOCK)."""
    from multiprocessing import get_context
    key = (tuple(packs), cfg, procs, eval_fast, deterministic)
    if _POOL.get("key") != key:
        if _POOL.get("pool") is not None:
            _POOL["pool"].terminate()
        import eval_fast as ef
        for k in ef.DETERMINISTIC_KEYS:          # spawn children inherit this process's environment
            os.environ.pop(k, None)
        if deterministic:
            os.environ.update(ef.deterministic_env())
        import sweep_worker as sw
        _POOL["pool"] = get_context("spawn").Pool(procs, initializer=sw.worker_init,
                                                  initargs=(list(packs), cfg, eval_fast), maxtasksperchild=None)
        _POOL["key"] = key
        _POOL["cold"] = True
    return _POOL["pool"]


@app.function(gpu=GPU, cpu=float(PROCS + 2), memory=4096 * PROCS, timeout=3600, max_containers=MAX_CONTAINERS,
              scaledown_window=20, volumes={"/vol": VOL})
def batch(jobs: list, packs: list, cfg: str, procs: int, eval_fast: bool, deterministic: bool = False) -> dict:
    """Run a chunk of (task, seed, nudge) jobs on this container's warm Pool(procs); rows in finish order."""
    import multiprocessing as mp
    import threading
    t_call = time.time()
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools", "/repo/submission/teacher"):
        if p not in sys.path:
            sys.path.insert(0, p)
    with _LOCK:                   # two concurrent chunks share one pool (same settings within one run)
        pool = _pool(packs, cfg, procs, eval_fast, deterministic)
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
    import sweep_worker as sw
    it = pool.imap_unordered(sw.worker_run, [tuple(j) for j in jobs])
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
        seen.add((r["task"], r["seed"], r.get("arm", "")))
        rows.append(r)
    if hung:                      # a dead worker never returns its task: report the missing jobs and rebuild the pool
        with _LOCK:
            pool.terminate()
            if _POOL.get("pool") is pool:
                _POOL.clear()
        for j in jobs:
            arm = j[4].split(":", 1)[0] if len(j) > 4 else ""
            if (j[2], j[3], arm) not in seen:
                rows.append({"task": j[2], "seed": j[3], "pack": j[0], "profile": j[1], "arm": arm, "error": hung, "points": 0.0,
                             "success": False, "steps": 0, "gpu_name": gpu_name, "cpu_model": cpu_model,
                             "procs": procs, "eval_fast": eval_fast, "host": container})
    stop.set()
    th.join(timeout=3)
    shard = _ship_frames(container)
    gu = [s[0] for s in samples if s[0] >= 0]
    cu = [s[2] for s in samples if s[2] >= 0]
    return {"rows": rows, "shard": shard, "stats": {"host": container, "gpu_name": gpu_name, "cpu_model": cpu_model, "cold": cold,
                                    "n": len(jobs),
                                    "steps": sum(int(r.get("steps") or 0) for r in rows), "t_call": t_call,
                                    "busy_s": round(time.time() - t_call, 1),
                                    "container_up_s": round(time.time() - _T_IMPORT, 1),
                                    "gpu_util_mean": round(sum(gu) / len(gu), 1) if gu else None,
                                    "gpu_mem_max_mib": max((s[1] for s in samples), default=None),
                                    "cpu_cores_mean": round(sum(cu) / len(cu), 2) if cu else None,
                                    "cpu_reserved": procs + 2}}


def _ship_frames(container: str) -> dict:
    """Tar this chunk's frames (/tmp/op) into one shard on the volume and clear them (one chunk per container)."""
    import shutil
    import tarfile
    src = Path("/tmp/op")
    files = sorted(p for p in src.rglob("*") if p.is_file()) if src.exists() else []
    if not files:
        return {"files": 0}
    dst = Path("/vol/det") / RUN / "shards"
    dst.mkdir(parents=True, exist_ok=True)
    name = f"{container.replace('/', '_')}_{int(time.time() * 1000)}.tar"
    with tarfile.open(dst / name, "w") as tf:
        for f in files:
            tf.add(f, arcname=str(f.relative_to(src)))
    for f in files:                 # keep the folders: the pool workers keep writing into them
        f.unlink(missing_ok=True)
    VOL.commit()
    return {"files": len(files), "tar": str(dst / name)}


# ------------------------------------------------------------------------------------------------ main
def _goals(pack: str) -> dict:
    out = {}
    for path in sorted((ROOT / pack).glob("*.json")):
        try:
            doc = json.loads(path.read_text())
            out[doc["task_id"]] = len(doc.get("goals") or [])
        except Exception:  # noqa: BLE001
            continue
    return out


@app.local_entrypoint()
def main(spec: str = "", cfg: str = "", out: str = "", eval_fast: bool = False, chunk: int = 0,
         deterministic: bool = False, jobs_file: str = "", arms: str = ""):
    """--jobs-file: JSON list of [pack, profile, task, seed] (instead of --spec). --arms "A:k=v,k=v;B:" runs every
    job once per arm in the SAME chunk (paired A/B in one container; arm overrides apply on top of --cfg)."""
    sys.path.insert(0, str(ROOT))
    from tools.fastener_pack import pack_ids
    jobs, packs = [], []
    if jobs_file:
        for j in json.loads(Path(jobs_file).read_text()):
            jobs.append((j[0], j[1], j[2], int(j[3])))
            if j[0] not in packs:
                packs.append(j[0])
    for item in [x for x in spec.split(",") if x]:
        pack, profile, base, reps = item.split(":")
        packs.append(pack)
        tl = pack_ids(str(ROOT / pack))
        jobs += [(pack, profile, t, int(base) + r * len(tl) + i) for r in range(int(reps)) for i, t in enumerate(tl)]
    owner = {}
    for p in packs:          # one pool registers every pack: a task id in two packs runs the LAST pack's definition
        for t in (pack_ids(str(ROOT / p)) if p else []):
            if t in owner and owner[t] != p:
                raise SystemExit(f"task id {t} is in both {owner[t]} and {p}: run those packs in separate apps")
            owner[t] = p
    g = {}
    for p in packs:
        g.update(_goals(p))
    jobs.sort(key=lambda j: (-g.get(j[2], 1), j[2], j[3]))        # multi-goal (long) episodes first
    arm_list = [a for a in arms.split(";") if a]
    if arm_list:          # every arm of a job lands in the same chunk -> same container
        jobs = [j + (a,) for j in jobs for a in arm_list]
    size = max(1, chunk or PROCS)
    if arm_list:
        size = max(len(arm_list), size - size % len(arm_list))
    chunks = [jobs[i:i + size] for i in range(0, len(jobs), size)]
    path = Path(out or STORE / "runs" / "sweep" / f"sweep_packed_{int(time.time())}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    jpath = path.with_suffix(".jsonl")
    print(f"[sweep-packed] {len(jobs)} episodes in {len(chunks)} chunks of <= {size}, packs={packs}, "
          f"gpu={GPU or 'cpu'} x procs={PROCS} (max {MAX_CONTAINERS} containers), eval_fast={eval_fast}, "
          f"deterministic={deterministic}, app={APP_NAME}, weights={WEIGHTS.name}", flush=True)
    t0, rows = time.time(), []
    with jpath.open("w") as jf:
        for res in batch.map(chunks, kwargs={"packs": packs, "cfg": cfg, "procs": PROCS, "eval_fast": eval_fast,
                                             "deterministic": deterministic}, order_outputs=False,
                             return_exceptions=True):
            if isinstance(res, Exception):
                print(f"[sweep-packed] container error: {res!r}", flush=True)
                continue
            for r in res["rows"]:
                rows.append(r)
                jf.write(json.dumps(r, default=str) + "\n")
            jf.flush()
            ok = sum(bool(r.get("success")) for r in rows)
            print(f"[sweep-packed] {len(rows)}/{len(jobs)} done, {ok} ok, "
                  f"mean {sum(float(r.get('points') or 0) for r in rows) / max(len(rows), 1):.1f} pts, "
                  f"{time.time() - t0:.0f}s", flush=True)
    ok = sum(bool(r.get("success")) for r in rows)
    print(f"TOTAL {ok}/{len(rows)} of {len(jobs)}, mean {sum(float(r.get('points') or 0) for r in rows) / max(len(rows), 1):.1f} "
          f"pts, {time.time() - t0:.0f}s")
    path.write_text(json.dumps({"episodes": rows, "args": {"spec": spec, "jobs_file": jobs_file, "arms": arms, "cfg": cfg, "gpu": GPU or "cpu",
                                                           "procs": PROCS, "eval_fast": eval_fast,
                                                           "deterministic": deterministic,
                                                           "weights": WEIGHTS.name}}, indent=1, default=str))
    print("wrote", path, "and", jpath)
