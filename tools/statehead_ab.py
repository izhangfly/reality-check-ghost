"""Paired same-container A/B of the statehead flag on the judged-like package path (camera, --state perception).

Every plan item runs its arms back to back on the same container and GPU (order rotated by seed). Each arm
starts in a fresh process so import-time thresholds, loaded model precision, and Torch settings are arm-local.
The harness is tools/eval_teacher_submission.py with tools/eval_timing.py (#120: RC_TIME_SCALE guards, engine pin,
profile_played per row). The task profile is set on the task before run_one and read back (profile_played).

Plan rows: [task, seed, profile, pack, extra-dict]. /weights = the detector weights dir with perception/statehead.ts.

    MODAL_PROFILE=naturefiaqueduct RC_ENGINE=<b19c5a6>/engine RC_WEIGHTS_DIR=<det_alex_v1 + statehead> \
        RC_MODAL_GPU=L40S modal run tools/statehead_ab.py --plan plan.json --arms "base=RC_STATEHEAD=0;sh=RC_STATEHEAD=1" --out ab.json
"""
from __future__ import annotations

import json
import os
import socket
import sys
import time
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ["RC_ENGINE"])
WEIGHTS = Path(os.environ["RC_WEIGHTS_DIR"])
GPU = os.environ.get("RC_MODAL_GPU", "L40S") or None
PROCS = max(1, int(os.environ.get("RC_MODAL_PROCS", "12")))
GPUS = int(os.environ.get("RC_MODAL_GPUS", "4"))
IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4"]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.15.0", "torchvision==0.29.2")
    .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                 "scipy==1.18.1", "pyyaml==6.0.4", "ultralytics==8.4.216")
    .env({"RC_ENGINE": "/engine", "RC_WEIGHTS_DIR": "/weights", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "2",
          "RC_MODAL_PROCS": str(PROCS), "RC_MODAL_GPU": GPU or "",
          "MUJOCO_GL": "egl" if GPU else "osmesa", "PYOPENGL_PLATFORM": "egl" if GPU else "osmesa",
          "YOLO_OFFLINE": "1", "RC_TIME_SCALE": os.environ.get("RC_TIME_SCALE", "5"),
          "RC_ENGINE_PUBLISHED_FROM": (ENGINE.parent / "PUBLISHED_FROM").read_text().strip()
          if (ENGINE.parent / "PUBLISHED_FROM").exists() else ""})
    .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
    .add_local_dir(str(WEIGHTS), "/weights", ignore=IGNORE)
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)
app = modal.App(os.environ.get("RC_AB_APP", "alex-statehead-ab"), image=image)
_READY: dict = {}
ARM_KEYS = ("RC_STATEHEAD", "RC_STATEHEAD_KIT", "RC_STATEHEAD_CLS_MIN", "RC_STATEHEAD_KIT_MIN")
DEFAULT_ARMS = "base=RC_STATEHEAD=0;sh=RC_STATEHEAD=1"


def parse_arms(text: str) -> list[tuple[str, dict]]:
    out = []
    for part in text.split(";"):
        if not part.strip():
            continue
        name, _, kv = part.partition("=")
        name = name.strip()
        if not name or any(name == prior for prior, _ in out):
            raise ValueError(f"missing or duplicate arm name: {name!r}")
        env = {}
        for x in kv.split(","):
            if x.strip():
                k, sep, v = x.partition("=")
                k = k.strip()
                if not sep or not k or k in env:
                    raise ValueError(f"invalid or duplicate environment assignment in arm {name!r}: {x!r}")
                env[k] = v.strip()
        out.append((name, env))
    if not out:
        raise ValueError("at least one arm is required")
    return out


def _install_truth_log() -> None:
    """Eval only: after every full perception look, match each estimated part to the nearest true part of the same
    shape (within 6 cm) and log (step, true class, est class, true kit, est kit, xy err mm, axis err deg)."""
    import ghost.perception as GP
    if getattr(GP.Estimator, "_sh_full", None) is not None:
        return
    GP.Estimator._sh_full = GP.Estimator._full

    def _full(self, obs, step, first):
        GP.Estimator._sh_full(self, obs, step, first)
        try:
            import math
            import numpy as np
            from rc.oracle.fastener_state import TruthSource
            cell = _READY.get("cell")
            tr = TruthSource(cell).observe(step).parts
            held = self.held
            for name, p in self.state.parts.items():
                if name == held:
                    continue
                best, bd = None, 0.06
                for tn, t in tr.items():
                    if t.shape != p.shape:
                        continue
                    d = float(np.linalg.norm(np.asarray(t.pos[:2]) - np.asarray(p.pos[:2])))
                    if d < bd:
                        best, bd = t, d
                if best is None:
                    _READY["plog"].append([step, p.shape, "-", p.cls(), "-", p.kit_id, None, None])
                    continue
                a, b = best.axis, p.axis
                ang = math.degrees(math.acos(min(1.0, abs(float(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))))))
                _READY["plog"].append([step, p.shape, best.cls(), p.cls(), best.kit_id, p.kit_id, round(1000 * bd, 1),
                                       round(ang, 1)])
        except Exception as exc:  # noqa: BLE001
            _READY["plog"].append(["err", repr(exc)[:120]])
    GP.Estimator._full = _full


def _episode(task: str, seed: int, profile: str, pack: str) -> dict:
    root = Path("/repo") if Path("/repo/tools").is_dir() else ROOT
    os.chdir(root)
    for p in (str(root), str(root / "tools"), str(root / "submission" / "teacher")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import eval_teacher_submission as m
    m._init("perception", pack, True, "official", False, "")
    if pack:
        from rc_engine.tasks import variation
        variation.load_eval_profile(pack)
    m._W["profile"] = None
    m._W["cell"]._get(task).profile = profile
    _READY["cell"] = m._W["cell"]
    _READY["plog"] = []
    try:
        _install_truth_log()
    except Exception as exc:  # noqa: BLE001
        _READY["plog"].append(["install_err", repr(exc)[:120]])
    t0 = time.time()
    dmod = sys.modules.get("vlm_local.classical.detector")
    if dmod is not None:
        dmod.SH_STATS.clear()
    try:
        r = m.run_one((task, int(seed), False))
    except Exception as exc:  # noqa: BLE001
        r = {"task": task, "seed": seed, "error": repr(exc), "points": 0.0, "success": False, "steps": 0}
    dmod = sys.modules.get("vlm_local.classical.detector")
    r["sh_stats"] = {k: round(v, 1) for k, v in getattr(dmod, "SH_STATS", {}).items()}
    r["effective"] = _effective_settings(dmod)
    r["plog"] = _READY.get("plog", [])[:400]
    r["profile"] = profile
    r["wall_s"] = round(time.time() - t0, 1)
    return r


def _effective_settings(detector) -> dict:
    """Report what the imported policy and loaded models actually used, without loading another model."""
    statehead = sys.modules.get("vlm_local.classical.statehead")
    head = getattr(statehead, "_HEAD", {}).get("m")
    parameter = next(head.model.parameters(), None) if head is not None else None
    model = getattr(detector, "_CACHED_DETECTOR", None)
    settings = {
        "statehead_enabled": detector._sh_on() if detector is not None else None,
        "statehead_half": getattr(head, "half", None),
        "statehead_dtype": str(parameter.dtype) if parameter is not None else None,
        "statehead_device": str(head.dev) if head is not None else None,
        "detector_device": getattr(model, "device", None),
        "gpu_name": None,
        "cls_min": getattr(detector, "SH_CLS_MIN", None),
        "kit_min": getattr(detector, "SH_KIT_MIN", None),
    }
    torch = sys.modules.get("torch")
    if torch is not None:
        if torch.cuda.is_available():
            settings["gpu_name"] = torch.cuda.get_device_name()
        settings.update(matmul_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
                        cudnn_tf32=bool(torch.backends.cudnn.allow_tf32),
                        cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
                        cudnn_deterministic=bool(torch.backends.cudnn.deterministic))
    return settings


def _error(message: str) -> dict:
    return {"error": message, "points": 0.0, "success": False, "steps": 0}


def _arm_worker(sender, run_episode, episode, env, arm_keys):
    with sender:
        for key in arm_keys:
            os.environ.pop(key, None)
        os.environ.update(env)
        try:
            r = run_episode(*episode)
        except (Exception, SystemExit) as exc:
            r = _error(repr(exc))
        r["worker_pid"] = os.getpid()
        sender.send(r)


def _run_item(item, run_episode=_episode):
    task, seed, profile, pack, extra, arms = item
    arm_keys = set(ARM_KEYS) | {key for _, env in arms for key in env}
    container = os.environ.get("MODAL_TASK_ID") or socket.gethostname()
    pair_id = uuid.uuid4().hex
    context = get_context("spawn")
    out = []
    k = int(seed) % len(arms)
    for name, env in arms[k:] + arms[:k]:
        receiver, sender = context.Pipe(duplex=False)
        worker = context.Process(target=_arm_worker, args=(sender, run_episode, (task, seed, profile, pack),
                                                          env, arm_keys))
        with receiver:
            with sender:
                worker.start()
            try:
                r = receiver.recv()
            except EOFError:
                r = None
            finally:
                worker.join()
        if r is None or worker.exitcode:
            r = _error(f"arm worker exited with code {worker.exitcode} before reporting a result")
        worker.close()
        out.append({**(extra or {}), **r, "task": task, "seed": seed, "profile": profile, "pack_dir": pack,
                    "arm": name, "arm_env": env, "container_id": container, "pair_id": pair_id})
    return out


@app.function(cpu=float(PROCS + 2), memory=4096 * PROCS, timeout=6 * 3600, gpu=GPU, max_containers=GPUS)
def batch(items: list):
    # Threads supervise pairs. Each has at most one live arm process at a time.
    with ThreadPoolExecutor(max_workers=PROCS) as pool:
        for future in as_completed([pool.submit(_run_item, item) for item in items]):
            yield future.result()


@app.local_entrypoint()
def main(plan: str, arms: str = DEFAULT_ARMS, out: str = "", skip: str = ""):
    import random
    A = parse_arms(arms)
    P = json.loads(Path(plan).read_text())
    items = [(x[0], int(x[1]), x[2], x[3], x[4] if len(x) > 4 else {}, A) for x in P]
    planned = {_item_key(item): dict(A) for item in items}
    if not items or len(planned) != len(items):
        raise ValueError("plan must contain at least one item and unique task/seed/profile/pack/rep identities")
    source = Path(skip) if skip else None
    if source is not None and not source.is_file():
        source = _partial_path(source)
    prior = json.loads(source.read_text())["episodes"] if source is not None and source.is_file() else []
    items, rows = _resume(items, prior)
    random.Random(0).shuffle(items)
    n = max(1, min(GPUS, len(items) // PROCS))
    chunks = [items[i::n] for i in range(n)] if items else []
    path = Path(out or f"/tmp/statehead_ab_{int(time.time())}.json")
    partial = _partial_path(path)
    args = {"plan": plan, "arms": arms, "engine": str(ENGINE), "weights": str(WEIGHTS)}
    print(f"[sh-ab] {len(items)} items x {len(A)} arms ({[a for a, _ in A]}), {len(chunks)} containers, engine {ENGINE}, "
          f"weights {WEIGHTS}", flush=True)
    t0 = time.time()
    errors = []
    try:
        _collect(_iter_batches(batch, chunks), rows, partial, len(planned) * len(A), args, errors)
    except KeyboardInterrupt:
        errors.append("collection interrupted")
        _write_report(partial, rows, args, collection=_collection(planned, rows, errors))
        raise
    issues = _collection(planned, rows, errors)
    if any(issues[field] for field in ("missing", "unexpected", "invalid_pairs", "failed_rows", "container_errors")):
        _write_report(partial, rows, args, collection=issues)
        raise SystemExit(f"Incomplete A/B evaluation: received {len(rows)}/{issues['expected']} arm rows. "
                         f"Resume with --skip {partial}")
    _write_report(path, rows, args)
    partial.unlink(missing_ok=True)
    print(f"[sh-ab] wrote {path} in {time.time() - t0:.0f}s")


def _partial_path(path):
    return path.with_suffix(".partial.json")


def _write_report(path, rows, args, *, collection=None):
    report = {"complete": collection is None, "episodes": rows, "args": args}
    if collection is not None:
        report["collection"] = collection
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(report, default=str))
    pending.replace(path)


def _item_key(item):
    task, seed, profile, pack, extra, _ = item
    return task, seed, profile, pack, (extra or {}).get("rep")


def _row_key(row):
    return row.get("task"), row.get("seed"), row.get("profile"), row.get("pack_dir"), row.get("rep")


def _group_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[_row_key(row)].append(row)
    return groups


def _valid_pair(arms, rows):
    return (len(rows) == len(arms)
            and len({r.get("arm") for r in rows}) == len(arms)
            and all(r.get("arm") in arms and r.get("arm_env") == arms[r["arm"]] and not r.get("error")
                    and r.get("profile_played", r.get("profile")) == r.get("profile") for r in rows)
            and len({r.get("worker_pid") for r in rows}) == len(rows)
            and all(r.get("worker_pid") and r.get("pair_id") and r.get("container_id") for r in rows)
            and len({r["pair_id"] for r in rows}) == 1
            and len({r["container_id"] for r in rows}) == 1)


def _resume(items, prior):
    """Reuse only complete matching pairs from the isolated runner."""
    groups = _group_rows(prior)
    todo, rows = [], []
    for item in items:
        found = groups.get(_item_key(item), [])
        if _valid_pair(dict(item[-1]), found):
            rows.extend(found)
        else:
            todo.append(item)
    return todo, rows


def _collection(planned, rows, errors):
    expected = Counter((*key, arm) for key, arms in planned.items() for arm in arms)
    received = Counter((*_row_key(row), row.get("arm")) for row in rows)
    groups = _group_rows(rows)
    return {
        "expected": expected.total(),
        "received": received.total(),
        "missing": list((expected - received).elements()),
        "unexpected": list((received - expected).elements()),
        "invalid_pairs": [key for key, arms in planned.items() if not _valid_pair(arms, groups.get(key, []))],
        "failed_rows": [{"key": (*_row_key(r), r.get("arm")), "error": r["error"]} for r in rows if r.get("error")],
        "container_errors": errors,
    }


def _iter_batches(fn, chunks):
    import queue
    import threading
    q: queue.Queue = queue.Queue()

    def pump(ch):
        try:
            for r in fn.remote_gen(ch):
                q.put(r)
        except Exception as exc:  # noqa: BLE001
            q.put(exc)
        finally:
            q.put(None)
    ts = [threading.Thread(target=pump, args=(ch,), daemon=True) for ch in chunks]
    for t in ts:
        t.start()
    left = len(ts)
    while left:
        r = q.get()
        if r is None:
            left -= 1
            continue
        yield r


def _collect(gen_rows, rows, path, total, args, errors):
    for group in gen_rows:
        if isinstance(group, Exception):
            errors.append(repr(group))
            print(f"[sh-ab] container error {group!r}", flush=True)
            continue
        rows.extend(group)
        r0 = group[0]
        pts = " ".join(f"{r['arm']}={r.get('points', 0):.1f}" for r in group)
        print(f"[sh-ab] {len(rows)}/{total} arms {r0['task'][:30]:30s} s{r0['seed']} "
              f"{r0.get('profile')}/{r0.get('profile_played', '?')} {pts} {r0.get('error', '')}", flush=True)
        if len(rows) % 60 < len(group):
            _write_report(path, rows, args, collection={"expected": total, "received": len(rows),
                                                       "container_errors": errors})
