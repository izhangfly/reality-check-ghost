"""Paired same-container A/B of detector weights (issue #156, det_washer) on the judged-like package path.

Copy of tools/statehead_ab.py (#123): every plan item runs all arms back to back in ONE process (order rotated by
seed), so arms share the container, GPU and engine build. Arms are env settings; RC_DETECTOR_PATH switches the YOLO
weights (the detector singleton reloads when the path changes). /weights = the base weights dir (detector +
statehead), /weights_b = the candidate detector dir (perception/detector.pt + classes.json). Judge timing:
tools/eval_timing.py (RC_TIME_SCALE=5), profile_played per row. Extra row field `s0`: after the FIRST full perception
look, every true part on the table -> found with its kit / found as another size / missed (no estimate within 6 cm).

    MODAL_PROFILE=jellyfishbound RC_ENGINE=<b19c5a6>/engine RC_WEIGHTS_DIR=<kestrel 2b16b2e> \
        RC_WEIGHTS_B_DIR=<candidate dir> RC_MODAL_GPU=L40S modal run tools/detwasher_ab.py --plan plan.json \
        --arms "v1=;dw=RC_DETECTOR_PATH=/weights_b/perception/detector.pt" --out ab.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ["RC_ENGINE"])
WEIGHTS = Path(os.environ["RC_WEIGHTS_DIR"])
WEIGHTS_B = Path(os.environ.get("RC_WEIGHTS_B_DIR", "/weights_b"))   # unset inside the container
_G = os.environ.get("RC_MODAL_GPU", "L40S")
GPU = ([g.strip() for g in _G.split(",") if g.strip()] if "," in _G else _G) or None   # a list = Modal fallbacks
PROCS = int(os.environ.get("RC_MODAL_PROCS", "12"))
GPUS = int(os.environ.get("RC_MODAL_GPUS", "4"))
IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4"]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.15.0", "torchvision==0.29.2")
    .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                 "scipy==1.18.1", "pyyaml==6.0.4", "ultralytics==8.4.216")
    .env({"RC_ENGINE": "/engine", "RC_WEIGHTS_DIR": "/weights", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "2",
          "MUJOCO_GL": "egl" if GPU else "osmesa", "PYOPENGL_PLATFORM": "egl" if GPU else "osmesa",
          "YOLO_OFFLINE": "1", "RC_TIME_SCALE": os.environ.get("RC_TIME_SCALE", "5"),
          "RC_ENGINE_PUBLISHED_FROM": (ENGINE.parent / "PUBLISHED_FROM").read_text().strip()
          if (ENGINE.parent / "PUBLISHED_FROM").exists() else ""})
    .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
    .add_local_dir(str(WEIGHTS), "/weights", ignore=IGNORE)
    .add_local_dir(str(WEIGHTS_B), "/weights_b", ignore=IGNORE)
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)
app = modal.App(os.environ.get("RC_AB_APP", "alex-detwasher-ab"), image=image)
_READY: dict = {}
ARM_KEYS = ("RC_DETECTOR_PATH", "RC_STATEHEAD", "RC_STATEHEAD_KIT", "RC_STATEHEAD_CLS_MIN", "RC_STATEHEAD_KIT_MIN")


def parse_arms(text: str) -> list[tuple[str, dict]]:
    out = []
    for part in text.split(";"):
        if not part.strip():
            continue
        name, _, kv = part.partition("=")
        env = {}
        for x in kv.split(","):
            if x.strip():
                k, _, v = x.partition("=")
                env[k.strip()] = v.strip()
        out.append((name.strip(), env))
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
        if _READY.get("s0") is None:       # step-0 census: every true part on the table vs the first estimate
            try:
                import numpy as np
                from rc.oracle.fastener_state import TruthSource
                tr = TruthSource(_READY.get("cell")).observe(step).parts
                est = list(self.state.parts.values())
                s0 = []
                for tn, t in tr.items():
                    if float(t.pos[2]) < -0.05:
                        continue
                    d = [(float(np.linalg.norm(np.asarray(t.pos[:2]) - np.asarray(p.pos[:2]))), p) for p in est]
                    same = [x for x in d if x[1].kit_id == t.kit_id and x[0] < 0.06]
                    shape = [x for x in d if x[1].shape == t.shape and x[0] < 0.06]
                    s0.append([tn, t.kit_id, "kit" if same else ("other_size:" + min(shape, key=lambda x: x[0])[1].kit_id
                                                            if shape else "missed")])
                _READY["s0"] = s0
            except Exception as exc:  # noqa: BLE001
                _READY["s0"] = [["err", repr(exc)[:120]]]
    GP.Estimator._full = _full


def _episode(task: str, seed: int, profile: str, pack: str) -> dict:
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools", "/repo/submission/teacher"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import eval_teacher_submission as m
    if _READY.get("pack") != pack:
        m._init("perception", pack, True, "official", False, "")
        if pack:
            from rc_engine.tasks import variation
            variation.load_eval_profile(pack)
        _READY["pack"] = pack
    m._W["profile"] = profile                 # sub10 run_one re-applies _W["profile"] to the task at reset
    m._W["cell"]._get(task).profile = profile
    _READY["cell"] = m._W["cell"]
    _READY["plog"] = []
    _READY["s0"] = None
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
    r["plog"] = _READY.get("plog", [])[:400]
    r["s0"] = _READY.get("s0")
    r["pack_dir"] = pack
    r["det_path"] = os.environ.get("RC_DETECTOR_PATH", "/weights/perception/detector.pt")
    if "gpu" not in _READY:
        import subprocess
        try:
            _READY["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                           capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        except Exception:  # noqa: BLE001
            _READY["gpu"] = "?"
    r["gpu_name"] = _READY["gpu"]
    r["profile"] = profile
    r["wall_s"] = round(time.time() - t0, 1)
    return r


def _run_item(item):
    task, seed, profile, pack, extra, arms = item
    out = []
    k = int(seed) % len(arms)
    for name, env in arms[k:] + arms[:k]:
        for key in ARM_KEYS:
            os.environ.pop(key, None)
        os.environ.update(env)
        r = _episode(task, seed, profile, pack)
        r["arm"] = name
        r["arm_env"] = env
        r.update(extra or {})
        out.append(r)
    for key in ARM_KEYS:
        os.environ.pop(key, None)
    return out


@app.function(cpu=float(PROCS + 2), memory=4096 * PROCS, timeout=6 * 3600, gpu=GPU, max_containers=GPUS)
def batch(items: list):
    from multiprocessing import get_context
    with get_context("spawn").Pool(PROCS, maxtasksperchild=6) as pool:
        for rows in pool.imap_unordered(_run_item, items):
            yield rows


@app.local_entrypoint()
def main(plan: str, arms: str = "base=;sh=RC_STATEHEAD=1", out: str = "", skip: str = ""):
    import random
    A = parse_arms(arms)
    P = json.loads(Path(plan).read_text())
    items = [(x[0], int(x[1]), x[2], x[3], x[4] if len(x) > 4 else {}, A) for x in P]
    done = set()
    rows = []
    if skip and Path(skip).exists():
        rows = json.loads(Path(skip).read_text())["episodes"]
        done = {(r["task"], int(r["seed"]), r["profile"], r.get("pack_dir", "")) for r in rows}
        items = [it for it in items if (it[0], it[1], it[2], it[3]) not in done]
    random.Random(0).shuffle(items)
    n = max(1, min(GPUS, len(items) // PROCS))
    chunks = [items[i::n] for i in range(n)]
    path = Path(out or f"/tmp/statehead_ab_{int(time.time())}.json")
    print(f"[dw-ab] {len(items)} items x {len(A)} arms ({[a for a, _ in A]}), {n} containers, engine {ENGINE}, "
          f"weights {WEIGHTS}", flush=True)
    t0 = time.time()
    _collect(_iter_batches(batch, chunks), rows, path, t0, len(items) + len(done))
    path.write_text(json.dumps({"episodes": rows, "args": {"plan": plan, "arms": arms, "engine": str(ENGINE),
                                                           "weights": str(WEIGHTS)}}, default=str))
    print(f"[dw-ab] wrote {path} in {time.time() - t0:.0f}s")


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


def _collect(gen_rows, rows, path, t0, total):
    for group in gen_rows:
        if isinstance(group, Exception):
            print(f"[dw-ab] container error {group!r}", flush=True)
            continue
        for r in group:
            rows.append(r)
        r0 = group[0]
        pts = " ".join(f"{r['arm']}={r.get('points', 0):.1f}" for r in group)
        print(f"[dw-ab] {len(rows) // max(1, len(group))}/{total} {r0['task'][:30]:30s} s{r0['seed']} "
              f"{r0.get('profile')}/{r0.get('profile_played', '?')} {pts} {r0.get('error', '')}", flush=True)
        if len(rows) % 60 < len(group):
            path.write_text(json.dumps({"episodes": rows}, default=str))
