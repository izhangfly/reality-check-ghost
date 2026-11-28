"""Paired same-container A/B of RC_WRIST_SURVEY (#117) on the judged-like package path (camera, --state perception).

Copy of the statehead A/B harness (tools/statehead_ab.py, #123) with RC_WRIST_SURVEY in the arm keys and an eval-only
hook that logs, around every survey look, the surveyed part's xy error to the nearest true part (row field ws_truth).
Every plan item runs all arms back to back in ONE process (order rotated by seed). Needs the judge-timing harness
(tools/eval_teacher_submission.py + tools/eval_timing.py from #120/#131) and the packs named in the plan.

    MODAL_PROFILE=<workspace> RC_ENGINE=<pack b19c5a6>/engine RC_WEIGHTS_DIR=<det_alex_v1> RC_MODAL_GPU=L40S \
        modal run tools/wsurvey_ab.py --plan plan.json --arms "base=;ws=RC_WRIST_SURVEY=1" --out ab.json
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
GPU = os.environ.get("RC_MODAL_GPU", "L40S") or None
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
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)
app = modal.App(os.environ.get("RC_AB_APP", "alex-wsurvey-ab"), image=image)
_READY: dict = {}
ARM_KEYS = ("RC_WRIST_SURVEY", "RC_STATEHEAD", "RC_STATEHEAD_KIT", "RC_STATEHEAD_CLS_MIN", "RC_STATEHEAD_KIT_MIN")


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
    GP.Estimator._full = _full


def _install_survey_truth() -> None:
    """Eval only: around each survey look, the part's xy error to the nearest true part of its shape (mm), before/after."""
    import ghost.perception as GP
    if getattr(GP.Estimator, "_ws_look", None) is not None or not hasattr(GP.Estimator, "_survey_look"):
        return
    GP.Estimator._ws_look = GP.Estimator._survey_look

    def look(self, obs, step, name):
        import numpy as np
        from rc.oracle.fastener_state import TruthSource

        def err(p):
            tr = TruthSource(_READY.get("cell")).observe(step).parts
            ds = [(float(np.linalg.norm(np.asarray(t.pos[:2]) - np.asarray(p.pos[:2]))), t) for t in tr.values() if t.shape == p.shape]
            if not ds:
                return None
            d, t = min(ds, key=lambda x: x[0])
            return [round(1000 * d, 1), t.cls(), p.cls(), [round(float(v), 3) for v in t.pos], t.kit_id]
        b = err(self.state.parts[name]) if name in self.state.parts else None
        GP.Estimator._ws_look(self, obs, step, name)
        a = err(self.state.parts[name]) if name in self.state.parts else None
        _READY.setdefault("wslog", []).append([step, name, b, a])
    GP.Estimator._survey_look = look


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
    m._W["profile"] = None
    m._W["cell"]._get(task).profile = profile
    _READY["cell"] = m._W["cell"]
    _READY["plog"] = []
    _READY["wslog"] = []
    try:
        _install_survey_truth()
    except Exception as exc:  # noqa: BLE001
        _READY["wslog"].append(["install_err", repr(exc)[:120]])
    try:
        _install_truth_log()
    except Exception as exc:  # noqa: BLE001
        _READY["plog"].append(["install_err", repr(exc)[:120]])
    t0 = time.time()
    dmod = sys.modules.get("vlm_local.classical.detector")
    if dmod is not None:
        getattr(dmod, "SH_STATS", {}).clear()
    try:
        r = m.run_one((task, int(seed), False))
    except Exception as exc:  # noqa: BLE001
        r = {"task": task, "seed": seed, "error": repr(exc), "points": 0.0, "success": False, "steps": 0}
    dmod = sys.modules.get("vlm_local.classical.detector")
    r["sh_stats"] = {k: round(v, 1) for k, v in getattr(dmod, "SH_STATS", {}).items()}
    r["plog"] = _READY.get("plog", [])[:400]
    r["ws_truth"] = _READY.get("wslog", [])[:20]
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
    print(f"[ws-ab] {len(items)} items x {len(A)} arms ({[a for a, _ in A]}), {n} containers, engine {ENGINE}, "
          f"weights {WEIGHTS}", flush=True)
    t0 = time.time()
    _collect(_iter_batches(batch, chunks), rows, path, t0, len(items) + len(done))
    path.write_text(json.dumps({"episodes": rows, "args": {"plan": plan, "arms": arms, "engine": str(ENGINE),
                                                           "weights": str(WEIGHTS)}}, default=str))
    print(f"[ws-ab] wrote {path} in {time.time() - t0:.0f}s")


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
            print(f"[ws-ab] container error {group!r}", flush=True)
            continue
        for r in group:
            rows.append(r)
        r0 = group[0]
        pts = " ".join(f"{r['arm']}={r.get('points', 0):.1f}" for r in group)
        print(f"[ws-ab] {len(rows) // max(1, len(group))}/{total} {r0['task'][:30]:30s} s{r0['seed']} "
              f"{r0.get('profile')}/{r0.get('profile_played', '?')} {pts} {r0.get('error', '')}", flush=True)
        if len(rows) % 60 < len(group):
            path.write_text(json.dumps({"episodes": rows}, default=str))
