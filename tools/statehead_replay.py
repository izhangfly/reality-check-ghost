"""Step-0 perception replay of the statehead flag (no episodes): the judge-time perception (vision.estimate_scene on
the /act request, det_alex_v1 boxes, self-calibrated tripods) runs on the SAME request with RC_STATEHEAD=0 and =1,
and every reconstructed bolt / nut is matched to the nearest true part of its shape (6 cm). Rows: arm, kit / class
(est, true), xy / z / axis error, views, the head's fusion info, and the classical position the head replaced.

Training-type packs only (v3, v4 minus the gate stand-ins, coverage, G2, public), fresh seeds.

    MODAL_PROFILE=naturefiaqueduct RC_ENGINE=<b19c5a6>/engine RC_WEIGHTS_DIR=<det_alex_v1 + statehead> \
        modal run tools/statehead_replay.py --plan plan.json --out replay.jsonl
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ["RC_ENGINE"])
WEIGHTS = Path(os.environ["RC_WEIGHTS_DIR"])
PROCS = int(os.environ.get("RC_MODAL_PROCS", "12"))
GPUS = int(os.environ.get("RC_MODAL_GPUS", "2"))
IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4"]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.15.0", "torchvision==0.29.2")
    .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                 "scipy==1.18.1", "pyyaml==6.0.4", "ultralytics==8.4.216")
    .env({"RC_ENGINE": "/engine", "RC_WEIGHTS_DIR": "/weights", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "2",
          "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "YOLO_OFFLINE": "1",
          "RC_REPLAY_ARMS": os.environ.get("RC_REPLAY_ARMS", "base=0,sh=1")})
    .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
    .add_local_dir(str(WEIGHTS), "/weights", ignore=IGNORE)
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)
app = modal.App(os.environ.get("RC_REPLAY_APP", "alex-statehead-replay"), image=image)
_W: dict = {}


def _setup(pack: str):
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools", "/repo/submission/teacher", "/repo/submission/teacher/ghost/perception"):
        if p not in sys.path:
            sys.path.insert(0, p)
    if _W.get("pack") == pack:
        return
    from fastener_pack import register_pack
    from rc.sim.tabletop_env import TabletopCell
    if pack:
        register_pack(pack)
        from rc_engine.tasks import variation
        variation.load_eval_profile(pack)
    _W["cell"] = TabletopCell()
    _W["pack"] = pack


def _scene(item) -> list:
    import numpy as np
    task, seed, profile, pack = item[:4]
    _setup(pack)
    from rc.common.types import obs_to_envelope
    from rc.oracle.fastener_state import TruthSource
    from ghost import perception as GP
    if "est" not in _W:
        GP.load("/weights")
        _W["est"] = GP._EST
    est = _W["est"]
    cell = _W["cell"]
    cell._get(task).profile = profile
    out = []
    try:
        cell.reset(task, int(seed), nudge=False)
        obs = obs_to_envelope(cell.observe(), "replay", cameras=("wrist", "left", "right"), goal_camera="goal",
                              jpeg_quality=90)
        obs["step"] = 0
        truth = TruthSource(cell).observe(0).parts
        arms = [a.split("=", 1) for a in os.environ.get("RC_REPLAY_ARMS", "base=0,sh=1").split(",")]
        for arm, flag in arms:                 # flag: 0 | 1 | 1v2, optionally @<statehead.ts path>, +K=V extra env
            flag, *extra = flag.split("+")
            for k in ("RC_STATEHEAD_KIT_ONEDGE", "RC_STATEHEAD_KIT_WASHER"):
                os.environ.pop(k, None)
            for kv in extra:
                k, _, v = kv.partition("=")
                os.environ[k] = v
            core, _, path = flag.partition("@")
            os.environ["RC_STATEHEAD"] = core[0]
            os.environ["RC_STATEHEAD_V2"] = "1" if core.endswith("v2") else "0"
            if path:
                os.environ["RC_STATEHEAD_PATH"] = path
            else:
                os.environ.pop("RC_STATEHEAD_PATH", None)
            raw = est.V.estimate_scene(obs)
            for p in raw.get("parts", []):
                shape = p.get("shape")
                if shape not in ("bolt", "nut", "washer"):
                    continue
                pos = np.asarray(p["position"], float)
                best, bd = None, 0.06
                for tn, t in truth.items():
                    if t.shape == shape:
                        d = float(np.linalg.norm(np.asarray(t.pos[:2]) - pos[:2]))
                        if d < bd:
                            best, bd = t, d
                row = {"task": task, "seed": seed, "profile": profile, "arm": arm, "shape": shape, "kit": p["kind"],
                       "pose": p.get("pose"), "views": p.get("views"), "conf": round(float(p["confidence"]), 3),
                       "sh": {k: v for k, v in (p.get("sh") or {}).items() if not k.startswith("c_")},
                       "shd": p.get("shd"), "pos": [round(float(v), 4) for v in pos]}
                if shape == "bolt":
                    a = -np.asarray(p.get("axis_head_to_tip"), float)
                else:
                    a = np.asarray(p.get("axis"), float)
                if best is not None:
                    ta = best.axis
                    row.update(true_kit=best.kit_id, true_cls=best.cls(), xy=round(1000 * bd, 1),
                               true_xy=[round(float(best.pos[0]), 4), round(float(best.pos[1]), 4)],
                               z=round(1000 * float(pos[2] - best.pos[2]), 1),
                               ang=round(math.degrees(math.acos(min(1.0, abs(float(a @ ta)) /
                                                                   max(1e-9, float(np.linalg.norm(a)))))), 1))
                    cp = (p.get("sh") or {}).get("c_pos")
                    if cp is not None:
                        row["c_xy"] = round(1000 * float(np.linalg.norm(np.asarray(cp[:2]) - best.pos[:2])), 1)
                        row["c_pose"] = p["sh"].get("c_pose")
                out.append(row)
        os.environ["RC_STATEHEAD"] = "0"
        os.environ["RC_STATEHEAD_V2"] = "0"
    except Exception as exc:  # noqa: BLE001
        out.append({"task": task, "seed": seed, "error": repr(exc)[:200]})
    return out


@app.function(cpu=float(PROCS + 2), memory=3072 * PROCS, timeout=3 * 3600, gpu="L40S", max_containers=GPUS)
def batch(items: list):
    from multiprocessing import get_context
    with get_context("spawn").Pool(PROCS, maxtasksperchild=40) as pool:
        for rows in pool.imap_unordered(_scene, items):
            yield rows


@app.local_entrypoint()
def main(plan: str, out: str):
    import queue
    import threading
    P = json.loads(Path(plan).read_text())
    P.sort(key=lambda x: x[3])                 # one pack per worker stretch (cell rebuilt on pack change)
    n = max(1, min(GPUS, len(P) // PROCS))
    chunks = [P[i::n] for i in range(n)]
    q: queue.Queue = queue.Queue()

    def pump(ch):
        try:
            for r in batch.remote_gen(ch):
                q.put(r)
        except Exception as exc:  # noqa: BLE001
            q.put([{"error": repr(exc)}])
        q.put(None)
    for ch in chunks:
        threading.Thread(target=pump, args=(ch,), daemon=True).start()
    left, k, t0 = len(chunks), 0, time.time()
    with open(out, "w") as f:
        while left:
            r = q.get()
            if r is None:
                left -= 1
                continue
            k += 1
            for x in r:
                f.write(json.dumps(x) + "\n")
            if k % 50 == 0:
                print(f"[replay] {k}/{len(P)} scenes {time.time() - t0:.0f}s", flush=True)
    print(f"[replay] wrote {out}")
