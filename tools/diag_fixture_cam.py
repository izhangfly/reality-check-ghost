"""Step-0 fixture and seat pose on the camera path vs simulator truth, per seed, with the stages of the wrist fit.

The package perception (`submission/teacher`, the judged path) fixes the fixture once, from the step-0 home view:
`vision._wrist_fixture_hint` (detector seat keypoints in the wrist view -> rigid fit -> every seat refined on its
mouth rim -> minus `cell.SEAT_RIM_BIAS` -> rigid re-fit, accepted if residual < 6 mm and within 2 cm), else the
silhouette/goal-image fit. This tool reruns those stages on the same step-0 request and reports, per seed:

    kp       keypoint rigid fit (no rims)
    rim0     rim refinement WITHOUT the bias table
    rim      rim refinement with the bias table (what the package uses when accepted)
    used     the fixture the teacher actually gets (`vision.estimate_scene`)
    + per-seat raw rim centre - true seat (the empirical rim bias of this engine's home view)

    python tools/diag_fixture_cam.py --seeds 7000-7003                     # local (needs ultralytics)
    modal run tools/modal_nut_diag.py --mode fixture --tasks ... --seeds 7000-7039   # fan-out (GPU: RC_MODAL_GPU)

Eval only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "tools"), str(ROOT / "submission" / "teacher")):
    if p not in sys.path:
        sys.path.insert(0, p)

_W: dict = {}


def init(pack: str = "") -> None:
    from eval_fastener import limit_threads
    limit_threads()
    from rc.sim.tabletop_env import TabletopCell
    if pack:
        from tools.fastener_pack import register_pack
        register_pack(pack)
    _W["cell"] = TabletopCell(render=True)
    from policy.teacher import TeacherPolicy
    pol = TeacherPolicy()
    pol.load()
    _W["pol"] = pol


def _mm(v) -> list:
    return [round(float(t) * 1000, 2) for t in v]


def _fix_err(fx, fy, fyaw, truth) -> dict:
    return {"dx_mm": round((fx - truth.x) * 1000, 2), "dy_mm": round((fy - truth.y) * 1000, 2),
            "dyaw_deg": round(math.degrees((fyaw - truth.yaw + math.pi) % (2 * math.pi) - math.pi), 3)}


def _seat_errs(seats_xyz: dict, truth_seats: dict) -> dict:
    out = {}
    for sid, v in seats_xyz.items():
        if sid in truth_seats and sid != "tray":
            out[sid] = _mm(np.asarray(v[:2], float) - truth_seats[sid].xy)
    return out


def stages(obs: dict, truth_fix, truth_seats: dict) -> dict:
    """Re-run `_wrist_fixture_hint`'s stages on one step-0 request (mirrors vision.py; read-only)."""
    from vlm_local.classical import cell as _cell  # type: ignore
    from vlm_local.classical import detector as _det  # type: ignore
    from vlm_local.classical import vision as V  # type: ignore
    out: dict = {"at_home": bool(V._at_home(obs)), "fixture_colour": _cell.FIXTURE_COLOUR}
    ee = np.asarray((obs.get("proprio") or {}).get("ee_pos") or [0, 0, 0], float)[:3]
    out["ee_minus_home_mm"] = _mm(ee - np.asarray(_cell.HOME_EE_OBS, float)) if _cell.HOME_EE_OBS else None
    det = _det.get_detector()
    img = V._decode_image((obs.get("images") or {}).get("wrist"))
    cams = _det.build_nominal_cameras(obs, {"wrist": img})
    fx_dets = [d for d in det.predict_views({"wrist": img}).get("wrist", []) if d.kind == "fixture"]
    out["n_fixture_dets"] = len(fx_dets)
    if not fx_dets or "wrist" not in cams:
        return out
    best = max(fx_dets, key=lambda d: d.conf)
    out["det_conf"] = round(float(best.conf), 3)
    r = _det.reconstruct_fixture({"wrist": best}, {"wrist": cams["wrist"]}, det.fixture_kpt_seats, det.fixture_seat_spec)
    out["kp_detected"] = bool(r.get("detected"))
    out["kp_observed_seats"] = sorted((r.get("observed_seats") or {}).keys())
    if not r.get("detected"):
        return out
    kx, ky, kyaw = float(r["fixture_position"][0]), float(r["fixture_position"][1]), float(r["fixture_yaw"])
    out["kp"] = _fix_err(kx, ky, kyaw, truth_fix)
    s0, meta = V._seats_from_fixture_pose(kx, ky, kyaw)
    out["kp_seats"] = _seat_errs(s0, truth_seats)
    G = V._grad_mag(img)
    raw, local = {}, {}
    for sid in det.fixture_kpt_seats.values():
        m = meta.get(sid) or {}
        if m.get("kind") == "hole_vertical":
            r0 = 0.5 * float(m["diameter"])
            radii = [r0, r0 + 0.004, r0 + 0.008]
        elif m.get("kind") == "hex_pocket":
            af = float(m["across_flats"])
            radii = [0.5 * af, 0.5245 * af, 0.97 * af / math.sqrt(3)]
        else:
            continue
        top = float(det.fixture_seat_spec[sid][1]) if sid in det.fixture_seat_spec else V.FIXTURE_BLOCK_TOP_Z
        c = V._refine_seat_rim(G, cams["wrist"], np.asarray(s0[sid][:2], float), top, radii)
        raw[sid] = c
        if sid in det.fixture_seat_spec:
            local[sid] = det.fixture_seat_spec[sid][0]
    out["rim_raw_seats"] = {sid: _mm(c - truth_seats[sid].xy) for sid, c in raw.items() if sid in truth_seats}
    for tag, use_bias in (("rim0", False), ("rim", True)):
        ids = [s for s in raw if s in local]
        world = [raw[s] - (np.asarray(_cell.SEAT_RIM_BIAS.get(s, (0.0, 0.0)), float) if use_bias else 0.0) for s in ids]
        if len(world) < 4:
            continue
        fx2, fy2, fyaw2, res = _det._fit_rigid_2d(np.asarray([local[s] for s in ids], float), np.asarray(world, float),
                                                 np.ones(len(world)))
        ok = float(np.max(res)) < 0.006 and math.hypot(fx2 - kx, fy2 - ky) < 0.02
        s2, _m2 = V._seats_from_fixture_pose(fx2, fy2, fyaw2)
        out[tag] = {**_fix_err(fx2, fy2, fyaw2, truth_fix), "res_max_mm": round(float(np.max(res)) * 1000, 2),
                    "accepted": bool(ok), "seats": _seat_errs(s2, truth_seats)}
    return out


def run_one(job: tuple) -> dict:
    task, seed = job[0], job[1]
    from rc.common.types import obs_to_envelope
    from rc.oracle.fastener_state import TruthSource
    cell = _W["cell"]
    t0 = time.time()
    try:
        obs = cell.reset(task, seed, nudge=False)
        env_d = obs_to_envelope(obs, f"{task}-{seed}-fx", cameras=("wrist", "left", "right"), goal_camera="goal")
        ts = TruthSource(cell)
        tf, tseats = ts._fixture, ts._seats
        row = {"task": task, "seed": seed, "truth_fixture": [round(tf.x, 4), round(tf.y, 4),
                                                             round(math.degrees(tf.yaw), 2)]}
        row["stages"] = stages(env_d, tf, tseats)
        from vlm_local.classical import vision as V  # type: ignore
        V._HINT_CACHE.clear()
        raw = V.estimate_scene(env_d)
        fx, fy, _ = raw.get("fixture_position", [0, 0, 0])
        fyaw = float(raw.get("fixture_yaw", 0.0))
        row["used"] = {**_fix_err(float(fx), float(fy), fyaw, tf),
                       "seats": _seat_errs(raw.get("seats") or {}, tseats),
                       "source": raw.get("perception_source"), "rim_residual_max": raw.get("rim_residual_max"),
                       "fixture_confidence": raw.get("fixture_confidence")}
        row["wall_s"] = round(time.time() - t0, 1)
        return row
    except Exception as exc:  # noqa: BLE001
        import traceback
        return {"task": task, "seed": seed, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-1200:]}


def batch_init(state: str, pack: str) -> None:
    os.chdir(str(ROOT))
    init(pack)


def batch_one(job) -> dict:
    r = run_one(job)
    r["host"] = os.uname().nodename
    return r


def main() -> None:
    from eval_fastener import parse_seeds
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="bolt_and_nut_to_fixture")
    ap.add_argument("--pack", default="")
    ap.add_argument("--seeds", default="7000-7003")
    ap.add_argument("--out", default="/tmp/fixture_diag.json")
    a = ap.parse_args()
    init(a.pack)
    rows = [run_one((t, s)) for t in a.tasks.split(",") for s in parse_seeds(a.seeds)]
    for r in rows:
        print(json.dumps({k: r.get(k) for k in ("task", "seed", "used", "error")}))
    Path(a.out).write_text(json.dumps(rows, indent=1, default=str))


if __name__ == "__main__":
    main()
