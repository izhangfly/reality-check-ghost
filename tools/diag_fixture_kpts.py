"""Fixture pose from the detector's seat keypoints on the real cell, against simulator truth.

Variants: `wrist` (step-0 wrist view only: the camera pose is exact from forward kinematics, keypoints cast onto the
seat-top plane), `tri` (wrist + both tripods at their nominal poses, triangulated, the detector's own path),
`classical` (the silhouette fit the hybrid uses). Uses the detector in $RC_WEIGHTS_DIR.

    RC_CELL=real RC_WEIGHTS_DIR=$RC_STORE/weights/det_real_v1 python tools/diag_fixture_kpts.py --seeds 0-9
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--tasks", default="bolt_to_tray,bolt_and_nut_to_fixture")
    a = ap.parse_args()
    from eval_fastener import limit_threads, parse_seeds
    limit_threads()
    from rc.common.types import obs_to_envelope
    from rc.sim.tabletop_env import TabletopCell
    from vlm_local.classical import detector as D  # type: ignore
    from vlm_local.classical import vision as V  # type: ignore
    det = D.get_detector()
    cell = TabletopCell()
    errs: dict[str, list] = {}
    for task in a.tasks.split(","):
        for seed in parse_seeds(a.seeds):
            obs = cell.reset(task, seed)
            req = obs_to_envelope(obs, "k", cameras=("wrist", "left", "right"), goal_camera="goal")
            fp = cell.env.fixture_pose
            imgs = {k: V._decode_image(v) for k, v in req["images"].items()}
            cams = D.build_nominal_cameras(req, imgs)
            dets = det.predict_views(imgs)
            fix = {v: max((d for d in ds if d.kind == "fixture"), key=lambda d: d.conf, default=None) for v, ds in dets.items()}
            fix = {v: d for v, d in fix.items() if d is not None}
            out = {}
            if "wrist" in fix:
                out["wrist"] = D.reconstruct_fixture({"wrist": fix["wrist"]}, {"wrist": cams["wrist"]}, det.fixture_kpt_seats, det.fixture_seat_spec)
            if fix:
                out["tri"] = D.reconstruct_fixture(fix, cams, det.fixture_kpt_seats, det.fixture_seat_spec)
            cl = V._estimate_scene_classical(req)
            out["classical"] = {"fixture_position": cl["fixture_position"], "fixture_yaw": cl["fixture_yaw"], "seats": cl.get("seats", {})}
            if "wrist" in out and "tri" in out:      # average of the two fits
                w, t = out["wrist"], out["tri"]
                fx = 0.5 * (w["fixture_position"][0] + t["fixture_position"][0])
                fy = 0.5 * (w["fixture_position"][1] + t["fixture_position"][1])
                fyaw = math.atan2(math.sin(w["fixture_yaw"]) + math.sin(t["fixture_yaw"]), math.cos(w["fixture_yaw"]) + math.cos(t["fixture_yaw"]))
                seats, _ = V._seats_from_fixture_pose(fx, fy, fyaw)
                out["mean"] = {"fixture_position": [fx, fy, 0.0], "fixture_yaw": fyaw, "seats": seats}
            true_seats = {sid: np.asarray(st.xy, float) for sid, st in cell.env.seats.items() if sid != "tray"}
            line = []
            for key, r in out.items():
                fx, fy = r["fixture_position"][:2]
                e_xy = 1000 * math.hypot(fx - fp.x, fy - fp.y)
                e_yaw = math.degrees(math.atan2(math.sin(r["fixture_yaw"] - fp.yaw), math.cos(r["fixture_yaw"] - fp.yaw)))
                se = [1000 * float(np.linalg.norm(np.asarray(r["seats"][sid][:2], float) - xy)) for sid, xy in true_seats.items()
                      if sid in (r.get("seats") or {})]
                seat_max = max(se) if se else float("nan")
                errs.setdefault(key, []).append((e_xy, abs(e_yaw), seat_max))
                line.append(f"{key} {e_xy:5.1f}mm {e_yaw:+5.1f}deg seat<= {seat_max:5.1f}mm")
            print(task, seed, " | ".join(line), flush=True)
    for key, v in errs.items():
        v = np.array(v)
        print(f"{key:10s} origin {np.median(v[:, 0]):5.1f} mm, yaw {np.median(v[:, 1]):4.1f} deg, worst seat median "
              f"{np.nanmedian(v[:, 2]):5.1f} mm (p90 {np.nanpercentile(v[:, 2], 90):5.1f}) (n {len(v)})")


if __name__ == "__main__":
    main()
