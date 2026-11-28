"""Which views give the best fixture pose on the real cell? Fits the fixture silhouette with the vision code's own
`_fit_fixture_pose` from: the left goal view at the nominal tripod pose (the shipped path), the side views at their
nominal poses, the wrist view alone (its pose is exact: forward kinematics), and wrist + sides. Prints xy and yaw
errors against simulator truth.

    RC_CELL=real python tools/diag_fixture_fit.py --seeds 0-9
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
    from vlm_local.classical import vision as V  # type: ignore
    cell = TabletopCell()
    errs: dict[str, list] = {}
    for task in a.tasks.split(","):
        for seed in parse_seeds(a.seeds):
            obs = cell.reset(task, seed)
            req = obs_to_envelope(obs, "f", cameras=("wrist", "left", "right"), goal_camera="goal")
            fp = cell.env.fixture_pose
            imgs = {k: V._decode_image(v) for k, v in req["images"].items()}
            goal = req.get("goal") if isinstance(req.get("goal"), dict) else {}
            gimgs = {k: V._decode_image(v) for k, v in goal.items()}
            caps = V._ur12e_capsules(req.get("proprio") or {})
            views = {}
            for name in ("left", "right"):
                H, W = imgs[name].shape[:2]
                p, m = V.side_camera_pose(name)
                cam = V.Camera(name, p, m, V.SIDE_CAMERA_FOVY, W, H)
                sf, _, gf, gc = V._edge_maps(imgs[name])
                views[name] = (cam, sf, gf, gc, V._project_capsules_mask(caps, cam, pad_px=5.0))
                if name in gimgs:
                    gsf, _, ggf, ggc = V._edge_maps(gimgs[name])
                    views["goal_" + name] = (cam, gsf, ggf, ggc, None)
            H, W = imgs["wrist"].shape[:2]
            wcam = V._wrist_camera_from_proprio(req.get("proprio") or {}, W, H)
            if wcam is not None:
                sf, _, gf, gc = V._edge_maps(imgs["wrist"])
                views["wrist"] = (wcam, sf, gf, gc, V._project_capsules_mask(caps, wcam, pad_px=5.0))
            combos = {"goal_left": ["goal_left"], "sides": ["left", "right"], "wrist": ["wrist"],
                      "wrist+sides": ["wrist", "left", "right"], "goal_lr+wrist": ["goal_left", "goal_right", "wrist"]}
            line = []
            for key, names in combos.items():
                vs = [views[n] for n in names if n in views]
                if len(vs) != len(names):
                    continue
                (fx, fy, fyaw), conf = V._fit_fixture_pose(vs)
                e_xy = 1000 * math.hypot(fx - fp.x, fy - fp.y)
                e_yaw = math.degrees(math.atan2(math.sin(fyaw - fp.yaw), math.cos(fyaw - fp.yaw)))
                errs.setdefault(key, []).append((e_xy, abs(e_yaw)))
                line.append(f"{key} {e_xy:5.1f}mm {e_yaw:+5.1f}deg")
            print(task, seed, " | ".join(line), flush=True)
    for key, v in errs.items():
        v = np.array(v)
        print(f"{key:14s} xy median {np.median(v[:, 0]):5.1f} mm (p90 {np.percentile(v[:, 0], 90):5.1f}), "
              f"yaw median {np.median(v[:, 1]):4.1f} deg (n {len(v)})")


if __name__ == "__main__":
    main()
