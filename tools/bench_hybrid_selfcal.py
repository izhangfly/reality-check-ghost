"""Offline A/B benchmark for RC_CAL_HYBRID_PNP on public (15 mm / 1.5 deg) and eval (50 mm / 3.5 deg) tripod jitter.

Measures end-to-end `vision.estimate_scene(obs)` step-0 part error (median, p90, >20 mm, >50 mm),
tripod camera pose error (pos mm, rot deg), table-plane (z=0.0) ray error, and per-call latency across >=20 scenes.

Usage:
    . tools/env.sh
    PYTHONPATH=submission/fastener_v3:$PYTHONPATH \
    RC_ENGINE=/Volumes/YES/rc/org/pack-a4979fc/reality-check-practice/engine \
    RC_WEIGHTS_DIR=/Volumes/YES/rc/weights/kestrel_3e3a6a1 \
    python tools/bench_hybrid_selfcal.py --n-per-task 10
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "submission" / "fastener_v3")):
    if p not in sys.path:
        sys.path.insert(0, p)


def build_scenes(cell, tasks: list[str], n_per_task: int, pos_m: float, rot_deg: float):
    from rc.common.types import obs_to_envelope

    scenes = []
    for ti, task in enumerate(tasks):
        for seed in range(n_per_task):
            cell.reset(task, seed)
            env = cell.env
            rng = np.random.default_rng(10000 * (ti + 1) + seed)
            m = env.model
            pos0, quat0, fovy0 = env._camera_base
            m.cam_pos[:], m.cam_quat[:], m.cam_fovy[:] = pos0, quat0, fovy0
            for name in ("left", "right"):
                idx = m.camera(name).id
                dp = rng.uniform(-pos_m, pos_m, 3)
                dr = np.radians(rng.uniform(-rot_deg, rot_deg, 3))
                m.cam_pos[idx] = pos0[idx] + dp
                q = quat0[idx].copy()
                mujoco.mju_quatIntegrate(q, dr, 1.0)
                m.cam_quat[idx] = q
            mujoco.mj_forward(m, env.data)
            obs = cell._to_obs(env._obs(), 0)
            req = obs_to_envelope(obs, f"{task}-{seed}", cameras=("wrist", "left", "right"), goal_camera="goal")
            req["step"] = 0
            gt_cams = {}
            for name in ("left", "right"):
                idx = m.camera(name).id
                gt_cams[name] = (
                    np.asarray(env.data.cam_xpos[idx], dtype=float).copy(),
                    np.asarray(env.data.cam_xmat[idx], dtype=float).reshape(3, 3).copy(),
                )
            truth = {}
            for n, tp in env._parts.items():
                p, _ = env.part_pose(n)
                if p[2] > -0.1:
                    truth[n] = (tp.part.shape, np.asarray(p, dtype=float).copy())
            scenes.append((req, gt_cams, truth))
    return scenes


def eval_arm(scenes, flag_val: str, label: str) -> dict:
    from vlm_local.classical import detector as D
    from vlm_local.classical import vision as V

    os.environ["RC_CAL_HYBRID_PNP"] = flag_val
    # Warm up YOLO once so first-call JIT load doesn't skew latency stats
    D.warmup_detector()

    cam_pos, cam_rot, tbl_ray, part_xy, part_3d, e2e_ms, cal_ms = [], [], [], [], [], [], []
    pt_tbl = np.array([0.65, -0.15, 0.0], dtype=float)

    orig_cal = V._calibrate_side_camera
    cal_acc = [0.0]

    def timed_cal(*args, **kwargs):
        t0 = time.perf_counter()
        out = orig_cal(*args, **kwargs)
        cal_acc[0] += (time.perf_counter() - t0) * 1000.0
        return out

    V._calibrate_side_camera = timed_cal
    try:
        for req, gt_cams, truth in scenes:
            V._HINT_CACHE.clear()
            V._TRIPOD_CACHE.clear()
            D._PRED_MEMO = None
            cal_acc[0] = 0.0
            t0 = time.perf_counter()
            res = V.estimate_scene(req)
            e2e_ms.append((time.perf_counter() - t0) * 1000.0)
            cal_ms.append(cal_acc[0])

            for name in ("left", "right"):
                tp, tR = gt_cams[name]
                est = res["cameras"][name]
                cam_pos.append(float(np.linalg.norm(est.pos - tp)) * 1000.0)
                cam_rot.append(math.degrees(math.acos(np.clip(0.5 * (np.trace(tR.T @ est.mat) - 1.0), -1.0, 1.0))))
                true_cam = V.Camera(name, tp, tR, V.SIDE_CAMERA_FOVY, est.width, est.height)
                ut, vt, _ = true_cam.project(pt_tbl)
                hit = est.intersect_z(float(ut), float(vt), 0.0)
                tbl_ray.append(float(np.linalg.norm(hit[:2] - pt_tbl[:2])) * 1000.0 if hit is not None else 999.0)

            used: set[str] = set()
            for p in res["parts"]:
                p3 = np.asarray(p["position"], dtype=float)
                cands = [
                    (float(np.linalg.norm(p3[:2] - t[1][:2])), tn)
                    for tn, t in truth.items()
                    if t[0] == p["shape"] and tn not in used
                ]
                if cands:
                    _, tn = min(cands)
                    used.add(tn)
                    t3 = truth[tn][1]
                    part_xy.append(float(np.linalg.norm(p3[:2] - t3[:2])) * 1000.0)
                    part_3d.append(float(np.linalg.norm(p3 - t3)) * 1000.0)
    finally:
        V._calibrate_side_camera = orig_cal

    n = len(part_xy)
    print(
        f"{label:14s} | "
        f"cam_pos med={np.median(cam_pos):5.1f} p90={np.percentile(cam_pos, 90):5.1f} | "
        f"rot med={np.median(cam_rot):4.2f} p90={np.percentile(cam_rot, 90):4.2f} | "
        f"tbl_ray med={np.median(tbl_ray):4.1f} p90={np.percentile(tbl_ray, 90):5.1f} | "
        f"part_xy med={np.median(part_xy):4.1f} p90={np.percentile(part_xy, 90):5.1f} "
        f">20={sum(x > 20 for x in part_xy):2d}/{n} >50={sum(x > 50 for x in part_xy):2d}/{n} | "
        f"3d med={np.median(part_3d):4.1f} p90={np.percentile(part_3d, 90):5.1f} | "
        f"cal_ms={np.median(cal_ms):5.1f} e2e_ms={np.median(e2e_ms):5.0f}"
    )
    return {
        "cam_pos_med": float(np.median(cam_pos)),
        "cam_pos_p90": float(np.percentile(cam_pos, 90)),
        "cam_rot_med": float(np.median(cam_rot)),
        "cam_rot_p90": float(np.percentile(cam_rot, 90)),
        "tbl_ray_med": float(np.median(tbl_ray)),
        "tbl_ray_p90": float(np.percentile(tbl_ray, 90)),
        "part_xy_med": float(np.median(part_xy)),
        "part_xy_p90": float(np.percentile(part_xy, 90)),
        "part_xy_gt20": int(sum(x > 20 for x in part_xy)),
        "part_xy_gt50": int(sum(x > 50 for x in part_xy)),
        "n_parts": n,
        "cal_ms_med": float(np.median(cal_ms)),
        "e2e_ms_med": float(np.median(e2e_ms)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="bolt_and_nut_to_fixture,bolt_to_tray")
    ap.add_argument("--n-per-task", type=int, default=10)
    args = ap.parse_args()

    from rc.sim.tabletop_env import TabletopCell

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    cell = TabletopCell(render=True)

    for pname, pos_m, rot_deg in (("public", 0.015, 1.5), ("eval", 0.050, 3.5)):
        scenes = build_scenes(cell, tasks, args.n_per_task, pos_m, rot_deg)
        print(f"\n=== {pname.upper()} jitter (pos=+-{pos_m*1000:.0f}mm, rot=+-{rot_deg:.1f}deg, N={len(scenes)} scenes) ===")
        eval_arm(scenes, "0", "flag=0 (base)")
        eval_arm(scenes, "1", "flag=1 (hyb)")


if __name__ == "__main__":
    main()
