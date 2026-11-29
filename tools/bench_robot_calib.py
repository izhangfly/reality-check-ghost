"""Offline A/B for RC_CALIB_ROBOT (robot-anchored tripod calibration) vs the release calibration (RC_CALIB_WIDE2).

Local CPU, no Modal. Builds step-0 scenes on the in-process engine with the tripods jittered like the engine's
variation profiles (uniform +-pos per axis, rotvec +-rot per axis, applied exactly as TabletopEnv._apply_cameras),
caches them (renders are the slow part), then runs `vision.estimate_scene(obs)` per arm and reports, vs truth:
step-0 tripod position error (mm) and rotation error (deg), table-plane ray error, part xy error (median, p90,
share > 20 mm, share > 50 mm) and the calibration time per call (both tripods).

Adapted from Gyro-1's tools/bench_hybrid_selfcal.py (branch gyro1-hybrid-selfcal).

    PYTHONPATH=$RC_ENGINE:submission/fastener_v3:. RC_ENGINE=<pack>/engine RC_WEIGHTS_DIR=<weights> MUJOCO_GL=egl \
        nice python tools/bench_robot_calib.py --n-per-task 10 --levels public,s30,s50 \
        --arms "wide2=;robot=RC_CALIB_ROBOT=1" --cache /tmp/robcal_scenes
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "submission" / "fastener_v3")):
    if p not in sys.path:
        sys.path.insert(0, p)

LEVELS = {"public": (0.015, 1.5), "s30": (0.030, 2.5), "s50": (0.050, 3.5)}


def build_scenes(tasks: list[str], n_per_task: int, pos_m: float, rot_deg: float, seed0: int) -> list:
    import mujoco

    from rc.common.types import obs_to_envelope
    from rc.sim.tabletop_env import TabletopCell

    cell = TabletopCell(render=True)
    scenes = []
    for ti, task in enumerate(tasks):
        for k in range(n_per_task):
            seed = seed0 + k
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
                gt_cams[name] = (np.asarray(env.data.cam_xpos[idx], float).copy(),
                                 np.asarray(env.data.cam_xmat[idx], float).reshape(3, 3).copy())
            truth = {}
            for n, tp in env._parts.items():
                p, _ = env.part_pose(n)
                if p[2] > -0.1:
                    truth[n] = (tp.part.shape, np.asarray(p, float).copy())
            scenes.append({"id": f"{task}-{seed}", "req": req, "gt": gt_cams, "truth": truth})
    return scenes


def _pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


def eval_arm(scenes: list, env_set: dict, label: str) -> dict:
    from vlm_local.classical import detector as D
    from vlm_local.classical import vision as V

    saved = {k: os.environ.get(k) for k in env_set}
    os.environ.update(env_set)
    D.warmup_detector()
    cam_pos, cam_rot, tbl_ray, part_xy, cal_ms, rows = [], [], [], [], [], []
    pt_tbl = np.array([0.65, -0.15, 0.0])
    orig_cal = V._calibrate_side_camera
    acc = [0.0]

    def timed_cal(*a, **k):
        t0 = time.perf_counter()
        out = orig_cal(*a, **k)
        acc[0] += (time.perf_counter() - t0) * 1000.0
        return out

    V._calibrate_side_camera = timed_cal
    try:
        for sc in scenes:
            V._HINT_CACHE.clear()
            V._TRIPOD_CACHE.clear()
            D._PRED_MEMO = None
            acc[0] = 0.0
            res = V.estimate_scene(sc["req"])
            cal_ms.append(acc[0])
            row = {"id": sc["id"], "cal_ms": acc[0]}
            for name in ("left", "right"):
                tp, tR = sc["gt"][name]
                est = res["cameras"][name]
                ep = float(np.linalg.norm(est.pos - tp)) * 1000.0
                er = math.degrees(math.acos(np.clip(0.5 * (np.trace(tR.T @ est.mat) - 1.0), -1.0, 1.0)))
                cam_pos.append(ep)
                cam_rot.append(er)
                row[name] = (round(ep, 1), round(er, 2))
                true_cam = V.Camera(name, tp, tR, V.SIDE_CAMERA_FOVY, est.width, est.height)
                ut, vt, _ = true_cam.project(pt_tbl)
                hit = est.intersect_z(float(ut), float(vt), 0.0)
                tbl_ray.append(float(np.linalg.norm(hit[:2] - pt_tbl[:2])) * 1000.0 if hit is not None else 999.0)
            used: set[str] = set()
            pe = []
            for p in res["parts"]:
                p3 = np.asarray(p["position"], float)
                cands = [(float(np.linalg.norm(p3[:2] - t[1][:2])), tn) for tn, t in sc["truth"].items()
                         if t[0] == p["shape"] and tn not in used]
                if cands:
                    d, tn = min(cands)
                    used.add(tn)
                    part_xy.append(d * 1000.0)
                    pe.append(round(d * 1000.0, 1))
            row["parts"] = pe
            rows.append(row)
    finally:
        V._calibrate_side_camera = orig_cal
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    n = len(part_xy)
    out = {
        "arm": label, "n_scenes": len(scenes), "n_parts": n,
        "cam_pos_med": float(np.median(cam_pos)), "cam_pos_p90": _pct(cam_pos, 90),
        "cam_rot_med": float(np.median(cam_rot)), "cam_rot_p90": _pct(cam_rot, 90),
        "tbl_ray_med": float(np.median(tbl_ray)), "tbl_ray_p90": _pct(tbl_ray, 90),
        "part_xy_med": float(np.median(part_xy)) if n else float("nan"), "part_xy_p90": _pct(part_xy, 90),
        "part_gt20": sum(x > 20 for x in part_xy) / max(n, 1), "part_gt50": sum(x > 50 for x in part_xy) / max(n, 1),
        "cal_ms_med": float(np.median(cal_ms)), "cal_ms_p90": _pct(cal_ms, 90), "rows": rows,
    }
    print(f"{label:10s} cam_pos med {out['cam_pos_med']:5.1f} p90 {out['cam_pos_p90']:5.1f} mm | rot med "
          f"{out['cam_rot_med']:4.2f} p90 {out['cam_rot_p90']:4.2f} deg | tbl_ray med {out['tbl_ray_med']:5.1f} p90 "
          f"{out['tbl_ray_p90']:5.1f} | part_xy med {out['part_xy_med']:5.1f} p90 {out['part_xy_p90']:5.1f} "
          f">20 {100 * out['part_gt20']:4.1f}% >50 {100 * out['part_gt50']:4.1f}% (n {n}) | cal {out['cal_ms_med']:4.0f} ms "
          f"(per scene, both tripods; p90 {out['cal_ms_p90']:4.0f})", flush=True)
    return out


def parse_arms(text: str) -> list[tuple[str, dict]]:
    arms = []
    for part in text.split(";"):
        if not part.strip():
            continue
        name, _, kv = part.partition("=")
        env = {}
        for x in kv.split(","):
            if "=" in x:
                k, v = x.split("=", 1)
                env[k.strip()] = v.strip()
        arms.append((name.strip(), env))
    return arms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="bolt_and_nut_to_fixture,bolt_to_tray")
    ap.add_argument("--n-per-task", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--levels", default="public,s30,s50")
    ap.add_argument("--arms", default="wide2=;robot=RC_CALIB_ROBOT=1")
    ap.add_argument("--cache", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--build-only", action="store_true")
    args = ap.parse_args()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    results = {}
    for lv in [x.strip() for x in args.levels.split(",") if x.strip()]:
        pos_m, rot_deg = LEVELS[lv]
        cp = Path(args.cache) / f"{lv}_{args.seed0}_{args.n_per_task}_{'+'.join(tasks)}.pkl" if args.cache else None
        if cp is not None and cp.is_file():
            scenes = pickle.loads(cp.read_bytes())
        else:
            t0 = time.time()
            scenes = build_scenes(tasks, args.n_per_task, pos_m, rot_deg, args.seed0)
            print(f"[built {len(scenes)} scenes {lv} in {time.time() - t0:.0f}s]", flush=True)
            if cp is not None:
                cp.parent.mkdir(parents=True, exist_ok=True)
                cp.write_bytes(pickle.dumps(scenes))
        if args.build_only:
            continue
        print(f"\n=== {lv}: tripod jitter +-{pos_m * 1000:.0f} mm / +-{rot_deg:.1f} deg, {len(scenes)} scenes ===", flush=True)
        results[lv] = [eval_arm(scenes, env, name) for name, env in parse_arms(args.arms)]
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
