"""Measure the fastener policy's perception against simulator truth, per part type and pose.

For each seed: reset, run vision.estimate_scene on the step-0 request, match every reported part to the nearest
true part of the same shape, and record size (kit id) accuracy, pose class accuracy and the position error split
into along-axis (signed, + = toward the head / along the true axis) and across-axis parts.

    python tools/calib_fastener_vision.py --seeds 0-59 --workers 6 --out $RC_STORE/runs/fastener/vision_calib.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))
sys.path.insert(0, os.environ.get("RC_FASTENER", str(HERE / "submission" / "fastener")))

_W: dict = {}

from eval_fastener import MAX_WORKERS, limit_threads  # noqa: E402


def _init():
    limit_threads()
    from rc.sim.tabletop_env import TabletopCell
    _W["env"] = TabletopCell()


def one(job):
    task, seed, pack = job
    if pack and not _W.get("pack"):
        from fastener_pack import register_pack
        register_pack(pack)
        _W["pack"] = True
    from eval_fastener import truth_parts
    from rc.common.types import obs_to_envelope
    from vlm_local.classical import vision as V
    env = _W["env"]
    obs = env.reset(task, seed)
    raw = V.estimate_scene(obs_to_envelope(obs, "c", cameras=("wrist", "left", "right"), goal_camera="goal"))
    truth, fix = truth_parts(env)
    goals = {p for p, _ in env.goals()}
    names = [n for n in env.env._parts if env.env.part_pose(n)[0][2] > -0.1]
    rows = []
    used = set()
    for p in raw.get("parts", []):
        pos = np.asarray(p["position"], float)
        best, bd = None, 0.08
        for i, (kit, shape, tpos, axis, pose) in enumerate(truth):
            d = float(np.linalg.norm(tpos[:2] - pos[:2]))
            if shape == p.get("shape") and d < bd and i not in used:
                best, bd = i, d
        if best is None:
            rows.append({"task": task, "seed": seed, "match": None, "est_kind": p.get("kind"), "est_pose": p.get("pose"),
                         "role": p.get("role")})
            continue
        used.add(best)
        kit, shape, tpos, axis, pose = truth[best]
        err = pos - tpos
        a = np.array([axis[0], axis[1], 0.0])
        n = np.linalg.norm(a)
        along = float(np.dot(err[:2], a[:2] / n)) if n > 0.3 else None
        across = float(np.linalg.norm(err[:2] - (along or 0.0) * (a[:2] / n))) if n > 0.3 else float(np.linalg.norm(err[:2]))
        rows.append({"task": task, "seed": seed, "match": kit, "shape": shape, "true_pose": pose, "est_kind": p.get("kind"),
                     "est_pose": p.get("pose"), "role": p.get("role"), "is_goal_part": names[best] in goals if best < len(names) else None,
                     "err_xy": round(float(np.linalg.norm(err[:2])), 4), "err_z": round(float(err[2]), 4),
                     "along": None if along is None else round(along, 4), "across": round(across, 4)})
    missed = [kit for i, (kit, *_r) in enumerate(truth) if i not in used]
    fxe = raw.get("fixture_position", [0, 0])
    fx_err = float(np.hypot(fxe[0] - fix[0], fxe[1] - fix[1]))
    yaw_err = float(np.degrees(np.angle(np.exp(1j * (raw.get("fixture_yaw", 0.0) - fix[2])))))
    return {"rows": rows, "missed": missed, "fixture_err_m": round(fx_err, 4), "fixture_yaw_err_deg": round(yaw_err, 2),
            "task": task, "seed": seed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-29")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="")
    ap.add_argument("--pack", default="", help="also measure the stand-in tasks in this folder (configs/fastener_tasks)")
    ap.add_argument("--only-pack", action="store_true", help="stand-in tasks only")
    a = ap.parse_args()
    from eval_fastener import parse_seeds
    tasks = [] if a.only_pack else ["bolt_to_tray", "bolt_and_nut_to_fixture"]
    if a.pack:
        from fastener_pack import pack_ids
        tasks += pack_ids(a.pack)
    jobs = [(t, s, a.pack) for t in tasks for s in parse_seeds(a.seeds)]
    with get_context("spawn").Pool(min(a.workers, MAX_WORKERS), initializer=_init) as pool:
        res = list(pool.imap_unordered(one, jobs))
    rows = [r for x in res for r in x["rows"] if r.get("match")]
    by = defaultdict(list)
    for r in rows:
        by[(r["match"], r["true_pose"])].append(r)
    print(f"{'part':14s} {'pose':9s} {'n':>3s} {'size_ok':>7s} {'pose_ok':>7s} {'xy_med':>7s} {'along_mean':>10s} {'along_sd':>8s} {'across_med':>10s} {'z_mean':>7s}")
    summary = {}
    for (kit, pose), rs in sorted(by.items()):
        al = [r["along"] for r in rs if r["along"] is not None]
        s = {"n": len(rs), "size_ok": np.mean([r["est_kind"] == kit for r in rs]),
             "pose_ok": np.mean([r["est_pose"] == pose for r in rs]), "xy_med": np.median([r["err_xy"] for r in rs]),
             "along_mean": np.mean(al) if al else float("nan"), "along_sd": np.std(al) if al else float("nan"),
             "across_med": np.median([r["across"] for r in rs]), "z_mean": np.mean([r["err_z"] for r in rs]),
             "wrong_sizes": sorted({r["est_kind"] for r in rs if r["est_kind"] != kit})}
        summary[f"{kit}/{pose}"] = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in s.items()}
        print(f"{kit:14s} {pose:9s} {s['n']:3d} {s['size_ok']:7.2f} {s['pose_ok']:7.2f} {s['xy_med']:7.3f} {s['along_mean']:10.3f} "
              f"{s['along_sd']:8.3f} {s['across_med']:10.3f} {s['z_mean']:7.3f}  {s['wrong_sizes']}")
    fx = [x["fixture_err_m"] for x in res]
    fy = [abs(x["fixture_yaw_err_deg"]) for x in res]
    missed = defaultdict(int)
    for x in res:
        for k in x["missed"]:
            missed[k] += 1
    print(f"fixture xy err median {np.median(fx)*1000:.1f} mm (max {max(fx)*1000:.1f}); yaw err median {np.median(fy):.2f} deg (max {max(fy):.1f})")
    print("missed true parts:", dict(missed))
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": summary, "results": res}, indent=1, default=float))


if __name__ == "__main__":
    main()
