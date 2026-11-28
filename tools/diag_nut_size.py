"""Can the wrist camera measure a flat nut's size? Hover over every flat goal nut (and nut clutter near it), grab the
wrist image and camera, and compare outline estimators of the across-flats (AF) against the kit's true AF.

Estimators, all on the nut's top plane around a centre (truth or perceived):
  drop      strongest bright-to-dark step going outward (the shipped `_nut_af`)
  absmax    strongest |step| in either direction
  outer     outermost |step| above a threshold (the silhouette against the table)
Each gives a median edge radius over 72 rays; AF = radius / 0.5245 (a hexagon's mean edge radius).

    python tools/diag_nut_size.py --pack configs/fastener_tasks --tasks cov_nut_m24_pocket,cov_three_nuts --seeds 0-3
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))


def profiles(img, cam, centre, z_top, rmax=0.040):
    import cv2
    g = cv2.GaussianBlur(cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY).astype(np.float32), (3, 3), 0)
    h, w = g.shape
    rs = np.arange(0.008, rmax, 0.0005)
    phis = np.linspace(0, 2 * math.pi, 72, endpoint=False)
    pts = np.stack([np.stack([centre[0] + rs * math.cos(p), centre[1] + rs * math.sin(p), np.full_like(rs, z_top)], 1)
                    for p in phis])
    u, v, depth = cam.project(pts.reshape(-1, 3))
    ok = (depth > 0) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
    if ok.mean() < 0.8:
        return None, rs
    vals = cv2.remap(g, u.astype(np.float32).reshape(1, -1), v.astype(np.float32).reshape(1, -1),
                     cv2.INTER_LINEAR).reshape(len(phis), len(rs))
    return vals, rs


def estimators(vals, rs, thr=8.0):
    d = np.diff(vals, axis=1)
    mid = 0.5 * (rs[:-1] + rs[1:])
    out = {}
    e = [mid[int(np.argmin(r))] for r in d if r.min() < -thr]
    out["drop"] = float(np.median(e)) / 0.5245 if len(e) >= 36 else None
    e = [mid[int(np.argmax(np.abs(r)))] for r in d if np.abs(r).max() > thr]
    out["absmax"] = float(np.median(e)) / 0.5245 if len(e) >= 36 else None
    e = []
    for r in d:
        idx = np.nonzero(np.abs(r) > thr)[0]
        if len(idx):
            e.append(mid[idx[-1]])
    out["outer"] = float(np.median(e)) / 0.5245 if len(e) >= 36 else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--tasks", default="bolt_and_nut_to_fixture")
    ap.add_argument("--pack", default="")
    ap.add_argument("--hovers", default="0.22,0.14")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from eval_fastener import limit_threads, parse_seeds
    limit_threads()
    import mujoco
    from rc.common.types import obs_to_envelope
    from rc.perception.fastener_source import Estimator, _decode
    from rc.sim.tabletop_env import TabletopCell
    from vlm_local.classical import detector as D  # type: ignore
    from vlm_local.classical.kinematics import HOME_Q, BoundedDampedIK, down_mat  # type: ignore
    tasks = a.tasks.split(",")
    if a.pack:
        from fastener_pack import pack_ids, register_pack
        register_pack(a.pack)
        if a.tasks == "all":
            tasks = pack_ids(a.pack)
    cell, ik = TabletopCell(), BoundedDampedIK()
    rows = []
    for task in tasks:
        for seed in parse_seeds(a.seeds):
            obs = cell.reset(task, seed)
            e = cell.env
            est = Estimator()
            req = obs_to_envelope(obs, "d", cameras=("wrist", "left", "right"), goal_camera="goal")
            req["step"] = 0
            st = est.update(req, 0)
            FS = est.FS
            k = 0
            for n, tp in e._parts.items():
                if tp.part.shape != "nut":
                    continue
                p, R = e.part_pose(n)
                R = np.asarray(R, float).reshape(3, 3)
                if p[2] < -0.05 or abs(R[2, 2]) < 0.9:            # flat nuts only
                    continue
                kit = FS.KIT[tp.part.part_id]
                # nearest perceived nut (any size)
                cands = [(float(np.linalg.norm(ps.pos[:2] - np.asarray(p[:2]))), pn) for pn, ps in st.parts.items() if ps.shape == "nut"]
                pn = min(cands)[1] if cands and min(cands)[0] < 0.06 else None
                for hz in [float(x) for x in a.hovers.split(",")]:
                    aim = st.parts[pn].pos if pn else np.asarray(p, float)
                    q = ik.solve(np.array([aim[0], aim[1], aim[2] + hz]), down_mat(0.0), np.asarray(HOME_Q, float)).q
                    e.data.qpos[:6] = q
                    mujoco.mj_forward(e.model, e.data)
                    k += 1
                    o = cell._to_obs(e._obs(), k)
                    r2 = obs_to_envelope(o, "d", cameras=("wrist",), goal_camera="goal")
                    img = _decode(r2["images"]["wrist"])
                    cam = D.make_wrist_camera(proprio=r2.get("proprio") or {}, width=img.shape[1], height=img.shape[0])
                    z_top = float(p[2]) + 0.5 * kit.thickness
                    vals, rs = profiles(img, cam, np.asarray(p, float), z_top)
                    if vals is None:
                        continue
                    ests = estimators(vals, rs)
                    row = {"task": task, "seed": seed, "part": n, "kit": tp.part.part_id, "material": getattr(tp, "material", None) or "",
                           "hover": hz, "af_true_mm": round(kit.across_flats * 1000, 1), "perceived": st.parts[pn].kit_id if pn else None}
                    for kk, vv in ests.items():
                        row[kk] = None if vv is None else round(vv * 1000, 1)
                    rows.append(row)
                    print(json.dumps(row), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))
    # summary: ratio est/true per estimator and kit
    from collections import defaultdict
    for key in ("drop", "absmax", "outer"):
        by = defaultdict(list)
        for r in rows:
            if r[key] is not None:
                by[r["kit"]].append(r[key] / r["af_true_mm"])
        print(key, {kk: (len(v), round(float(np.median(v)), 3), round(float(np.std(v)), 3)) for kk, v in sorted(by.items())})


if __name__ == "__main__":
    main()
