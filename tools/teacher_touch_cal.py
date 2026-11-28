"""Calibrate the teacher's size check by touch: pad gap reading while squeezing each kit, per grasp kind.

Runs the sim teacher (camera mode with exact estimates, `noisy:0`, so the centring squeezes run as at judge time)
over tasks that grasp every kit, logs (true kit, grasp kind, gap) at each closed grasp, fits gap = a * width + b
per (shape, kind) and prints the `TOUCH_FIT` table for rc/oracle/fastener_teacher.py, plus the smallest gap
between neighbouring kits' expected readings (what the touch tolerance must stay under).

    python tools/teacher_touch_cal.py --pack configs/fastener_tasks_v3 --seeds 0-3 [--workers 3]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

TASKS = ("bolt_to_tray,bolt_and_nut_to_fixture,cov_bolt_m16_hole,cov_bolt_m24_hole,cov_bolt_m30_hole,cov_bolt_m16_tray,"
         "cov_nut_m24_pocket,cov_nut_m30_pocket,cov_nut_m36_pocket,cov_washer_tray,cov_washer_over_bore_m16,"
         "cov3_nut_m12_tray,cov3_nut_m16_tray,cov3_nut_m20_tray,cov3_washer_m12_tray,cov3_washer_m16_tray,"
         "cov3_washer_m20_tray,cov3_washer_m16_on_bolt,cov2_stand_m30_tray,cov2_stand_m16_tray,cov_bolt_standing_tray")
_CELL = None


def _job(args):
    task, seed, pack = args
    global _CELL
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(k, "1")
    from rc.oracle import fastener_teacher as ft
    from rc.oracle.fastener_noisy import factory
    if _CELL is None:
        from tools.fastener_pack import register_pack
        register_pack(pack)
        from rc.sim.tabletop_env import TabletopCell
        _CELL = TabletopCell(render=False)
    holder = {}
    orig = ft.Teacher.__init__
    og = ft.Teacher.grasped

    def grasped(self, name):        # calibration: holding = both pads touch the part (sim contact), not the reading
        view = getattr(self.r, "view", None)
        if view is not None and hasattr(view, "pad_contacts"):
            return view.pad_contacts(name) == 2
        return og(self, name)
    ft.Teacher.grasped = grasped

    def init(self, *a, **k):
        orig(self, *a, **k)
        holder["t"] = self
    ft.Teacher.__init__ = init
    try:
        r = ft.run_episode(_CELL, task, seed, source=factory(0.0), cfg=ft.TeacherConfig(touch_check=False))
    finally:
        ft.Teacher.__init__ = orig
        ft.Teacher.grasped = og
    t = holder["t"]
    kits = {n: p.kit_id for n, p in t.src.truth.observe(0).parts.items()}
    return [{"task": task, "seed": seed, "kit": kits.get(n, k), "label": k, "kind": kind, "gap": gap}
            for (_s, n, k, kind, gap) in t.touch_log] + [{"ok": r["success"], "task": task, "seed": seed}]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pack", default=str(ROOT / "configs" / "fastener_tasks_v3"))
    ap.add_argument("--tasks", default=TASKS)
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from teacher_fastener import parse_seeds
    from rc.oracle.fastener_state import KIT
    jobs = [(t, s, a.pack) for t in a.tasks.split(",") for s in parse_seeds(a.seeds)]
    rows = []
    with get_context("spawn").Pool(max(1, min(a.workers, 3))) as pool:
        for out in pool.imap_unordered(_job, jobs):
            rows += out
    obs = [r for r in rows if "gap" in r]
    by = defaultdict(list)
    for r in obs:
        k = KIT[r["kit"]]
        kind = (r["kind"] or "shank") if k.shape == "bolt" else ""
        w = k.across_flats * 2 / math.sqrt(3) if kind == "head" else k.width
        by[(k.shape, kind)].append((w, r["gap"], r["kit"]))
    import numpy as np
    fit = {}
    for key, pts in sorted(by.items()):
        w = np.array([p[0] for p in pts])
        g = np.array([p[1] for p in pts])
        if len(set(np.round(w, 4))) >= 2:
            a_, b_ = np.polyfit(w, g, 1)
        else:
            a_, b_ = 1.0, float(np.median(g - w))
        res = g - (a_ * w + b_)
        fit[key] = (round(float(a_), 4), round(float(b_), 5))
        per = defaultdict(list)
        for p in pts:
            per[p[2]].append(p[1])
        print(f"{key}: a={a_:.4f} b={b_ * 1000:.2f} mm  resid max {np.abs(res).max() * 1000:.2f} mm  n={len(pts)}")
        for kid, gs in sorted(per.items()):
            print(f"    {kid:14s} n={len(gs):3d} gap {np.median(gs) * 1000:6.2f} mm  (min {min(gs) * 1000:.2f}, max {max(gs) * 1000:.2f})")
    print("TOUCH_FIT = {" + ", ".join(f"{k!r}: {v!r}" for k, v in fit.items()) + "}")
    print("episodes ok:", sum(r["ok"] for r in rows if "ok" in r), "/", sum(1 for r in rows if "ok" in r))
    if a.out:
        Path(a.out).write_text(json.dumps({"fit": {f"{k[0]}/{k[1]}": v for k, v in fit.items()}, "rows": obs}, indent=1))


if __name__ == "__main__":
    main()
