"""Size by touch, engine sweep: run the sim teacher over packs x seeds x source modes and log every touch decision with
the TRUE kit between the pads, grasp kind, soft target, pad-axis angle/tilt in the part frame and the decision
(the reading -> size table and the false reject / false accept counts in docs/TOUCH_SIZE.md).

    python tools/teacher_touch_sweep.py --packs configs/fastener_tasks_v3,configs/fastener_tasks_v4 \
        --seeds 0 --modes truth,swap,flat --cfg '{"touch_v2": true}' --workers 2 --out touch.jsonl

modes: truth (noisy scale 0), noisy (scale 1), swap (goal part's label swapped with the nearest-size same-shape
other part: a decoy-adjacent size misread), flat (nuts reported flat even when on edge: camera pose misread),
noisy2 (scale 2), mislabel (goal part labelled as the neighbouring size)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
_CELL = {}


def _neighbour(parts, goal_name):
    from rc.oracle.fastener_state import KIT
    g = parts[goal_name]
    best = None
    for n, p in parts.items():
        if n == goal_name or p.shape != g.shape or p.kit_id == g.kit_id:
            continue
        d = abs(KIT[p.kit_id].width - KIT[g.kit_id].width)
        if best is None or d < best[0]:
            best = (d, n)
    return best[1] if best else None


def _job(args):
    task, seed, pack, mode, cfgover = args
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(k, "1")
    import numpy as np
    from rc.oracle import fastener_teacher as ft
    from rc.oracle.fastener_noisy import NoisyTruthSource, NoiseSpec
    from rc.oracle.fastener_state import KIT, TruthSource
    from rc.oracle.fastener_sim import run_episode
    if pack not in _CELL:
        from tools.fastener_pack import register_pack
        register_pack(pack)
        from rc.sim.tabletop_env import TabletopCell
        _CELL[pack] = TabletopCell(render=False)
    cell = _CELL[pack]
    info = {"swap": None}

    class Src(NoisyTruthSource):
        def observe(self, step):
            s = super().observe(step)
            if mode == "flat":
                for n, p in list(s.parts.items()):
                    if p.shape == "nut" and p.cls() == "on_edge":
                        s.parts[n] = replace(p, pose_class="flat")
            if mode == "mislabel" and info.get("mis"):
                n, k = info["mis"]
                if n in s.parts:
                    s.parts[n] = replace(s.parts[n], kit_id=k)
            return s

    def make(c):
        spec = NoiseSpec().scaled({"noisy": 1.0, "noisy2": 2.0}.get(mode, 0.0))
        s0 = TruthSource(c).observe(0)
        gparts = [g.part for g in s0.goals]
        if mode == "swap":
            for gp in gparts:
                nb = _neighbour(s0.parts, gp)
                if nb and nb not in gparts:
                    spec = replace(spec, swap=f"{gp}/{nb}")
                    info["swap"] = (gp, nb, s0.parts[gp].kit_id, s0.parts[nb].kit_id)
                    break
        if mode == "mislabel":
            for gp in gparts:
                k = s0.parts[gp].kit_id
                same = sorted((kid for kid, kk in KIT.items() if kk.shape == KIT[k].shape and kid != k),
                              key=lambda kid: abs(KIT[kid].width - KIT[k].width))
                if same:
                    info["mis"] = (gp, same[0])
                    break
        return Src(c, spec)

    rows = []
    holder = {}
    orig_init = ft.Teacher.__init__
    orig_tm = ft.Teacher.touch_mismatch

    def init(self, *a, **k):
        orig_init(self, *a, **k)
        holder["t"] = self

    def tm(self, name, want):
        out = orig_tm(self, name, want)
        try:
            truth = self.src.truth
            view = self.r.view
            d = view.env.data
            pa, pb = d.geom_xpos[view.pads[0]], d.geom_xpos[view.pads[1]]
            ax = (pb - pa) / (np.linalg.norm(pb - pa) + 1e-9)
            p, R = view.pose(name)
            al = R.T @ ax              # pad closing axis in the part frame
            ts = truth.observe(self.step)
            mid = 0.5 * (pa + pb) - view.base
            held = max(ts.parts, key=lambda n: (view.pad_contacts(n), -float(np.linalg.norm(view.pose(n)[0] - mid))))
            p, R = view.pose(held)
            al = R.T @ ax
            tp = ts.parts.get(held)
            k = KIT[tp.kit_id] if tp else None
            # nut/washer: body z is the hole axis; angle of the pad axis around it, mod 60; tilt = |al.z|
            ang = math.degrees(math.atan2(al[1], al[0])) % 60.0
            rows.append({"task": task, "seed": seed, "mode": mode, "step": self.step, "part": name, "held": held,
                         "true_pose": tp.cls() if tp else None,
                         "true": tp.kit_id if tp else None, "label": self.s.parts[name].kit_id, "want": want,
                         "shape": k.shape if k else None, "kind": getattr(self, "grasp_kind", ""),
                         "picked": getattr(self, "_picked_state", ""), "forced_flat": name in self.force_flat,
                         "gap": float(self.r.gap()), "reading": float(self.r.gripper_obs()),
                         "soft": getattr(self, "_soft_gap", None) if getattr(self, "_soft_close", None) is not None else None,
                         "pads": int(view.pad_contacts(held)), "ang60": ang, "axz": float(abs(al[2])),
                         "decision": out, "keep_only_sub": None})
        except Exception as e:  # noqa: BLE001
            rows.append({"err": repr(e)})
        return out

    ft.Teacher.__init__ = init
    ft.Teacher.touch_mismatch = tm
    try:
        cfg = ft.TeacherConfig(**cfgover)
        r = run_episode(cell, task, seed, source=make, cfg=cfg)
    finally:
        ft.Teacher.__init__ = orig_init
        ft.Teacher.touch_mismatch = orig_tm
    t = holder.get("t")
    ev = list(t.trace.events) if t else []
    skipped = [e for e in ev if "goal skipped" in e or "put back" in e or "keeping it" in e] if not os.environ.get("ALLEV") else ev
    # decoy in a seat: any non-goal part that ends in a seat region -> engine evaluate violations
    ep = {"task": task, "seed": seed, "mode": mode, "cfg": cfgover, "success": r["success"], "score": r["score"],
          "goals_met": r["goals_met"], "violations": r["violations"], "error": r["error"], "swap": info["swap"],
          "mis": info.get("mis"), "touch_events": skipped, "steps": r["steps"]}
    return {"ep": ep, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packs", required=True)          # comma list of pack dirs
    ap.add_argument("--tasks", default="all")          # regex filter on task id
    ap.add_argument("--seeds", default="0-1")
    ap.add_argument("--modes", default="truth")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import re
    from tools.fastener_pack import pack_ids
    lo, hi = (a.seeds.split("-") + [None])[:2]
    seeds = list(range(int(lo), int(hi or lo) + 1))
    jobs = []
    for pack in a.packs.split(","):
        for t in pack_ids(pack):
            if a.tasks != "all" and not re.search(a.tasks, t):
                continue
            for s in seeds:
                for m in a.modes.split(","):
                    jobs.append((t, s, pack, m, json.loads(a.cfg)))
    print(f"{len(jobs)} jobs", flush=True)
    out = open(a.out, "w")
    n = 0
    with get_context("spawn").Pool(a.workers, maxtasksperchild=40) as pool:
        for res in pool.imap_unordered(_job, jobs):
            out.write(json.dumps(res) + "\n")
            out.flush()
            n += 1
            if n % 25 == 0:
                print(n, flush=True)
    out.close()


if __name__ == "__main__":
    main()
