"""On-edge nuts: how well step-0 perception reads them (pose class, position, axis yaw), against simulator truth.

The teacher tips an on-edge nut flat by pushing its top edge along the nut's axis, so a wrong axis yaw sends the
push the wrong way (Tejas's coverage cells c_tray_oe_* 0/9 on camera, 7-8/8 on truth; one nut ended 1.19 m away).

    python tools/diag_onedge_nuts.py --pack configs/fastener_coverage_v1 --seeds 0-7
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
    ap.add_argument("--pack", default="configs/fastener_coverage_v1")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--seeds", default="0-7")
    a = ap.parse_args()
    from eval_fastener import limit_threads, parse_seeds
    limit_threads()
    from fastener_pack import pack_ids, register_pack
    from rc.common.types import obs_to_envelope
    from rc.perception.fastener_source import Estimator
    from rc.sim.tabletop_env import TabletopCell
    register_pack(a.pack)
    tasks = a.tasks.split(",") if a.tasks else [t for t in pack_ids(a.pack) if "_oe_" in t]
    cell = TabletopCell()
    rows = []
    for task in tasks:
        for seed in parse_seeds(a.seeds):
            obs = cell.reset(task, seed)
            e = cell.env
            req = obs_to_envelope(obs, "e", cameras=("wrist", "left", "right"), goal_camera="goal")
            req["step"] = 0
            est = Estimator()
            st = est.update(req, 0)
            base = est._base_world()
            goal_parts = {g.part for g in e.task.goals}
            for n, tp in e._parts.items():
                p, R = e.part_pose(n)
                R = np.asarray(R, float).reshape(3, 3)
                if p[2] < -0.1 or tp.part.shape != "nut" or n not in goal_parts:
                    continue
                true_edge = abs(R[2, 2]) < 0.3
                if not true_edge:
                    continue
                c = [(float(np.linalg.norm(ps.pos[:2] + base[:2] - np.asarray(p[:2]))), k) for k, ps in st.parts.items()
                     if ps.shape == "nut"]
                if not c:
                    rows.append((task, seed, None))
                    print(task, seed, "nut not found", flush=True)
                    continue
                d, k = min(c)
                ps = st.parts[k]
                ax_t = math.atan2(R[1, 2], R[0, 2])
                ax_e = math.atan2(ps.R[1, 2], ps.R[0, 2])
                dyaw = abs(math.degrees((ax_e - ax_t + math.pi / 2) % math.pi - math.pi / 2))   # mod 180
                rows.append((task, seed, (ps.cls(), ps.kit_id, tp.part.part_id, 1000 * d, dyaw)))
                print(f"{task} s{seed}: est {ps.cls():8s} {ps.kit_id:8s} (true {tp.part.part_id}) xy {1000 * d:5.1f} mm  "
                      f"axis yaw err {dyaw:5.1f} deg", flush=True)
    ok = [r[2] for r in rows if r[2] is not None]
    if ok:
        print(f"\non-edge goal nuts: {len(rows)}, found {len(ok)}; pose on_edge {sum(r[0] == 'on_edge' for r in ok)}/{len(ok)}; "
              f"size right {sum(r[1] == r[2] for r in ok)}/{len(ok)}; xy median {np.median([r[3] for r in ok]):.1f} mm; "
              f"axis yaw err median {np.median([r[4] for r in ok]):.1f} deg, >20 deg: {sum(r[4] > 20 for r in ok)}")


if __name__ == "__main__":
    main()
