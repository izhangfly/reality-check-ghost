"""Part material from colour: how often the step-0 label is right, and data to fit a within-scene ranking.

For each task and seed: reset, run the hybrid vision's estimate_scene on the step-0 cameras, match each reported
part to the nearest true part of the same shape (within 6 cm), and record the true material, the predicted
label and the colour features (`material_features` from the detector). Every pack task draws random materials, so
the whole pack is training data. Then report label accuracy, and pairwise ranking accuracy (two same-shape parts of
different materials in one scene: does a rule pick the one the instruction names?).

    python tools/diag_material.py --pack configs/fastener_tasks --tasks all --seeds 0-9 --out $RC_STORE/runs/fastener/material_v1.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))

NORM = {"aluminum": "aluminium", "stainless_steel": "stainless steel", "stainless": "stainless steel"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--tasks", default="bolt_to_tray,bolt_and_nut_to_fixture")
    ap.add_argument("--pack", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from eval_fastener import limit_threads, parse_seeds
    limit_threads()
    from rc.common.types import obs_to_envelope
    from rc.sim.tabletop_env import TabletopCell
    from vlm_local.classical import vision as V  # type: ignore
    tasks = a.tasks.split(",")
    if a.pack:
        from fastener_pack import pack_ids, register_pack
        register_pack(a.pack)
        if a.tasks == "all":
            tasks = ["bolt_to_tray", "bolt_and_nut_to_fixture"] + pack_ids(a.pack)
    cell = TabletopCell()
    rows = []
    for task in tasks:
        for seed in parse_seeds(a.seeds):
            obs = cell.reset(task, seed)
            e = cell.env
            raw = V.estimate_scene(obs_to_envelope(obs, "m", cameras=("wrist", "left", "right"), goal_camera="goal"))
            truth = []
            for n, tp in e._parts.items():
                p, _ = e.part_pose(n)
                if p[2] > -0.1:
                    truth.append((n, tp.part.part_id, tp.part.shape, np.asarray(p, float), NORM.get(e.materials.get(n), e.materials.get(n))))
            used = set()
            for rp in raw.get("parts", []):
                pos = np.asarray(rp["position"], float)
                c = [(float(np.linalg.norm(t[3][:2] - pos[:2])), i) for i, t in enumerate(truth) if t[2] == rp.get("shape") and i not in used]
                if not c or min(c)[0] > 0.06:
                    continue
                d, i = min(c)
                used.add(i)
                n, kit, shape, tpos, mat = truth[i]
                rows.append({"task": task, "seed": seed, "part": n, "kit": kit, "shape": shape, "mat_true": mat,
                             "mat_est": NORM.get(rp.get("material"), rp.get("material")), "views": rp.get("views"),
                             "feats": rp.get("material_features") or {}, "scores": rp.get("material_scores") or {}})
            print(task, seed, len(rows), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))
    acc = Counter()
    conf = defaultdict(Counter)
    for r in rows:
        conf[r["mat_true"]][r["mat_est"]] += 1
        acc[r["mat_true"] == r["mat_est"]] += 1
    print(f"label accuracy {acc[True]}/{sum(acc.values())}")
    for t, c in sorted(conf.items()):
        print(f"  true {t:16s} -> {dict(c)}")


if __name__ == "__main__":
    main()
