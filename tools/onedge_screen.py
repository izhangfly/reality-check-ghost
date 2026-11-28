"""Screen (task, seed) scenes for an ON-EDGE goal nut at reset (truth, no render, no policy): a cheap way to build a
fresh on-edge repro set for the packed A/B (tools/sweep_packed.py --jobs-file).

    python tools/onedge_screen.py --packs configs/sweep/b2_standins,configs/sweep/b2_evalprof --profile wide \
        --seeds 50000-50007 --out configs/sweep/onedge_fresh_jobs.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools", ROOT / "submission" / "teacher"):
    sys.path.insert(0, str(p))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packs", required=True)
    ap.add_argument("--profile", default="wide")
    ap.add_argument("--seeds", default="50000-50003")
    ap.add_argument("--out", required=True)
    ap.add_argument("--flat-out", default="", help="also write the nut-goal scenes with NO on-edge goal nut (guard set)")
    a = ap.parse_args()
    import numpy as np
    import os
    import eval_fast as ef
    ef._paths()
    eng = os.environ.get("RC_ENGINE")
    if eng and eng not in sys.path:
        sys.path.insert(0, eng)
    from eval_fastener import parse_seeds
    from rc.sim.tabletop_env import TabletopCell
    from rc_engine.tasks import variation
    from tools.fastener_pack import pack_ids, register_pack
    from ghost.fastener_state import PartState
    cell = TabletopCell(render=False)
    jobs, flat, n = [], [], 0
    for pack in a.packs.split(","):
        register_pack(pack)
        prof = variation.load_eval_profile(pack) if a.profile == "wide" else None
        for task in pack_ids(pack):
            doc = json.loads((ROOT / pack / f"{task}.json").read_text()) if (ROOT / pack / f"{task}.json").is_file() else {}
            if doc and not any("nut" in json.dumps(g) for g in doc.get("goals", [])):
                continue
            for seed in parse_seeds(a.seeds):
                variation._EVAL = prof
                cell._get(task).profile = "eval" if prof is not None else "public"
                cell.reset(task, seed, nudge=False)
                env = cell.env
                n += 1
                hit = []
                for g in env.task.goals:
                    part = env._parts[g.part].part.part_id
                    if not part.startswith("nut"):
                        continue
                    tp, tR = env.part_pose(g.part)
                    if PartState(g.part, part, np.asarray(tp, float), np.asarray(tR, float)).cls() == "on_edge":
                        hit.append(part)
                if hit:
                    jobs.append([pack, a.profile, task, seed])
                    print(f"{pack} {task} s{seed}: on edge {hit}", flush=True)
                else:
                    flat.append([pack, a.profile, task, seed])
    Path(a.out).write_text(json.dumps(jobs))
    if a.flat_out:
        Path(a.flat_out).write_text(json.dumps(flat))
    print(f"{len(jobs)} on-edge-goal-nut scenes of {n} nut-goal scenes -> {a.out}")


if __name__ == "__main__":
    main()
