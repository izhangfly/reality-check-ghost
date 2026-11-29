"""Job plans for the release-precision A/B (`modal_eval_packed.py --plan`). Eval tooling, not for a PR.

    python tools/rel_plan.py --out plan.json --seed0 7300000 --n 8 [--arms "base=;rel=release_gentle=true"]

Sets (ps_mix pack tasks: gen_standins forms p1_* / p2_*, coverage cov*): bore (bolt in a bore), over (washer over a
bore), onbolt (washer on a standing bolt; Alex's #169 lane, measured only as a regression guard), pocket (nut in a
pocket), tray (stand-in tray tasks), plus the public b&n and tray built-ins. Profile 3 public : 1 wide (eval-like).
With --arms every (task, seed, profile) is emitted once per arm with the same seed: paired, one container.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "configs" / "sweep" / "ps_mix"

SETS = {
    "bore": ("_bore_bolt_", "cov_bolt_m16_hole", "cov_bolt_m24_hole", "cov_bolt_m30_hole"),
    "over": ("_over_washer_", "cov_washer_over_bore"),
    "onbolt": ("_onbolt_washer_", "cov_washer_on_bolt", "cov3_washer_m16_on_bolt"),
    "pocket": ("_hex_nut_", "cov_nut_m24_pocket", "cov_nut_m30_pocket", "cov_nut_m36_pocket"),
    "tray": ("_tray_",),
}


def tasks_of(sets: list[str]) -> list[str]:
    ids = sorted(json.loads(p.read_text())["task_id"] for p in PACK.glob("*.json"))
    out = []
    for t in ids:
        for s in sets:
            if any((k in t) if k.startswith("_") else t.startswith(k) for k in SETS[s]):
                out.append(t)
                break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed0", type=int, default=7_300_000)
    ap.add_argument("--n", type=int, default=8, help="episodes per task (3:1 public:wide)")
    ap.add_argument("--sets", default="bore,over,onbolt,pocket,tray")
    ap.add_argument("--n-bn", type=int, default=32)
    ap.add_argument("--n-tray", type=int, default=16)
    ap.add_argument("--tray-n", type=int, default=4, help="episodes per stand-in tray task")
    ap.add_argument("--arms", default="", help='"name=cfg;name=cfg" (cfg as --cfg k=v,k=v); empty = one unlabelled arm')
    a = ap.parse_args()
    rng = random.Random(a.seed0)
    arms = [(x.partition("=")[0], x.partition("=")[2]) for x in a.arms.split(";") if x.strip()] or [("cam", "")]
    jobs, seed = [], a.seed0
    for t in tasks_of(a.sets.split(",")):
        n = a.tray_n if "_tray_" in t or t.endswith("_tray") or "tray" in t else a.n
        for i in range(n):
            seed += 1
            prof = "wide" if i % 4 == 3 else "public"
            for name, cfg in arms:
                jobs.append([t, seed, False, cfg, prof, name])
    for task, n in (("bolt_and_nut_to_fixture", a.n_bn), ("bolt_to_tray", a.n_tray)):
        for _ in range(n):
            seed += 1
            for name, cfg in arms:
                jobs.append([task, seed, False, cfg, "public", name])
    # keep the arms of one (task, seed) adjacent so they run in one chunk / container; shuffle the groups
    groups = [jobs[i:i + len(arms)] for i in range(0, len(jobs), len(arms))]
    rng.shuffle(groups)
    jobs = [j for g in groups for j in g]
    Path(a.out).write_text(json.dumps(jobs))
    from collections import Counter
    print(len(jobs), "jobs,", len(groups), "pairs/groups;", Counter(j[0].split("_")[0] if j[0][0] == "p" else j[0] for j in jobs).most_common(12))


if __name__ == "__main__":
    main()
