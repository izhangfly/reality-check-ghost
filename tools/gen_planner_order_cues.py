"""Held-out cases for order cues the planner may miss ('afterward', 'subsequently', 'begin with/by', 'start by/with'),
plus unordered controls that must NOT read as ordered ('in order to', 'the second bolt'). Written before changing
the planner (Tejas's audit #8).

    python tools/gen_planner_order_cues.py --out configs/planner_stress/order_cues_v1.jsonl

Ordered cases name a tray goal first and a hole/pocket goal second with no other order word, so a missed cue lets
the teacher's unordered sort (holes, pockets, then tray) reverse them: the harness scores that as 'order'. Same case
format as stress_v1 (half 'order'). Pure Python.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_planner_stress import factors, jitter_seats, part_dict  # noqa: E402

SCENE = [("bolt_m24x70", "lying"), ("nut_m30", "lying"), ("bolt_m16x50", "lying"), ("washer_m12", "lying")]
XY = [(0.64, -0.29), (0.80, -0.21), (0.64, -0.46), (0.92, -0.38)]
# (first clause, its gerund form, goal), (second clause, goal): the first is always a tray goal
FIRST = [("put the M24 bolt in the tray", "putting the M24 bolt in the tray", (0, "tray", -1, "")),
         ("place the nut in the tray", "placing the nut in the tray", (1, "tray", -1, "")),
         ("move the M16 bolt to the tray", "moving the M16 bolt to the tray", (2, "tray", -1, ""))]
SECOND = [("seat the nut in its hex pocket", (1, "hex_m30", -1, "")),
          ("insert the M16 bolt into its hole", (2, "bore_m16", -1, "")),
          ("insert the M24 bolt into its hole", (0, "bore_m24", -1, ""))]
ORDERED = [
    "{A}. Afterward, {b}.", "{A}; afterward, {b}.", "{A}, and afterward {b}.",
    "{A}. Subsequently, {b}.", "{A}, and subsequently {b}.", "{A}; subsequently {b}.",
    "Begin by {a_ing}; {b}.", "Begin by {a_ing}. {B}.", "Begin with {a_ing}, and {b}.",
    "Start by {a_ing}; {b}.", "Start by {a_ing}. {B}.", "Start with {a_ing}, and {b}.",
]
UNORDERED = [   # no order constraint: any order passes; also the unit test checks plan.ordered stays False
    "{A} in order to clear the table, and {b}.", "{B}, and {a} in order to free the fixture.",
]


def cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="configs/planner_stress/order_cues_v1.jsonl")
    ap.add_argument("--seed", type=int, default=8)
    ap.add_argument("--reps", type=int, default=2)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    cases = []
    for fi, (fa, fa_ing, ga) in enumerate(FIRST):
        for si, (sb, gb) in enumerate(SECOND):
            if ga[0] == gb[0]:
                continue                                         # one part, two goals: not a valid task
            for ti, tpl in enumerate(ORDERED + UNORDERED):
                ordered = ti < len(ORDERED)
                text = cap(tpl.format(A=cap(fa), a=fa, a_ing=fa_ing, B=cap(sb), b=sb))
                for r in range(a.reps):
                    seats = jitter_seats(rng)
                    parts = [part_dict(k, (x + rng.uniform(-0.02, 0.02), y + rng.uniform(-0.02, 0.02)), p)
                             for (k, p), (x, y) in zip(SCENE, XY)]
                    c = {"id": f"order/f{fi}/s{si}/t{ti}/r{r}", "source": "order_cues", "half": "order",
                         "tier": "paraphrase", "instruction": text, "parts": parts, "seats": seats,
                         "want": [list(ga), list(gb)], "ordered": ordered}
                    c["factors"] = {**factors(c), "cue_template": f"t{ti}", "cue_ordered": ordered}
                    cases.append(c)
    Path(a.out).write_text("".join(json.dumps(c) + "\n" for c in cases))
    print(f"{len(cases)} cases -> {a.out}")


if __name__ == "__main__":
    main()
