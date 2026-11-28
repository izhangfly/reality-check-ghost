"""Held-out cases for the scope of decoy / avoid wording: a tail must cover only the part it names, never the task
around it. Written before running any planner on them (PR #93 follow-up).

    python tools/gen_planner_avoid_scope.py --out configs/planner_stress/avoid_scope_v1.jsonl

Each frame wraps a task clause Y with a non-goal mention X ("Ignore the clutter and Y", "Avoid knocking the nut over
while you Y", "Y, while avoiding the M24 bolt", ...). Truth = Y's goals only (X never gets a goal; X is a part only
when it is not Y's part). Frames where X and Y name the same part ("Avoid dropping the bolt and put it in its hole")
keep Y's goal. Same case format as stress_v1 (half 'avoid'; tier 'pack' for organiser-register frames,
'paraphrase' otherwise). Pure Python.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_planner_stress import factors, jitter_seats, part_dict  # noqa: E402

# scene 1: the public bolt_and_nut layout + washer clutter; scene 2: one bolt + nut clutter (bolt_to_tray-like);
# scene 3: washer + M30 bolt (through-washer) + an M24 decoy bolt
SCENES = {
    "bn": [("bolt_m16x50", "lying"), ("bolt_m24x70", "lying"), ("nut_m30", "lying"), ("washer_m12", "lying"),
           ("washer_m16", "lying")],
    "tray": [("bolt_m30x100", "lying"), ("nut_m16", "lying"), ("nut_m20", "lying")],
    "thru": [("washer_m33", "lying"), ("bolt_m30x100", "lying"), ("bolt_m24x70", "lying"), ("nut_m12", "lying")],
}
# task clauses: (scene, text, goals[(part index, seat, on, pose)])
TASKS = [
    ("bn", "put the M16 bolt into its hole", [(0, "bore_m16", -1, "")]),
    ("bn", "insert the smaller bolt into the hole that matches its size", [(0, "bore_m16", -1, "")]),
    ("bn", "seat the nut in its hex pocket", [(2, "hex_m30", -1, "")]),
    ("bn", "put the smaller bolt in its hole and the nut in its hex pocket", [(0, "bore_m16", -1, ""), (2, "hex_m30", -1, "")]),
    ("bn", "insert the smaller bolt into its hole, then seat the nut in its hex pocket",
     [(0, "bore_m16", -1, ""), (2, "hex_m30", -1, "")]),
    ("tray", "put the bolt in the tray", [(0, "tray", -1, "")]),
    ("tray", "pick up the bolt and place it in the tray", [(0, "tray", -1, "")]),
    ("thru", "lay the washer over the largest hole, then push the M30 bolt through it",
     [(0, "bore_m30", -1, ""), (1, "bore_m30", 0, "")]),
]
# X references by scene: things that are NOT the task's parts. kind "none" = no part noun at all.
X_BY_SCENE = {
    "bn": ["the clutter", "the small parts", "the washers", "the larger bolt", "the M24 bolt", "the small washers"],
    "tray": ["the clutter", "the nuts", "the small nuts", "the other parts"],
    "thru": ["the clutter", "the M24 bolt", "the smaller bolt", "the small nut"],
}
FRAMES = [   # {X}, {Y}; "lead" frames put the tail first (the #93 regression), "trail" frames after
    ("lead", "Ignore {X} and {Y}."),
    ("lead", "Ignore {X}; {Y}."),
    ("lead", "Ignoring {X}, {Y}."),
    ("lead", "Avoid {X} and {Y}."),
    ("lead", "Avoid touching {X} while you {Y}."),
    ("lead", "Avoid knocking {X} over while you {Y}."),
    ("lead", "Do not touch {X}, just {Y}."),
    ("lead", "Don't move {X}; {Y}."),
    ("lead", "Leave {X} alone and {Y}."),
    ("lead", "Keep {X} where it is and {Y}."),
    ("lead", "Except for {X}, which stays put, {Y}."),
    ("lead", "Apart from {X}, nothing needs moving: {Y}."),
    ("lead", "Without disturbing {X}, {Y}."),
    ("lead", "Take care not to knock {X} while you {Y}."),
    ("trail", "{Y}, ignoring {X}."),
    ("trail", "{Y} while avoiding {X}."),
    ("trail", "{Y}, but avoid {X}."),
    ("trail", "{Y}; do not touch {X}."),
    ("trail", "{Y} and leave {X} where it is."),
    ("trail", "{Y}. Ignore {X}."),
]
# the avoided thing is the task part itself: the goal must stay (an empty plan is a certain 0)
SAME_PART = [
    ("bn", "Avoid dropping the M16 bolt and put it into its hole.", [(0, "bore_m16", -1, "")]),
    ("bn", "Avoid knocking the nut over and seat it in its hex pocket.", [(2, "hex_m30", -1, "")]),
    ("tray", "Avoid dropping the bolt while you carry it over to the tray.", [(0, "tray", -1, "")]),
    ("tray", "Don't drop the bolt; put it in the tray.", [(0, "tray", -1, "")]),
    ("bn", "Do not let the M16 bolt fall over: stand it head up in its hole.", [(0, "bore_m16", -1, "")]),
]


def scene(rng: random.Random, name: str) -> tuple[list[dict], dict]:
    seats = jitter_seats(rng)
    xs = [(0.64, -0.29), (0.64, -0.48), (0.80, -0.21), (0.92, -0.40), (0.50, -0.42)]
    parts = [part_dict(kit, (x + rng.uniform(-0.02, 0.02), y + rng.uniform(-0.02, 0.02)), pose)
             for (kit, pose), (x, y) in zip(SCENES[name], xs)]
    return parts, seats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="configs/planner_stress/avoid_scope_v1.jsonl")
    ap.add_argument("--seed", type=int, default=93)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    cases = []
    for si, (sc, ytext, goals) in enumerate(TASKS):
        for fi, (where, frame) in enumerate(FRAMES):
            for xi, x in enumerate(X_BY_SCENE[sc]):
                text = frame.format(X=x, Y=ytext)
                text = text[0].upper() + text[1:]
                parts, seats = scene(rng, sc)
                cases.append({"id": f"avoid/{sc}/t{si}/f{fi}/x{xi}", "source": "avoid_scope", "half": "avoid",
                              "tier": "paraphrase", "instruction": text, "parts": parts, "seats": seats,
                              "want": [list(g) for g in goals], "ordered": False,
                              "gen": {"frame": where, "frame_id": f"f{fi}", "x_ref": x}})
    for k, (sc, text, goals) in enumerate(SAME_PART):
        parts, seats = scene(rng, sc)
        cases.append({"id": f"avoid/same/{k}", "source": "avoid_scope", "half": "avoid", "tier": "paraphrase",
                      "instruction": text, "parts": parts, "seats": seats, "want": [list(g) for g in goals],
                      "ordered": False, "gen": {"frame": "same_part", "frame_id": f"s{k}", "x_ref": "task part"}})
    for c in cases:
        c["factors"] = {**factors(c), **c.pop("gen")}
    out = Path(a.out)
    out.write_text("".join(json.dumps(c) + "\n" for c in cases))
    print(f"{len(cases)} cases -> {out}")


if __name__ == "__main__":
    main()
