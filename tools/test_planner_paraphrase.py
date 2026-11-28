"""Planner robustness to wording it has never seen: paraphrases written independently of the stand-in pack.

Each case is (instruction, parts, expected goals). Parts are kit ids with positions; expected goals are
(part index, dest) with dest a seat id, "on:<index>" or "over:<seat>"/"through:<seat>:<index>" collapsed to the seat.
Pure Python (no engine): `python tools/test_planner_paraphrase.py`.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from rc.planner.fastener_planner import plan  # noqa: E402

SEATS = {"tray": (0.59, 0.15, 0.022), "bore_m16": (0.667, 0.154, 0.115), "bore_m24": (0.667, 0.236, 0.115),
         "bore_m30": (0.667, 0.068, 0.115), "hex_m24": (0.737, 0.068, 0.115), "hex_m30": (0.737, 0.228, 0.115),
         "hex_m36": (0.737, 0.145, 0.115)}


def P(kit, x, y, material=None, pose="", z=0.01):
    return {"kit": kit, "shape": kit.split("_")[0], "pos": (x, y, z), "material": material, "confidence": 0.9, "pose": pose}


# scenes
TWO_BOLTS_NUT = [P("bolt_m16x50", 0.70, -0.10, "brass"), P("bolt_m24x70", 0.66, -0.30, "nylon"), P("nut_m30", 0.92, -0.20, "aluminium")]
NUTS3 = [P("nut_m24", 0.70, -0.10), P("nut_m30", 0.80, -0.20), P("nut_m36", 0.90, -0.30)]
WASHER_BOLT = [P("washer_m33", 0.70, -0.15), P("bolt_m30x100", 0.85, -0.25)]
BOLT_TRAY = [P("bolt_m30x100", 0.70, -0.20, "stainless_steel"), P("nut_m16", 0.60, -0.30)]
TWO_NUTS_MAT = [P("nut_m30", 0.70, -0.10, "brass"), P("nut_m30", 0.85, -0.25, "nylon")]
STAND = [P("bolt_m24x70", 0.62, -0.15, pose="lying"), P("nut_m12", 0.8, -0.3), P("nut_m16", 0.7, -0.35)]
LYING_STANDING = [P("bolt_m24x70", 0.62, -0.15, pose="lying"), P("bolt_m24x70", 0.80, -0.25, pose="standing")]
WASHER_2BOLTS = [P("washer_m33", 0.70, -0.15), P("bolt_m30x100", 0.85, -0.25, pose="lying"),
                 P("bolt_m24x70", 0.62, -0.30, pose="standing")]
WASHER_SEATED = [P("washer_m33", 0.668, 0.069, z=0.1175), P("bolt_m30x100", 0.85, -0.25, pose="lying")]
TWO_BOLTS_POS = [P("bolt_m16x50", 0.70, 0.30), P("bolt_m16x50", 0.90, -0.30)]   # first nearer the tray (0.59, 0.15)

CASES = [
    # public-task paraphrases
    ("Place the bolt in the tray.", BOLT_TRAY, [(0, "tray")]),
    ("Drop the big bolt into the bin.", BOLT_TRAY, [(0, "tray")]),
    ("Put the steel bolt inside the tray.", BOLT_TRAY, [(0, "tray")]),
    ("Pick up the M30 bolt and set it down in the tray.", BOLT_TRAY, [(0, "tray")]),
    ("Insert the small bolt into its matching hole and then put the nut into the hex socket that fits it.", TWO_BOLTS_NUT, [(0, "bore_m16"), (2, "hex_m30")]),
    ("Put the shorter bolt in the right-sized hole, then seat the nut in its hexagonal pocket.", TWO_BOLTS_NUT, [(0, "bore_m16"), (2, "hex_m30")]),
    ("First seat the nut in the hex recess of its size, then insert the smaller bolt in the hole that fits it.", TWO_BOLTS_NUT, [(2, "hex_m30"), (0, "bore_m16")]),
    ("Insert the brass bolt into the correct hole. Then place the nut in the matching pocket.", TWO_BOLTS_NUT, [(0, "bore_m16"), (2, "hex_m30")]),
    ("Seat the 16 mm bolt in its hole and the nut in its pocket.", TWO_BOLTS_NUT, [(0, "bore_m16"), (2, "hex_m30")]),
    ("Put the larger bolt into the hole matching its size.", TWO_BOLTS_NUT, [(1, "bore_m24")]),
    ("Move the bigger of the two bolts to its hole.", TWO_BOLTS_NUT, [(1, "bore_m24")]),
    # hidden-style compositions
    ("Put every nut into the hex pocket that matches it.", NUTS3, [(0, "hex_m24"), (1, "hex_m30"), (2, "hex_m36")]),
    ("Seat all of the nuts in their pockets.", NUTS3, [(0, "hex_m24"), (1, "hex_m30"), (2, "hex_m36")]),
    ("Place the largest nut in its pocket.", NUTS3, [(2, "hex_m36")]),
    ("Put the M24 nut into the tray.", NUTS3, [(0, "tray")]),
    ("Lay the washer over the biggest hole, then push the bolt through it.", WASHER_BOLT, [(0, "bore_m30"), (1, "bore_m30")]),
    ("Place the washer flat over the largest hole and afterwards insert the bolt through the washer.", WASHER_BOLT, [(0, "bore_m30"), (1, "bore_m30")]),
    ("Slide the washer onto the bolt.", WASHER_BOLT, [(0, "on:1")]),
    ("Put the washer on top of the bolt.", WASHER_BOLT, [(0, "on:1")]),
    ("Put the brass nut in its hex pocket.", TWO_NUTS_MAT, [(0, "hex_m30")]),
    ("Place the white nut into the matching pocket.", TWO_NUTS_MAT, [(1, "hex_m30")]),
    ("Insert the bolt closest to the tray into its hole.", TWO_BOLTS_POS, [(0, "bore_m16")]),
    ("Insert the bolt furthest from the tray into its hole.", TWO_BOLTS_POS, [(1, "bore_m16")]),
    ("Put the bolt nearest the robot in the tray.", TWO_BOLTS_POS, [(0, "tray")]),
    ("Before seating the nut in its pocket, put the small bolt in its hole.", TWO_BOLTS_NUT, [(0, "bore_m16"), (2, "hex_m30")]),
    ("Seat the nut in its pocket after inserting the small bolt into its hole.", TWO_BOLTS_NUT, [(0, "bore_m16"), (2, "hex_m30")]),
    # batch 2: quantifiers, references, sizes written other ways
    ("Put both bolts into their matching holes.", TWO_BOLTS_NUT, [(0, "bore_m16"), (1, "bore_m24")]),
    ("Insert each bolt into the hole that matches its size.", TWO_BOLTS_NUT, [(0, "bore_m16"), (1, "bore_m24")]),
    ("Put the M16 bolt in the M16 hole.", TWO_BOLTS_NUT, [(0, "bore_m16")]),
    ("Put the m24 bolt into its hole.", TWO_BOLTS_NUT, [(1, "bore_m24")]),
    ("Place the M24x70 bolt in the hole that matches it.", TWO_BOLTS_NUT, [(1, "bore_m24")]),
    ("Pick up the nut and drop it in the tray.", TWO_BOLTS_NUT, [(2, "tray")]),
    ("Put the nut into the tray, then put the smaller bolt in its hole.", TWO_BOLTS_NUT, [(2, "tray"), (0, "bore_m16")]),
    ("Take the washer and put it in the tray.", WASHER_BOLT, [(0, "tray")]),
    ("Put the washer over the hole that the bolt goes in, then insert the bolt through the washer.", WASHER_BOLT, [(0, "bore_m30"), (1, "bore_m30")]),
    ("Place the smallest nut and the largest nut into their pockets.", NUTS3, [(0, "hex_m24"), (2, "hex_m36")]),
    ("Move the 30 mm nut to its matching hex pocket.", NUTS3, [(1, "hex_m30")]),
    ("Seat the middle-sized nut in its pocket.", NUTS3, [(1, "hex_m30")]),
    # batch 3 (organiser v3-merge skills: washer on a standing bolt, washer->bore + bolt through it, decoy nuts)
    ("Stand the bolt on its head in the tray.", STAND, [(0, "tray", "standing")]),
    ("Put the bolt in the tray standing on its head.", STAND, [(0, "tray", "standing")]),
    ("Place the bolt upright in the tray.", STAND, [(0, "tray", "standing")]),
    ("Put the bolt in the tray.", STAND, [(0, "tray", "")]),
    ("Put the standing bolt in the tray.", LYING_STANDING, [(1, "tray", "")]),
    ("Move the lying bolt to the tray.", LYING_STANDING, [(0, "tray", "")]),
    ("Put the washer onto the bolt.", WASHER_2BOLTS, [(0, "on:2")]),
    ("Put the washer on the standing bolt.", WASHER_2BOLTS, [(0, "on:2")]),
    ("Put the bolt through the washer into the largest hole.", WASHER_BOLT, [(0, "over:bore_m30"), (1, "through:bore_m30:0")]),
    ("Insert the bolt into the M30 hole through a washer.", WASHER_BOLT, [(0, "over:bore_m30"), (1, "through:bore_m30:0")]),
    ("Put the washer over the M30 hole and the bolt in the M30 hole.", WASHER_BOLT, [(0, "over:bore_m30"), (1, "through:bore_m30:0")]),
    ("Insert the bolt into the M30 hole, then lay the washer over the M30 hole.", WASHER_BOLT, [(0, "over:bore_m30"), (1, "through:bore_m30:0")]),
    ("Insert the bolt into the largest hole.", WASHER_SEATED, [(1, "through:bore_m30:0")]),
    ("Insert the bolt through the washer that is already on the fixture.", WASHER_SEATED, [(1, "through:bore_m30:0")]),
    ("Put all three nuts in their matching hex pockets.", NUTS3 + [dict(P("nut_m30", 0.75, -0.12), confidence=0.4)],
     [(0, "hex_m24"), (1, "hex_m30"), (2, "hex_m36")]),
    ("Seat each nut in the hex pocket that matches its size.", NUTS3 + [dict(P("nut_m30", 0.75, -0.12), confidence=0.4)],
     [(0, "hex_m24"), (1, "hex_m30"), (2, "hex_m36")]),
    # batch 4: wording of the cov2_* stand-ins
    ("Put the nut in its pocket first; after that, put the bolt in its hole.", [P("nut_m36", 0.93, -0.2), P("bolt_m24x70", 0.62, -0.15)],
     [(0, "hex_m36"), (1, "bore_m24")]),
    ("Put the small nut in the tray and the big nut in its hex pocket.", [P("nut_m30", 0.93, -0.2), P("nut_m16", 0.62, -0.15)],
     [(1, "tray"), (0, "hex_m30")]),
    ("Put the middle-sized bolt in the hole that matches its size.",
     [P("bolt_m24x70", 0.62, -0.15), P("bolt_m16x50", 0.66, -0.37), P("bolt_m30x100", 0.9, -0.36)], [(0, "bore_m24")]),
    ("Sort the bolts into the holes that fit them.",
     [P("bolt_m24x70", 0.62, -0.15), P("bolt_m16x50", 0.66, -0.37), P("bolt_m30x100", 0.9, -0.36)], [(0, "bore_m24"), (1, "bore_m16"), (2, "bore_m30")]),
    ("Sort the parts: the bolt into its hole, each nut into the pocket that fits it.",
     [P("bolt_m16x50", 0.62, -0.15), P("nut_m24", 0.66, -0.37), P("nut_m30", 0.93, -0.2)], [(0, "bore_m16"), (1, "hex_m24"), (2, "hex_m30")]),
    ("Put the brass nut in the pocket that matches its size and leave the other nut where it is.",
     [P("nut_m30", 0.93, -0.2, "brass"), P("nut_m30", 0.62, -0.15, "nylon")], [(0, "hex_m30")]),
    # batch 5: seats named by their own dimension (v4 stand-in triage, 28 Nov)
    ("Lay the 33 mm washer flat over the 28 mm hole.", [P("washer_m33", .7, -.2)], [(0, "bore_m24")]),
    ("Lay the M20 washer flat over the 20 mm hole.", [P("washer_m20", .7, -.2)], [(0, "bore_m16")]),
    ("Put the M33 washer over the 28 mm hole and push the M24 bolt through the washer into the hole.",
     [P("washer_m33", .7, -.2), P("bolt_m24x70", .8, -.3, pose="lying")], [(0, "over:bore_m24"), (1, "through:bore_m24:0")]),
    ("Place the washer over the 35 mm opening.", [P("washer_m33", .7, -.2)], [(0, "bore_m30")]),
    ("Seat the nut in the 51 mm hex pocket.", NUTS3, [(1, "hex_m30")]),
    ("Put the M20 washer in the tray and the 16 mm bolt in the M16 hole.", [P("washer_m20", .7, -.2), P("bolt_m16x50", .8, -.3)],
     [(0, "tray"), (1, "bore_m16")]),
    ("Seat the M24 nut in its hex pocket.", [P("nut_m30", 0.70, -0.10), P("nut_m24", 0.80, -0.20), P("nut_m36", 0.90, -0.30)], [(1, "hex_m24")]),
]


def norm(d: str) -> str:
    if d.startswith("over:"):
        return d.split(":", 1)[1]
    if d.startswith("through:"):
        return d.split(":")[1]
    return d


def main() -> None:
    ok = 0
    for instr, parts, want in CASES:
        p = plan(instr, parts, SEATS)
        exact = any(":" in w[1] or len(w) > 2 for w in want)       # exact dests (and poses) where the case gives them
        got = [(g.part, g.dest, g.pose) if len(want[0]) > 2 else (g.part, g.dest) for g in p.goals] if exact \
            else [(g.part, norm(g.dest)) for g in p.goals]
        good = got == want if p.ordered or len(want) > 1 and any(w in instr.lower() for w in ("then", "first", "before", "after")) \
            else sorted(got) == sorted(want)
        ok += good
        if not good:
            print(f"FAIL: {instr}\n      want {want}\n      got  {got} ordered={p.ordered} notes={p.notes}")
    print(f"\nparaphrases right: {ok}/{len(CASES)}")


if __name__ == "__main__":
    main()
