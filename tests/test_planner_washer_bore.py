"""Audit #9 (RC_PLANNER_WASHER_BORE=1, default off): 'the washer over the hole' with no size always took the largest
bore, and 'through it' then forced the bolt into that bore. With the flag on, an unsized over-hole defaults to the
bore of the bolt sent through the washer, and a bolt keeps its own bore when the washer's hole was only that default.
With no bolt through it, the largest bore stays the default. Pure Python, < 1 s."""
from __future__ import annotations

import pytest

from rc.planner.fastener_planner import plan

SEATS = {"tray": (0.59, 0.15, 0.022), "bore_m16": (0.667, 0.154, 0.115), "bore_m24": (0.667, 0.236, 0.115),
         "bore_m30": (0.667, 0.068, 0.115), "hex_m24": (0.737, 0.068, 0.115), "hex_m30": (0.737, 0.228, 0.115),
         "hex_m36": (0.737, 0.145, 0.115)}


def P(kit, x, y, pose=""):
    return {"kit": kit, "shape": kit.split("_")[0], "pos": (x, y, 0.01), "material": None, "confidence": 0.9,
            "pose": pose}


W_TWO = [P("washer_m24", 0.70, -0.15), P("bolt_m24x70", 0.85, -0.25), P("bolt_m16x50", 0.62, -0.30)]
W_ONE = [P("washer_m24", 0.70, -0.15), P("bolt_m24x70", 0.85, -0.25)]
W_M30_M24 = [P("washer_m33", 0.70, -0.15), P("bolt_m24x70", 0.85, -0.25), P("bolt_m30x100", 0.62, -0.30)]

# (instruction, parts, goals with the flag on, goals at aef71ab / flag off)
FIXED = [
    ("Put the washer over the hole, then insert the M24 bolt through it.", W_TWO,
     [(0, "over:bore_m24"), (1, "through:bore_m24:0")], [(0, "over:bore_m30"), (1, "through:bore_m30:0")]),
    ("Put the washer over the hole, then insert the M24 bolt through the washer.", W_TWO,
     [(0, "over:bore_m24"), (1, "through:bore_m24:0")], [(0, "over:bore_m30"), (1, "through:bore_m30:0")]),
    ("Put the washer over the hole, then insert the M24 bolt into its hole through the washer.", W_TWO,
     [(0, "over:bore_m24"), (1, "through:bore_m24:0")], [(0, "over:bore_m30"), (1, "through:bore_m30:0")]),
    ("Lay the washer over the hole and push the smaller bolt through it.", W_TWO,
     [(0, "over:bore_m16"), (2, "through:bore_m16:0")], [(0, "over:bore_m30"), (2, "through:bore_m30:0")]),
    ("Place the washer on the hole, then push the bolt through it.", W_ONE,
     [(0, "over:bore_m24"), (1, "through:bore_m24:0")], [(0, "over:bore_m30"), (1, "through:bore_m30:0")]),
    ("Cover the hole with the washer, then slide the 16 mm bolt through it.", W_TWO,
     [(0, "over:bore_m16"), (2, "through:bore_m16:0")], [(0, "over:bore_m30"), (2, "through:bore_m30:0")]),
    # two bolts of different sizes through it: no single bore, so the washer keeps the largest-bore default, and the
    # M24 bolt keeps its own hole instead of being forced into the washer's
    ("Put the washer over the hole, then push the M24 bolt through it, then push the M30 bolt through it.", W_M30_M24,
     [(0, "over:bore_m30"), (1, "bore_m24"), (2, "through:bore_m30:0")],
     [(0, "over:bore_m30"), (1, "through:bore_m30:0"), (2, "through:bore_m30:0")]),
]

# must not change with the flag on: sized or ranked holes, no bolt through the washer, the washer to the tray
SAME = [
    ("Put the washer over the M16 hole, then insert the M24 bolt through it.", W_TWO,
     [(0, "over:bore_m16"), (1, "through:bore_m16:0")]),
    ("Lay the washer over the 28 mm hole, then push the smaller bolt through it.", W_TWO,
     [(0, "over:bore_m24"), (2, "through:bore_m24:0")]),
    ("Lay the washer over the biggest hole, then push the M24 bolt through it.", W_TWO,
     [(0, "over:bore_m30"), (1, "through:bore_m30:0")]),
    ("Put the washer over the hole.", W_TWO, [(0, "over:bore_m30")]),
    ("Put the washer over the hole, then put the M24 bolt in its hole.", W_TWO, [(0, "over:bore_m30"), (1, "bore_m24")]),
    ("Put the washer in the tray.", W_TWO, [(0, "tray")]),
    ("Put the washer in the tray, then insert the M24 bolt into its hole.", W_TWO, [(0, "tray"), (1, "bore_m24")]),
    ("Insert the M24 bolt through the washer into its hole.", W_TWO, [(0, "over:bore_m24"), (1, "through:bore_m24:0")]),
    ("Lay the washer over the hole that fits the smaller bolt, then insert that bolt through it.", W_TWO,
     [(0, "over:bore_m16"), (2, "through:bore_m16:0")]),
]


def _goals(text, parts):
    return [(g.part, g.dest) for g in plan(text, parts, SEATS).goals]


@pytest.mark.parametrize("text,parts,want_on,want_off", FIXED)
def test_unsized_over_hole_follows_the_bolt_through_it(text, parts, want_on, want_off, monkeypatch):
    monkeypatch.setenv("RC_PLANNER_WASHER_BORE", "1")
    assert _goals(text, parts) == want_on
    monkeypatch.setenv("RC_PLANNER_WASHER_BORE", "0")   # sub18: default on, so off is explicit
    assert _goals(text, parts) == want_off


@pytest.mark.parametrize("text,parts,want", SAME)
def test_must_not_change(text, parts, want, monkeypatch):
    monkeypatch.setenv("RC_PLANNER_WASHER_BORE", "1")
    on = plan(text, parts, SEATS)
    monkeypatch.setenv("RC_PLANNER_WASHER_BORE", "0")   # sub18: default on, so off is explicit
    off = plan(text, parts, SEATS)
    assert repr(on) == repr(off)
    assert [(g.part, g.dest) for g in on.goals] == want
