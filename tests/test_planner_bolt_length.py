"""Audit #22 (RC_BOLT_LENGTH=1; default off = the old plan): a bolt named by its length ('the 50 mm bolt') became
m50, matched no bolt and fell back to the most confident one, here the M24 decoy (the rep scores 0). With the flag on,
lengths map to kits (M16x50, M24x70, M30x100) and a size no visible part has gives no part plus a 'no X for' note.
Diameters ('the 30 mm nut', 'the 16 mm bolt', 'the M24 bolt') must not change."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from rc.planner import fastener_planner as PL  # noqa: E402


def _p(kit, x, y, conf=0.9):
    return {"kit": kit, "shape": kit.split("_")[0], "pos": (x, y, 0.01), "material": None, "confidence": conf,
            "pose": "lying"}


SEATS = {"tray": (0.59, 0.15, 0.022), "bore_m16": (0.667, 0.154, 0.115), "bore_m24": (0.667, 0.236, 0.115),
         "bore_m30": (0.667, 0.068, 0.115), "hex_m24": (0.737, 0.068, 0.115), "hex_m30": (0.737, 0.228, 0.115),
         "hex_m36": (0.737, 0.145, 0.115)}
# public bolt_and_nut scene with the M24 decoy the most confident bolt (the fallback's pick)
BN = [_p("bolt_m16x50", 0.70, -0.10, 0.8), _p("bolt_m24x70", 0.66, -0.30, 0.95), _p("nut_m30", 0.92, -0.20)]
B3 = [_p("bolt_m16x50", 0.70, -0.10, 0.8), _p("bolt_m24x70", 0.66, -0.30, 0.95), _p("bolt_m30x100", 0.90, -0.36, 0.7)]
NUTS3 = [_p("nut_m24", 0.70, -0.10), _p("nut_m30", 0.80, -0.20), _p("nut_m36", 0.90, -0.30)]


def _goals(text, parts):
    return [(g.part, g.dest) for g in PL.plan(text, parts, SEATS).goals]


LENGTHS = [
    ("Put the 50 mm bolt into its hole.", BN, [(0, "bore_m16")]),
    ("Insert the 50 mm long bolt into the hole that matches its size.", BN, [(0, "bore_m16")]),
    ("Put the 50mm-long bolt in its hole, then seat the nut in its hex pocket.", BN, [(0, "bore_m16"), (2, "hex_m30")]),
    ("Seat the fifty-millimetre bolt in its matching hole and the nut in its matching hex pocket.", BN,
     [(0, "bore_m16"), (2, "hex_m30")]),
    ("Put the 70 mm bolt in the tray.", B3, [(1, "tray")]),
    ("Insert the bolt that is 70 mm long into its hole.", B3, [(1, "bore_m24")]),
    ("Insert the 100 mm bolt into its hole.", B3, [(2, "bore_m30")]),
    ("Put the bolt, 100 millimetres long, in the tray.", B3, [(2, "tray")]),
    ("Move the 100-mm-long bolt to the hole that fits it.", B3, [(2, "bore_m30")]),
]


@pytest.mark.parametrize("text, parts, want", LENGTHS)
def test_bolt_length_maps_to_kit(text, parts, want, monkeypatch):
    monkeypatch.setenv("RC_BOLT_LENGTH", "1")
    assert _goals(text, parts) == want


@pytest.mark.parametrize("text, parts, kind", [
    ("Put the 80 mm bolt into its hole.", BN, "bolt"),          # no kit is 80 mm (old: the M24 decoy)
    ("Put the 120 mm bolt in the tray.", B3, "bolt"),
    ("Put the 50 mm nut in its hex pocket.", BN, "nut"),          # no M50 nut
    ("Insert the 100 mm bolt into its hole.", BN, "bolt"),       # a real length whose bolt isn't on the table
])
def test_impossible_size_gives_no_part_and_a_note(text, parts, kind, monkeypatch):
    monkeypatch.setenv("RC_BOLT_LENGTH", "1")
    p = PL.plan(text, parts, SEATS)
    assert p.goals == []
    assert any(n.startswith(f"no {kind} for ") for n in p.notes), p.notes


def test_impossible_size_keeps_the_rest_of_the_plan(monkeypatch):
    monkeypatch.setenv("RC_BOLT_LENGTH", "1")
    p = PL.plan("Put the 80 mm bolt in its hole and the nut in its hex pocket.", BN, SEATS)
    assert [(g.part, g.dest) for g in p.goals] == [(2, "hex_m30")]
    assert "no bolt for 'm80 bolt'" in p.notes


def test_flag_off_is_the_old_plan(monkeypatch):
    monkeypatch.setenv("RC_BOLT_LENGTH", "0")   # sub18: default on, so off is explicit
    assert _goals("Put the 50 mm bolt into its hole.", BN) == [(1, "bore_m24")]      # the bug: the decoy
    assert _goals("Put the 80 mm bolt into its hole.", BN) == [(1, "bore_m24")]


MUST_NOT_CHANGE = [
    ("Move the 30 mm nut to its matching hex pocket.", NUTS3, [(1, "hex_m30")]),
    ("Put the M24 bolt in its hole.", BN, [(1, "bore_m24")]),
    ("Seat the 16 mm bolt in its hole and the nut in its pocket.", BN, [(0, "bore_m16"), (2, "hex_m30")]),
    ("Put the 24-millimetre nut into the tray.", NUTS3, [(0, "tray")]),
    ("Place the M30 x 100 bolt in the hole that matches it.", B3, [(2, "bore_m30")]),
    ("Put the smaller bolt in the 20 mm hole.", BN, [(0, "bore_m16")]),
    ("Put the smaller bolt in the hole that matches its size, then seat the nut in the hex pocket that matches its size.",
     BN, [(0, "bore_m16"), (2, "hex_m30")]),
]


@pytest.mark.parametrize("text, parts, want", MUST_NOT_CHANGE)
def test_diameters_unchanged(text, parts, want, monkeypatch):
    got = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("RC_BOLT_LENGTH", flag)
        p = PL.plan(text, parts, SEATS)
        got[flag] = ([(g.part, g.dest, g.mention, g.pose) for g in p.goals], p.ordered, p.notes, p.order_cue)
        assert [(g.part, g.dest) for g in p.goals] == want
    assert got["0"] == got["1"]


@pytest.mark.parametrize("text", ["Move the bolt 50 mm closer to the tray.", "Lift the nut 100 mm, then put the bolt in the tray.",
                                  "Put the washer 70 mm from the bolt."])
def test_distances_are_not_lengths(text, monkeypatch):
    monkeypatch.setenv("RC_BOLT_LENGTH", "1")
    assert "x50" not in PL._normalize(text) and "x70" not in PL._normalize(text) and "x100" not in PL._normalize(text)


def _dump(text, parts, seats):
    p = PL.plan(text, parts, seats)
    return ([(g.part, g.dest, g.mention, g.pose) for g in p.goals], p.ordered, p.notes, p.order_cue)


def test_flag_on_identical_on_stress_and_paraphrase_sets(monkeypatch):
    """Offline gate: every stress-set case (pack + generated) and every paraphrase plans identically with the flag on."""
    import test_planner_paraphrase as TP
    from test_planner_stress import DEFAULT_SET
    cases = [(c["instruction"], c["parts"], c["seats"]) for c in
             (json.loads(x) for x in Path(DEFAULT_SET).read_text().splitlines() if x.strip())]
    cases += [(i, parts, TP.SEATS) for i, parts, _ in TP.CASES]
    monkeypatch.setenv("RC_BOLT_LENGTH", "0")
    off = [_dump(*c) for c in cases]
    monkeypatch.setenv("RC_BOLT_LENGTH", "1")
    on = [_dump(*c) for c in cases]
    diff = [cases[k][0] for k in range(len(cases)) if off[k] != on[k]]
    assert not diff, diff[:5]
