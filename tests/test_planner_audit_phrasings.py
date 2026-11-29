"""Tests for TICKET-PLANNER-AUDIT (`RC_PLANNER_AUDIT=1`, default OFF):
covers audit bugs #6, #7, #8, #9, #20, #21, #22, #24, dynamic flag toggling,
`RC_BOLT_ON_WASHER` (#5) compatibility, `Estimator._plan` `plan_missing` counting,
and offline-gate identity on public & paraphrase phrasings."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from rc.planner import fastener_planner as PL  # noqa: E402

SEATS = {
    "tray": (0.59, 0.15, 0.022),
    "bore_m16": (0.667, 0.154, 0.115),
    "bore_m24": (0.667, 0.236, 0.115),
    "bore_m30": (0.667, 0.068, 0.115),
    "hex_m24": (0.737, 0.068, 0.115),
    "hex_m30": (0.737, 0.228, 0.115),
    "hex_m36": (0.737, 0.145, 0.115),
}


def P(kit: str, x: float, y: float, material: str | None = None, pose: str = "lying", z: float = 0.01,
      conf: float = 0.9) -> dict:
    return {
        "kit": kit,
        "shape": kit.split("_")[0],
        "pos": (x, y, z),
        "material": material,
        "confidence": conf,
        "pose": pose,
    }


TWO_BOLTS_NUT = [
    P("bolt_m16x50", 0.70, -0.10, "brass"),
    P("bolt_m24x70", 0.66, -0.30, "nylon"),
    P("nut_m30", 0.92, -0.20, "aluminium"),
]
THREE_BOLTS_NUT = [
    P("bolt_m16x50", 0.70, -0.10, "brass"),
    P("bolt_m24x70", 0.66, -0.30, "nylon"),
    P("bolt_m30x100", 0.82, -0.35, "stainless_steel"),
    P("nut_m30", 0.92, -0.20, "aluminium"),
]
NUTS3 = [
    P("nut_m24", 0.70, -0.10),
    P("nut_m30", 0.80, -0.20),
    P("nut_m36", 0.90, -0.30),
]
WASHER_2BOLTS = [
    P("washer_m33", 0.70, -0.15, pose="flat"),
    P("bolt_m24x70", 0.85, -0.25),
    P("bolt_m30x100", 0.62, -0.30),
]


def _goals(instr: str, parts: list[dict], seats: dict = SEATS) -> list[tuple[int, str]]:
    return [(g.part, g.dest) for g in PL.plan(instr, parts, seats).goals]


# ------------------------------------------------------------------ #6 Anaphor / bare repeated noun binds decoy
@pytest.mark.parametrize("instr, want", [
    ("Grab the smaller bolt and insert this bolt into its hole.", [(0, "bore_m16")]),
    ("Grab the smaller bolt and insert the bolt into its hole.", [(0, "bore_m16")]),
    ("Pick up the M16 bolt, then place that bolt in the tray.", [(0, "tray")]),
    ("Pick up the smaller bolt, then insert this smaller bolt into its hole.", [(0, "bore_m16")]),
    ("Take the M30 nut and seat the same nut in its pocket.", [(2, "hex_m30")]),
])
def test_audit_6_anaphor_and_bare_noun_no_decoy(instr, want, monkeypatch):
    monkeypatch.setenv("RC_PLANNER_AUDIT", "1")
    p = PL.plan(instr, TWO_BOLTS_NUT, SEATS)
    assert [(g.part, g.dest) for g in p.goals] == want
    assert not any(n.startswith("no ") for n in p.notes), p.notes


def test_audit_6_default_off_reproduces_old_decoy(monkeypatch):
    """Dynamic toggle: default OFF keeps stack-15 behaviour; ON fixes #6."""
    instr = "Grab the smaller bolt and insert this bolt into its hole."
    monkeypatch.delenv("RC_PLANNER_AUDIT", raising=False)
    p_off = PL.plan(instr, TWO_BOLTS_NUT, SEATS)
    assert len(p_off.goals) == 2  # old bug binds decoy M24 as well
    monkeypatch.setenv("RC_PLANNER_AUDIT", "1")
    p_on = PL.plan(instr, TWO_BOLTS_NUT, SEATS)
    assert [(g.part, g.dest) for g in p_on.goals] == [(0, "bore_m16")]
    monkeypatch.setenv("RC_PLANNER_AUDIT", "0")
    assert [(g.part, g.dest) for g in PL.plan(instr, TWO_BOLTS_NUT, SEATS).goals] == [
        (g.part, g.dest) for g in p_off.goals
    ]


def test_audit_6_does_not_backshare_coref_dest_to_unrelated_part(monkeypatch):
    monkeypatch.setenv("RC_PLANNER_AUDIT", "1")
    p = PL.plan("Grab the nut. Grab the smaller bolt and insert this bolt into its hole.", TWO_BOLTS_NUT, SEATS)
    assert [(g.part, g.dest) for g in p.goals] == [(0, "bore_m16")]
    assert any("no destination for 'nut'" in n for n in p.notes)


def test_audit_6_seatref_anaphor_still_works(monkeypatch):
    monkeypatch.setenv("RC_PLANNER_AUDIT", "1")
    p = PL.plan("Lay the washer over the hole that matches the larger bolt, then put that bolt through it.",
                WASHER_2BOLTS, SEATS)
    assert [(g.part, g.dest) for g in p.goals] == [(0, "over:bore_m30"), (2, "through:bore_m30:0")]


# ------------------------------------------------------------------ #7 Dropped mentions with no destination
@pytest.mark.parametrize("instr, parts, want", [
    ("Insert the smaller bolt into its hole first, and then seat the nut.", TWO_BOLTS_NUT,
     [(0, "bore_m16"), (2, "hex_m30")]),
    ("Seat the nut in its hex pocket first, and then insert the smaller bolt.", TWO_BOLTS_NUT,
     [(2, "hex_m30"), (0, "bore_m16")]),
    ("Put the smaller bolt in the tray, and then the nut.", TWO_BOLTS_NUT,
     [(0, "tray"), (2, "tray")]),
    ("Insert the smaller bolt into its hole, and then the nut.", TWO_BOLTS_NUT,
     [(0, "bore_m16"), (2, "hex_m30")]),
    ("Put the nut in its recess.", TWO_BOLTS_NUT, [(2, "hex_m30")]),
    ("Put the nut in the matching slot.", TWO_BOLTS_NUT, [(2, "hex_m30")]),
    ("Put the nut in its seat.", TWO_BOLTS_NUT, [(2, "hex_m30")]),
    ("Insert the M16 bolt into the fixture.", TWO_BOLTS_NUT, [(0, "bore_m16")]),
    ("Seat the M24 bolt in the block.", TWO_BOLTS_NUT, [(1, "bore_m24")]),
    ("Put both nuts in their seats.", NUTS3[:2], [(0, "hex_m24"), (1, "hex_m30")]),
    ("Put the washer over the M24 hole first, and then insert the M24 bolt.", WASHER_2BOLTS,
     [(0, "over:bore_m24"), (1, "through:bore_m24:0")]),
])
def test_audit_7_default_seat_and_seat_words(instr, parts, want, monkeypatch):
    monkeypatch.setenv("RC_PLANNER_AUDIT", "1")
    p = PL.plan(instr, parts, SEATS)
    assert [(g.part, g.dest) for g in p.goals] == want


def test_audit_7_estimator_counts_no_destination_in_plan_missing(monkeypatch):
    from rc.oracle import fastener_state as FS
    from rc.perception.fastener_source import Estimator

    e = Estimator.__new__(Estimator)
    e.FS, e.PL, e.log = FS, PL, []
    names = ["w0", "b0"]
    raw_parts = [P("washer_m33", 0.70, -0.15, pose="flat"), P("bolt_m16x50", 0.80, -0.25)]
    parts = {
        n: FS.PartState(n, p["kit"], np.array(p["pos"], float), np.eye(3),
                        FS.LYING if p["shape"] == "bolt" else FS.FLAT, 0.9, 0, "")
        for n, p in zip(names, raw_parts)
    }
    seats = {
        k: FS.SeatState(k, FS.HOLE if k.startswith("bore") else (FS.TRAY if k == "tray" else FS.POCKET),
                        np.array(v[:2]), v[2], v[2] - 0.05, 0.0)
        for k, v in SEATS.items()
    }
    instr = "Grab the washer."
    monkeypatch.setenv("RC_PLANNER_AUDIT", "0")
    e._plan({"instruction": instr}, parts, seats)
    assert e._plan_missing == 0

    monkeypatch.setenv("RC_PLANNER_AUDIT", "1")
    e._plan({"instruction": instr}, parts, seats)
    assert e._plan_missing == 1
    assert e._plan_missing_kinds == ["washer"]


# ------------------------------------------------------------------ #8 Order detection & N-goal clause ordering
@pytest.mark.parametrize("instr, parts, want", [
    ("In this order: the nut in its pocket, the smaller bolt in its hole.", TWO_BOLTS_NUT,
     [(2, "hex_m30"), (0, "bore_m16")]),
    ("Seat the nut in its pocket only when the smaller bolt is in its hole.", TWO_BOLTS_NUT,
     [(0, "bore_m16"), (2, "hex_m30")]),
    ("Seat the nut in its pocket once the smaller bolt is in its hole.", TWO_BOLTS_NUT,
     [(0, "bore_m16"), (2, "hex_m30")]),
    ("Once the smaller bolt is in its hole, seat the nut in its pocket.", TWO_BOLTS_NUT,
     [(0, "bore_m16"), (2, "hex_m30")]),
    ("Seat the nut in its pocket, but before that insert the smaller bolt into its hole.", TWO_BOLTS_NUT,
     [(0, "bore_m16"), (2, "hex_m30")]),
    ("Seat the nut in its pocket. Before that, insert the smaller bolt into its hole.", TWO_BOLTS_NUT,
     [(0, "bore_m16"), (2, "hex_m30")]),
    ("Put the nut in its pocket second, and insert the smaller bolt into its hole first.", TWO_BOLTS_NUT,
     [(0, "bore_m16"), (2, "hex_m30")]),
    ("Insert the M24 bolt into its hole last, the M16 bolt into its hole first, and seat the nut in its pocket second.",
     TWO_BOLTS_NUT, [(0, "bore_m16"), (2, "hex_m30"), (1, "bore_m24")]),
    ("Seat the nut in its pocket after inserting the M16 bolt into its hole and putting the M24 bolt in the tray.",
     TWO_BOLTS_NUT, [(0, "bore_m16"), (1, "tray"), (2, "hex_m30")]),
    ("Put the M16 bolt in the tray, then seat the nut in its pocket after inserting the M24 bolt into its hole.",
     TWO_BOLTS_NUT, [(0, "tray"), (1, "bore_m24"), (2, "hex_m30")]),
    ("Before seating the nut in its pocket, insert the M16 bolt into its hole and put the M24 bolt in the tray.",
     TWO_BOLTS_NUT, [(0, "bore_m16"), (1, "tray"), (2, "hex_m30")]),
    ("2) Seat the nut in its pocket. 1) Insert the smaller bolt into its hole.", TWO_BOLTS_NUT,
     [(0, "bore_m16"), (2, "hex_m30")]),
])
def test_audit_8_order_detection_and_ngoal_ordering(instr, parts, want, monkeypatch):
    monkeypatch.setenv("RC_PLANNER_AUDIT", "1")
    p = PL.plan(instr, parts, SEATS)
    assert p.ordered, f"expected ordered=True for {instr!r}"
    assert [(g.part, g.dest) for g in p.goals] == want


def test_audit_8_second_bolt_modifier_stays_unordered(monkeypatch):
    monkeypatch.setenv("RC_PLANNER_AUDIT", "1")
    p = PL.plan("Put the second bolt in the tray and seat the nut in its hex pocket.", TWO_BOLTS_NUT, SEATS)
    assert not p.ordered


# ------------------------------------------------------------------ #9 Unsized washer over the hole
def test_audit_9_unsized_washer_over_hole_matches_bolt(monkeypatch):
    monkeypatch.setenv("RC_PLANNER_AUDIT", "1")
    p = PL.plan("Put the washer over the hole, then insert the M24 bolt through it.", WASHER_2BOLTS, SEATS)
    assert [(g.part, g.dest) for g in p.goals] == [(0, "over:bore_m24"), (1, "through:bore_m24:0")]


def test_audit_9_unsized_washer_with_tray_bolt_and_through_bolt(monkeypatch):
    monkeypatch.setenv("RC_PLANNER_AUDIT", "1")
    parts = [
        P("washer_m33", 0.70, -0.15, pose="flat"),
        P("bolt_m16x50", 0.60, -0.25),
        P("bolt_m24x70", 0.85, -0.25),
        P("bolt_m30x100", 0.90, -0.35),
    ]
    p = PL.plan("Put the M16 bolt in the tray. Lay the washer over the hole, then push the M24 bolt through it.",
                parts, SEATS)
    assert [(g.part, g.dest) for g in p.goals] == [(1, "tray"), (0, "over:bore_m24"), (2, "through:bore_m24:0")]


def test_audit_9_unsized_washer_fallback_when_no_bolt(monkeypatch):
    monkeypatch.setenv("RC_PLANNER_AUDIT", "1")
    p = PL.plan("Put the washer over the hole.", [P("washer_m33", 0.70, -0.15, pose="flat")], SEATS)
    assert [(g.part, g.dest) for g in p.goals] == [(0, "over:bore_m30")]


def test_audit_9_compatible_with_bolt_on_washer_flag(monkeypatch):
    """RC_PLANNER_AUDIT=1 preserves RC_BOLT_ON_WASHER (#5) toggling."""
    instr = "Put the washer over the hole, then put the M24 bolt on top of the washer."
    monkeypatch.setenv("RC_PLANNER_AUDIT", "1")
    monkeypatch.delenv("RC_BOLT_ON_WASHER", raising=False)
    assert _goals(instr, WASHER_2BOLTS) == [(0, "over:bore_m24"), (1, "through:bore_m24:0")]

    monkeypatch.setenv("RC_BOLT_ON_WASHER", "0")
    assert _goals(instr, WASHER_2BOLTS) == [(0, "over:bore_m24"), (1, "on:0")]


# ------------------------------------------------------------------ #20 Locative modifier & nut "hole"
def test_audit_20_locative_next_to_tray_does_not_override_pocket(monkeypatch):
    monkeypatch.setenv("RC_PLANNER_AUDIT", "1")
    # tray is at (0.59, 0.15): nut 0 is next to tray, nut 1 is far (and higher confidence to prove near= disambiguates)
    nuts = [P("nut_m30", 0.62, 0.10, conf=0.80), P("nut_m30", 0.90, -0.35, conf=0.95)]
    for instr in (
        "Put the nut next to the tray into its pocket.",
        "Put the nut beside the tray into its hex pocket.",
        "Put the nut sitting near the tray into its pocket.",
    ):
        assert _goals(instr, nuts) == [(0, "hex_m30")], instr


def test_audit_20_nut_hole_maps_to_pocket(monkeypatch):
    monkeypatch.setenv("RC_PLANNER_AUDIT", "1")
    assert _goals("Put the nut in its hole.", TWO_BOLTS_NUT) == [(2, "hex_m30")]
    clutter_nuts = [P("nut_m12", 0.60, -0.10), P("nut_m24", 0.70, -0.20), P("nut_m30", 0.80, -0.30)]
    assert _goals("Insert the smallest nut into its hole.", clutter_nuts) == [(1, "hex_m24")]
    assert _goals("Put the nut in the largest hole.", [P("nut_m36", 0.80, -0.20)]) == [(0, "hex_m36")]


# ------------------------------------------------------------------ #21 Elliptical coordination
def test_audit_21_elliptical_coordination(monkeypatch):
    monkeypatch.setenv("RC_PLANNER_AUDIT", "1")
    assert _goals("Put the M24 and M30 bolts in the tray.", THREE_BOLTS_NUT) == [(1, "tray"), (2, "tray")]
    assert _goals("Insert the M16 and M24 bolts into their holes.", THREE_BOLTS_NUT) == [
        (0, "bore_m16"), (1, "bore_m24"),
    ]
    assert _goals("Put the M24, M30, and M36 nuts in their pockets.", NUTS3) == [
        (0, "hex_m24"), (1, "hex_m30"), (2, "hex_m36"),
    ]
    p_stand = PL.plan("Stand the M16 and M24 bolts upright in the tray.", THREE_BOLTS_NUT, SEATS)
    assert [(g.part, g.dest, g.pose) for g in p_stand.goals] == [(0, "tray", "standing"), (1, "tray", "standing")]
    assert _goals("Put the 50 and 70 mm bolts in their holes.", THREE_BOLTS_NUT) == [
        (0, "bore_m16"), (1, "bore_m24"),
    ]


# ------------------------------------------------------------------ #22 Bolt length & unfound explicit size
def test_audit_22_bolt_lengths_and_no_decoy_fallback(monkeypatch):
    monkeypatch.setenv("RC_PLANNER_AUDIT", "1")
    assert _goals("Put the 50 mm bolt into its hole.", THREE_BOLTS_NUT) == [(0, "bore_m16")]
    assert _goals("Put the 70 mm bolt into its hole.", THREE_BOLTS_NUT) == [(1, "bore_m24")]
    assert _goals("Put the 100 mm bolt into its hole.", THREE_BOLTS_NUT) == [(2, "bore_m30")]

    # When the explicitly requested size is absent, must NOT fall back to a decoy bolt
    only_m24 = [P("bolt_m24x70", 0.66, -0.30, conf=0.95)]
    for instr in (
        "Put the 50 mm bolt into its hole.",
        "Put the M30 bolt into its hole.",
        "Put the 45 mm bolt in the tray.",
        "Put the 120 mm bolt in the tray.",
    ):
        p = PL.plan(instr, only_m24, SEATS)
        assert p.goals == [], f"unexpected decoy fallback for {instr!r}: {p.goals}"
        assert any(n.startswith("no bolt for '") for n in p.notes), p.notes


# ------------------------------------------------------------------ #24 Restated mentions & into...through
def test_audit_24_restated_mentions_no_spurious_missing_notes(monkeypatch):
    monkeypatch.setenv("RC_PLANNER_AUDIT", "1")
    p = PL.plan(
        "First insert the smaller bolt into its hole, then seat the nut in its pocket. "
        "The bolt must go in before the nut.",
        TWO_BOLTS_NUT, SEATS,
    )
    assert p.ordered
    assert [(g.part, g.dest) for g in p.goals] == [(0, "bore_m16"), (2, "hex_m30")]
    assert not any(n.startswith("no ") for n in p.notes), p.notes

    # Restated ordering sentence that reverses the earlier unordered mention order
    p2 = PL.plan(
        "Insert the smaller bolt into its hole and seat the nut in its pocket. "
        "The nut must go in before the bolt.",
        TWO_BOLTS_NUT, SEATS,
    )
    assert p2.ordered
    assert [(g.part, g.dest) for g in p2.goals] == [(2, "hex_m30"), (0, "bore_m16")]
    assert not any(n.startswith("no ") for n in p2.notes), p2.notes


def test_audit_24_into_hole_through_washer_nearest_preposition(monkeypatch):
    monkeypatch.setenv("RC_PLANNER_AUDIT", "1")
    wb = [P("washer_m33", 0.70, -0.15, pose="flat"), P("bolt_m30x100", 0.85, -0.25)]
    for instr in (
        "Insert the bolt into the hole through a washer.",
        "Put the bolt into its hole through the washer.",
    ):
        p = PL.plan(instr, wb, SEATS)
        assert [(g.part, g.dest) for g in p.goals] == [(0, "over:bore_m30"), (1, "through:bore_m30:0")], instr
        assert not any(n.startswith("no ") for n in p.notes), (instr, p.notes)


# ------------------------------------------------------------------ stack-15 SUB18 defaults preserved when AUDIT=0
def test_stack15_sub18_defaults_preserved_when_audit_off(monkeypatch):
    """RC_PLANNER_AUDIT=0 must preserve stack-15's default-on SUB18 fixes (#5, #9, #20, #22)."""
    monkeypatch.setenv("RC_PLANNER_AUDIT", "0")
    for k in ("RC_BOLT_LENGTH", "RC_PLAN_LOCATIVE", "RC_PLANNER_WASHER_BORE", "RC_BOLT_ON_WASHER"):
        monkeypatch.delenv(k, raising=False)
    # #22 bolt length
    assert _goals("Put the 50 mm bolt into its hole.", THREE_BOLTS_NUT) == [(0, "bore_m16")]
    # #20 locative + nut hole
    assert _goals("Put the nut next to the tray into its pocket.", TWO_BOLTS_NUT) == [(2, "hex_m30")]
    assert _goals("Put the nut in its hole.", TWO_BOLTS_NUT) == [(2, "hex_m30")]
    # #9 unsized washer over hole
    assert _goals("Put the washer over the hole, then insert the M24 bolt through it.", WASHER_2BOLTS) == [
        (0, "over:bore_m24"), (1, "through:bore_m24:0"),
    ]
    # #5 bolt on washer
    assert _goals("Put the washer over the M24 hole, then put the M24 bolt on top of the washer.", WASHER_2BOLTS) == [
        (0, "over:bore_m24"), (1, "through:bore_m24:0"),
    ]


# ------------------------------------------------------------------ Offline gate: 100% identity on all 61 paraphrases
def test_offline_gate_paraphrase_61_identical(monkeypatch):
    from test_planner_paraphrase import CASES, SEATS as P_SEATS

    for instr, parts, _want in CASES:
        monkeypatch.setenv("RC_PLANNER_AUDIT", "0")
        p0 = PL.plan(instr, parts, P_SEATS)
        monkeypatch.setenv("RC_PLANNER_AUDIT", "1")
        p1 = PL.plan(instr, parts, P_SEATS)
        assert [(g.part, g.dest, g.pose) for g in p0.goals] == [(g.part, g.dest, g.pose) for g in p1.goals], instr
        assert bool(p0.ordered) == bool(p1.ordered), instr
