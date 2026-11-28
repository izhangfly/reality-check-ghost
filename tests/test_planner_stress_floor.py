"""Planner regression guard on the stress set (tools/test_planner_stress.py). Pure Python, < 1 s."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from rc.planner.fastener_planner import plan  # noqa: E402
from test_planner_stress import DEFAULT_SET, judge  # noqa: E402


def _cases():
    return [json.loads(line) for line in Path(DEFAULT_SET).read_text().splitlines() if line.strip()]


def test_pack_phrasings_all_right():
    """Every phrasing of the hidden-like train pack and the stand-in pack (organiser register)."""
    bad = [c["id"] for c in _cases() if c["source"].startswith("pack:") and not judge(c, plan)[0]]
    assert not bad, bad[:10]


def test_stress_floor():
    cases = _cases()
    ok = sum(judge(c, plan)[0] for c in cases)
    assert ok / len(cases) >= 0.98, f"{ok}/{len(cases)}"


def _p(kit, x, y, pose="lying"):
    return {"kit": kit, "shape": kit.split("_")[0], "pos": (x, y, 0.01), "material": None, "confidence": 0.9,
            "pose": pose}


SEATS = {"tray": (0.594, 0.0825, 0.022), "bore_m16": (0.5975, 0.0018, 0.115), "bore_m24": (0.68, 0.0018, 0.115),
         "bore_m30": (0.5115, 0.0018, 0.115), "hex_m24": (0.5115, -0.068, 0.115), "hex_m30": (0.6715, -0.068, 0.115),
         "hex_m36": (0.589, -0.068, 0.115)}


def test_though_is_not_through():
    """Review on #40: the typo fixer must not turn 'though' into 'through' (a false bolt-through-washer stack)."""
    from rc.planner.fastener_planner import _normalize
    for w in ("though", "although", "thought", "tough"):
        assert w in _normalize(f"Insert the bolt even {w} the washer is near.").split()
    parts = [_p("bolt_m30x100", 0.7, -0.2), _p("washer_m33", 0.85, -0.3)]
    p = plan("Insert the bolt into its hole, even though the washer is upside down.", parts, SEATS)
    assert [(g.part, g.dest) for g in p.goals] == [(0, "bore_m30")]


def _goals(text, parts):
    return [(g.part, g.dest) for g in plan(text, parts, SEATS).goals]


def test_clutter_does_not_shift_size_rank():
    """Review on #40 (a): M12/M16 clutter nuts must not make the M24 'the middle-sized nut'."""
    parts = [_p("nut_m12", 0.9, -0.4), _p("nut_m16", 0.95, -0.3), _p("nut_m24", 0.7, -0.2), _p("nut_m30", 0.8, -0.25),
             _p("nut_m36", 0.6, -0.3)]
    assert _goals("Put the middle-sized nut in its hex pocket.", parts) == [(3, "hex_m30")]


def test_subordinate_clause_gets_no_goal():
    """Review on #40 (b): 'Even though the nut is on its edge, ...' describes; it must not get a shared pocket goal."""
    parts = [_p("nut_m30", 0.7, -0.2, "on_edge"), _p("nut_m24", 0.85, -0.3)]
    assert _goals("Even though the nut is on its edge, seat the M30 nut in its hex pocket.", parts) == [(0, "hex_m30")]


def test_hole_named_by_its_diameter():
    """v4 stand-ins: bores are 20 / 28 / 35 mm wide (engine seat table), so 'the 28 mm hole' is bore_m24."""
    w = [_p("washer_m33", 0.7, -0.2)]
    assert _goals("Lay the 33 mm washer flat over the 28 mm hole.", w) == [(0, "over:bore_m24")]
    assert _goals("Place the M33 washer over the 20 mm hole.", w) == [(0, "over:bore_m16")]
    assert _goals("Place the M33 washer over the 35 mm hole.", w) == [(0, "over:bore_m30")]
    assert _goals("Place the M33 washer over the M24 hole.", w) == [(0, "over:bore_m24")]


def test_position_ref_on_a_small_part():
    """'the nut nearer the tray' ranks every nut by distance, small ones included (v4_44)."""
    parts = [_p("nut_m16", 0.62, -0.05), _p("nut_m36", 0.9, -0.4)]
    assert _goals("First set the nut nearer the tray down in the tray, then seat the 36 mm nut in its hex pocket.",
                  parts) == [(0, "tray"), (1, "hex_m36")]


def test_v4_standins_floor():
    """Tejas's v4 stand-ins (tools/gen_standins.py seeds 0-13 + the committed pack), every phrasing x 2 scenes."""
    from test_planner_stress import load_cases
    cases = load_cases(ROOT / "configs" / "planner_stress" / "v4_standins.jsonl.gz")
    ok = sum(judge(c, plan)[0] for c in cases)
    assert ok / len(cases) >= 0.99, f"{ok}/{len(cases)}"


def test_bolt_in_a_seat_reference_is_not_moved():
    """Gap audit (brief E): a bolt named only inside a seat reference ('the hole that matches the larger bolt') sizes
    the seat and is what 'that bolt' refers to; only the subject of the 'through' clause gets a through-goal."""
    parts = [_p("washer_m33", 0.7, -0.2), _p("bolt_m24x70", 0.85, -0.3), _p("bolt_m30x100", 0.6, -0.35)]
    want_large = [(0, "over:bore_m30"), (2, "through:bore_m30:0")]
    assert _goals("Lay the washer over the hole that matches the larger bolt, then put that bolt through it.",
                  parts) == want_large
    assert _goals("Place the washer flat over the hole that matches the larger bolt and push that bolt through the "
                  "washer into the hole.", parts) == want_large
    assert _goals("Lay the washer over the hole that fits the smaller bolt, then insert that bolt through it.",
                  parts) == [(0, "over:bore_m24"), (1, "through:bore_m24:0")]
    assert _goals("Put the M24 bolt in the hole that fits the larger bolt.", parts) == [(1, "bore_m30")]


def test_while_you_is_the_task_not_an_aside():
    """'while you put the bolt ...' instructs; only a descriptive 'while/though ... ,' clause is an aside."""
    parts = [_p("bolt_m16x50", 0.64, -0.29), _p("bolt_m24x70", 0.64, -0.48), _p("nut_m30", 0.8, -0.21),
             _p("washer_m12", 0.9, -0.4)]
    assert _goals("Avoid knocking the M24 bolt over while you put the M16 bolt into its hole.", parts) == [(0, "bore_m16")]
    assert _goals("Avoid touching the washers while you seat the nut in its hex pocket.", parts) == [(2, "hex_m30")]
    assert _goals("Seat the nut in its hex pocket while avoiding the M24 bolt.", parts) == [(2, "hex_m30")]
    assert _goals("While the nut is on its edge, seat the nut in its hex pocket.", parts) == [(2, "hex_m30")]


def test_g2_stress_repros():
    """Tejas's G2 stress search (truth-planner, board 17:47): (a) washer over an mm-named hole, (b) 'of middle
    length', (c) 'the smallest nut' in its own pocket with an M12 clutter nut present, (d) washer position refs."""
    w = [_p("washer_m33", 0.7, -0.2)]
    assert _goals("Put the M33 washer flat on top of the 20 mm hole.", w) == [(0, "over:bore_m16")]
    b = [_p("bolt_m16x50", 0.64, -0.3), _p("bolt_m24x70", 0.8, -0.25), _p("bolt_m30x100", 0.7, -0.45)]
    assert _goals("Insert the bolt of middle length into its hole.", b) == [(1, "bore_m24")]
    n = [_p("nut_m24", 0.74, -0.34), _p("nut_m30", 0.77, -0.26), _p("nut_m36", 0.86, -0.25), _p("nut_m12", 0.48, -0.19)]
    got = _goals("Put the smallest nut in the hex pocket that matches its size, then place the M30 nut flat in the hex "
                 "pocket that fits it, then seat the largest nut in the hex pocket that matches its size.", n)
    assert sorted(got) == [(0, "hex_m24"), (1, "hex_m30"), (2, "hex_m36")]
    ws = [_p("washer_m33", 0.45, -0.15), _p("washer_m20", 0.9, -0.4)]     # the M33 is nearer the robot and the tray
    assert _goals("Put the washer closest to the robot in the tray.", ws) == [(0, "tray")]
    assert _goals("Move the washer nearer the tray to the tray.", ws) == [(0, "tray")]


def test_duplicate_detection_is_planned_once():
    """One nut perceived twice (same kit 1 cm apart, the copy less confident) gets one goal, never two."""
    n = [_p("nut_m24", 0.64, -0.29), _p("nut_m36", 0.80, -0.21), dict(_p("nut_m36", 0.81, -0.215), confidence=0.45)]
    assert sorted(_goals("Put all the nuts in the tray.", n)) == [(0, "tray"), (1, "tray")]
    assert sorted(_goals("Seat the M36 nut in its hex pocket and put the other nut in the tray.", n)) == \
        [(0, "tray"), (1, "hex_m36")]
    far = [_p("nut_m36", 0.6, -0.2), _p("nut_m36", 0.8, -0.35)]             # two real M36 nuts: both stay
    assert len(_goals("Put both nuts in the tray.", far)) == 2


def test_order_cues():
    """Audit #8: 'afterward', 'subsequently', 'begin/start by/with' make the plan ordered; 'in order to' and
    'the second bolt' do not."""
    parts = [_p("bolt_m24x70", 0.64, -0.29), _p("nut_m30", 0.8, -0.21), _p("bolt_m16x50", 0.64, -0.46)]
    for text in ("Put the M24 bolt in the tray. Afterward, seat the nut in its hex pocket.",
                 "Put the M24 bolt in the tray, and subsequently seat the nut in its hex pocket.",
                 "Begin by putting the M24 bolt in the tray; seat the nut in its hex pocket.",
                 "Start with putting the M24 bolt in the tray, and seat the nut in its hex pocket."):
        p = plan(text, parts, SEATS)
        assert p.ordered and [(g.part, g.dest) for g in p.goals] == [(0, "tray"), (1, "hex_m30")], text
    for text in ("Put the M24 bolt in the tray in order to clear the table, and seat the nut in its hex pocket.",
                 "Put the second bolt in the tray and seat the nut in its hex pocket."):
        assert not plan(text, parts, SEATS).ordered, text
