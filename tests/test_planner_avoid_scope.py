"""Decoy tails ('ignore ...', 'do not move ...', 'leave ... alone') must not swallow the task that follows them.

Regression hunt sub2 -> sub3: an unbounded tail marked every part after it as a decoy, the plan came out empty and
the arm idled for the whole repetition (an exact 0)."""
import pytest

from rc.planner import fastener_planner as fp

PARTS = [{"kit": "bolt_m16x50", "shape": "bolt", "pos": (0.70, -0.20, 0.0), "pose": "lying"},
         {"kit": "nut_m24", "shape": "nut", "pos": (0.75, -0.30, 0.0)},
         {"kit": "washer_m16", "shape": "washer", "pos": (0.80, -0.25, 0.0)},
         {"kit": "bolt_m30x100", "shape": "bolt", "pos": (0.85, -0.10, 0.0), "pose": "lying"}]
SEATS = {"bore_m16": (0.5, 0.0, 0.1), "bore_m24": (0.5, 0.05, 0.1), "bore_m30": (0.5, 0.1, 0.1),
         "hex_m24": (0.55, 0.0, 0.1), "hex_m30": (0.55, 0.05, 0.1), "tray": (0.6, 0.2, 0.05)}


def goals(text, **kw):
    return [(g.part, g.dest) for g in fp.plan(text, PARTS, SEATS, **kw).goals]


@pytest.mark.parametrize("text, want", [
    ("Ignore the clutter and put the M16 bolt into its hole.", [(0, "bore_m16")]),
    ("Put the M16 bolt in the tray, except the M30 bolt.", [(0, "tray")]),
    ("Do not touch the nut and put the M16 bolt in the tray.", [(0, "tray")]),
    ("Leave the washer on the right in the tray, and leave the nut untouched.", None),
])
def test_tail_does_not_swallow_task(text, want):
    got = goals(text)
    assert got, f"empty plan for {text!r}"
    if want is not None:
        assert got == want
    if "except" in text:
        assert all(p != 3 for p, _ in got)
    if "nut untouched" in text:
        assert all(p != 1 for p, _ in got)


@pytest.mark.parametrize("text, decoy", [
    ("Insert the M16 bolt into its hole. Keep the M30 bolt on the table.", 3),
    ("Put the M16 bolt in its hole but not the M30 bolt.", 3),
    ("Put the M16 bolt in its hole. The nut is not needed.", 1),
    ("Leave the nut alone and put the M16 bolt in the tray.", 1),
    ("Avoid the M30 bolt; insert the M16 bolt into its hole.", 3),
])
def test_decoys_still_excluded(text, decoy):
    got = goals(text)
    assert got and all(p != decoy for p, _ in got), got


def test_flags_off_reproduce_old_behaviour(monkeypatch):
    monkeypatch.setattr(fp, "AVOID_CLAUSE_BOUND", False)
    monkeypatch.setattr(fp, "EMPTY_PLAN_FALLBACK", False)
    assert goals("Ignore the clutter and put the M16 bolt into its hole.") == []


def test_empty_plan_fallback_alone(monkeypatch):
    monkeypatch.setattr(fp, "AVOID_CLAUSE_BOUND", False)
    assert goals("Ignore the clutter and put the M16 bolt into its hole.") == [(0, "bore_m16")]
