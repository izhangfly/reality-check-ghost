"""Goal-view cross-check (submission/teacher/ghost/goal_views.py): the pure rules, no engine, no images."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission" / "teacher"))

from ghost import fastener_state as FS  # noqa: E402
from ghost import goal_views as GV  # noqa: E402


def _part(name, kit, x):
    return FS.PartState(name, kit, np.array([x, 0.0, 0.01]), np.eye(3), FS.FLAT, 0.9, 0, "")


def _gv(moved=(), still=(), filled=(), empty=()):
    parts = {n: {"moved": n in moved, "changed": n in moved, "still": n in still, "views": {}} for n in (*moved, *still)}
    seats = {s: {"filled": s in filled, "empty": s in empty, "views": {}} for s in (*filled, *empty)}
    return {"parts": parts, "seats": seats, "occupant": {}}


def test_swap_decoy_and_fix_size():
    # the plan took the unmoved M24 nut (a decoy read as M30); the goal views show p1 moving and hex_m30 filled
    parts = {"p0": _part("p0", "nut_m30", 0.0), "p1": _part("p1", "nut_m24", 0.1)}
    goals = [FS.GoalState("p0", "hex_m30")]
    gv = _gv(moved=("p1",), still=("p0",), filled=("hex_m30",), empty=("hex_m24", "hex_m36"))
    out, kits, notes = GV.cross_check(goals, False, parts, {}, gv, FS)
    assert [(g.part, g.seat) for g in out] == [("p1", "hex_m30")]
    assert kits == {"p1": "nut_m30"}
    assert len(notes) == 2


def test_no_change_without_evidence():
    parts = {"p0": _part("p0", "nut_m30", 0.0), "p1": _part("p1", "nut_m24", 0.1)}
    goals = [FS.GoalState("p0", "hex_m30")]
    out, kits, notes = GV.cross_check(goals, False, parts, {}, _gv(), FS)      # no readings at all
    assert [(g.part, g.seat) for g in out] == [("p0", "hex_m30")] and not kits and not notes
    # ambiguous: two moved nuts of other sizes and no size fit -> keep the plan
    parts["p2"] = _part("p2", "nut_m36", 0.2)
    out, _, _ = GV.cross_check(goals, False, parts, {}, _gv(moved=("p1", "p2"), still=("p0",)), FS)
    assert out[0].part == "p0"


def test_unmoved_part_keeps_its_size():
    # the goal part was never detected: the planned decoy stays (no candidate) and must not be resized to the seat
    parts = {"p0": _part("p0", "nut_m24", 0.0)}
    out, kits, _ = GV.cross_check([FS.GoalState("p0", "hex_m36")], False, parts, {},
                                  _gv(still=("p0",), filled=("hex_m36",)), FS)
    assert out[0].part == "p0" and not kits


def test_seat_retarget_and_fallback():
    parts = {"p0": _part("p0", "bolt_m24x70", 0.0), "p1": _part("p1", "washer_m33", 0.1)}
    gv = _gv(moved=("p0",), filled=("bore_m30",), empty=("bore_m24", "bore_m16"))
    out, kits, _ = GV.cross_check([FS.GoalState("p0", "bore_m24")], False, parts, {}, gv, FS)
    assert [(g.part, g.seat) for g in out] == [("p0", "bore_m30")] and not kits   # a bolt is never upsized
    # no goals from the planner: filled seat <- moved part of that shape, other moved parts -> tray
    gv = _gv(moved=("p0", "p1"), filled=("bore_m24",))
    out, kits, _ = GV.cross_check([], False, parts, {}, gv, FS)
    assert {(g.part, g.seat) for g in out} == {("p0", "bore_m24"), ("p1", "tray")} and not kits


def test_moved_reading():
    assert GV._moved({"left": {"frac": 0.5}, "right": {"frac": 0.0}}) == (False, False)   # lone side-view change
    assert GV._moved({"left": {"frac": 0.5}, "right": {"frac": 0.2}}) == (True, False)
    assert GV._moved({"right": {"frac": 0.0}, "wrist": {"frac": 0.6}, "left": {"frac": 0.0}}) == (True, False)  # wrist
    assert GV._moved({"right": {"frac": 0.4}, "wrist": {"frac": 0.6}}) == (True, False)
    assert GV._moved({"left": {"frac": 0.01}, "right": {"frac": 0.0}}) == (False, True)


def test_seat_size_alone_does_not_upsize_a_bolt():
    # "Stand the bigger bolt in the M30 hole" with an M24 bolt: the plan is right, the seat's size is not the part's
    parts = {"p0": _part("p0", "bolt_m24x70", 0.0)}
    out, kits, notes = GV.cross_check([FS.GoalState("p0", "bore_m30")], False, parts, {},
                                      _gv(moved=("p0",), filled=("bore_m30",)), FS)
    assert [(g.part, g.seat) for g in out] == [("p0", "bore_m30")] and not kits and not notes


def test_seat_size_resizes_nuts_and_too_big_bolts():
    parts = {"p0": _part("p0", "nut_m30", 0.0), "p1": _part("p1", "bolt_m30x100", 0.1)}
    goals = [FS.GoalState("p0", "hex_m36"), FS.GoalState("p1", "bore_m24")]
    out, kits, _ = GV.cross_check(goals, False, parts, {}, _gv(moved=("p0", "p1"), filled=("hex_m36", "bore_m24")), FS)
    assert kits == {"p0": "nut_m36", "p1": "bolt_m24x70"}


def test_tray_swap_takes_the_planners_label():
    # "Stand the M16 bolt in the tray": the plan took the unmoved bolt read as M16; the moving one was read as M24
    parts = {"p3": _part("p3", "bolt_m16x50", 0.0), "p2": _part("p2", "bolt_m24x70", 0.1)}
    out, kits, _ = GV.cross_check([FS.GoalState("p3", "tray", pose="standing")], False, parts, {},
                                  _gv(moved=("p2",), still=("p3",)), FS)
    assert [(g.part, g.seat, g.pose) for g in out] == [("p2", "tray", "standing")] and kits == {"p2": "bolt_m16x50"}


def test_fallback_washer_over_a_filled_bore():
    parts = {"p0": _part("p0", "washer_m33", 0.0), "p1": _part("p1", "nut_m12", 0.1)}
    out, kits, _ = GV.cross_check([], False, parts, {}, _gv(moved=("p0",), still=("p1",), filled=("bore_m30",)), FS)
    assert [(g.part, g.seat) for g in out] == [("p0", "bore_m30")] and not kits
