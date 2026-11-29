"""RC_BOLT_FIRST_PRESS (default off). Unordered plans already put a hole before a pocket.
The flag pulls a bolt that goes through a washer ahead of a later pocket, and the head press
runs only while some other goal is still open. No engine."""
from __future__ import annotations

import types

from rc.oracle.fastener_state import HOLE, POCKET, TRAY
from rc.oracle.fastener_teacher import Teacher, TeacherConfig


def _goal(part, seat, on=""):
    return types.SimpleNamespace(part=part, seat=seat, on=on)


def _teacher(goals, seats, *, ordered=False):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig()
    t.s = types.SimpleNamespace(goals=goals, ordered=ordered, seats=seats, extra={})
    t.src = types.SimpleNamespace(inhand_reliable=False)
    t.step = 100
    return t


def _seats():
    return {
        "bore": types.SimpleNamespace(kind=HOLE),
        "hex": types.SimpleNamespace(kind=POCKET),
        "tray": types.SimpleNamespace(kind=TRAY),
    }


def test_flag_off_keeps_through_bolt_last(monkeypatch):
    monkeypatch.delenv("RC_BOLT_FIRST_PRESS", raising=False)
    washer, nut, bolt = _goal("w", "bore"), _goal("n", "hex"), _goal("b", "bore", on="w")
    t = _teacher([washer, nut, bolt], _seats())
    assert [g.part for g in t.order_goals()] == ["w", "n", "b"]


def test_flag_on_puts_through_bolt_before_the_nut(monkeypatch):
    monkeypatch.setenv("RC_BOLT_FIRST_PRESS", "1")
    washer, nut, bolt = _goal("w", "bore"), _goal("n", "hex"), _goal("b", "bore", on="w")
    t = _teacher([nut, bolt, washer], _seats())
    assert [g.part for g in t.order_goals()] == ["w", "b", "n"]


def test_unordered_bolt_already_before_nut(monkeypatch):
    monkeypatch.delenv("RC_BOLT_FIRST_PRESS", raising=False)
    bolt, nut = _goal("b", "bore"), _goal("n", "hex")
    t = _teacher([nut, bolt], _seats())
    assert [g.part for g in t.order_goals()] == ["b", "n"]
    monkeypatch.setenv("RC_BOLT_FIRST_PRESS", "1")
    assert [g.part for g in t.order_goals()] == ["b", "n"]


def test_ordered_plan_is_not_reordered(monkeypatch):
    monkeypatch.setenv("RC_BOLT_FIRST_PRESS", "1")
    nut, bolt = _goal("n", "hex"), _goal("b", "bore")
    t = _teacher([nut, bolt], _seats(), ordered=True)
    assert [g.part for g in t.order_goals()] == ["n", "b"]


def test_press_only_while_another_goal_is_open(monkeypatch):
    monkeypatch.setenv("RC_BOLT_FIRST_PRESS", "1")
    bolt, nut = _goal("b", "bore"), _goal("n", "hex")
    t = _teacher([bolt, nut], _seats())
    t._goal_done = lambda g: g.part != "n"
    assert t._bolt_first_press()
    assert t._bolt_press_open("b", "", 0.002)
    t._goal_done = lambda g: True
    assert not t._bolt_press_open("b", "", 0.002)          # last open goal: the latch would eat the press
    assert not t._bolt_press_open("b", "", 0.0)            # head on the flat face
    t.step = t.cfg.press_chamfer_max_step + 1
    t._goal_done = lambda g: False
    assert not t._bolt_press_open("b", "", 0.002)
    monkeypatch.delenv("RC_BOLT_FIRST_PRESS", raising=False)
    assert not t._bolt_first_press()
