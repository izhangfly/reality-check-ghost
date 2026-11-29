"""`tray_spread` (RC_TRAY_SPREAD): tray goals get their own slot along the tray instead of all landing on its centre."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from rc.oracle.fastener_state import KIT, TRAY, GoalState, SeatState
from rc.oracle.fastener_teacher import Teacher, TeacherConfig, Trace


def _teacher(goals, parts, spread=True, half=(0.06, 0.11), yaw=0.0):
    tray = SeatState("tray", TRAY, np.array([0.5, -0.2]), 0.03, 0.005, yaw, half=half)
    hole = SeatState("hole_m16", "hole_vertical", np.array([0.6, 0.0]), 0.115, 0.06, yaw)
    s = SimpleNamespace(goals=goals, seats={"tray": tray, "hole_m16": hole},
                        parts={n: SimpleNamespace(kit=KIT[k]) for n, k in parts.items()})
    cfg = TeacherConfig()
    cfg.tray_spread = spread
    t = SimpleNamespace(cfg=cfg, s=s, alias={}, trace=Trace(), step=0)
    return t, tray


def test_default_is_off(monkeypatch):
    monkeypatch.delenv("RC_TRAY_SPREAD", raising=False)
    assert TeacherConfig().tray_spread is True      # stack-18: default on
    monkeypatch.setenv("RC_TRAY_SPREAD", "0")
    assert TeacherConfig().tray_spread is False


def test_off_and_single_goal_stay_at_the_centre():
    parts = {"a": "nut_m16", "b": "nut_m20"}
    goals = [GoalState("a", "tray"), GoalState("b", "tray")]
    t, tray = _teacher(goals, parts, spread=False)
    assert np.array_equal(Teacher.tray_slot_xy(t, "a", tray), tray.xy)
    t, tray = _teacher(goals[:1] + [GoalState("b", "hole_m16")], parts)
    assert np.array_equal(Teacher.tray_slot_xy(t, "a", tray), tray.xy)
    assert not t.trace.events


def test_two_parts_get_opposite_slots_along_the_tray_y():
    parts = {"a": "nut_m16", "b": "nut_m20"}
    t, tray = _teacher([GoalState("a", "tray"), GoalState("b", "tray")], parts, yaw=math.radians(30))
    la, lb = (tray.local(Teacher.tray_slot_xy(t, n, tray)) for n in "ab")
    assert abs(la[0]) < 1e-9 and abs(lb[0]) < 1e-9
    assert math.isclose(la[1], -0.8 * 0.055) and math.isclose(lb[1], 0.8 * 0.055)
    assert len(t.trace.events) == 2


def test_slot_is_the_goal_index_not_the_call_order():
    parts = {"a": "nut_m16", "b": "nut_m20", "c": "nut_m12"}
    t, tray = _teacher([GoalState(n, "tray") for n in "abc"], parts)
    ys = [tray.local(Teacher.tray_slot_xy(t, n, tray))[1] for n in "cab"]
    assert ys[0] > 0 and ys[1] < 0 and abs(ys[2]) < 1e-9


def test_a_long_part_is_clamped_inside_the_walls():
    parts = {"a": "bolt_m30x100", "b": "nut_m16"}
    t, tray = _teacher([GoalState("a", "tray"), GoalState("b", "tray")], parts, half=(0.06, 0.08))
    k = KIT["bolt_m30x100"]
    room = max(0.0, 0.08 - 0.5 * (k.length + k.head_height) - 0.004)
    assert abs(tray.local(Teacher.tray_slot_xy(t, "a", tray))[1]) <= room + 1e-9
    # standing, the same bolt only needs its head width
    assert tray.local(Teacher.tray_slot_xy(t, "a", tray, "standing"))[1] < -room - 1e-6


def test_aliased_part_keeps_its_goal_slot():
    parts = {"a": "nut_m16", "b": "nut_m20", "b2": "nut_m20"}
    t, tray = _teacher([GoalState("a", "tray"), GoalState("b", "tray")], parts)
    t.alias = {"b": "b2"}
    assert tray.local(Teacher.tray_slot_xy(t, "b2", tray))[1] > 0
