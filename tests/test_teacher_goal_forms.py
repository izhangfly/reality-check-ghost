"""Goal forms no skill can do (nut onto a bolt, 'next to', an unknown seat) are skipped before any part is touched
(TeacherConfig.skip_unsupported_goals), instead of raising in _place() mid-carry or KeyError in order_goals. No engine."""
import types

import numpy as np

from rc.oracle.fastener_state import HOLE, POCKET, TRAY, GoalState
from rc.oracle.fastener_teacher import Teacher, TeacherConfig


def _teacher(flag: bool = True):
    t = Teacher.__new__(Teacher)            # bookkeeping only: no robot, no source
    t.cfg = TeacherConfig(skip_unsupported_goals=flag)
    part = lambda shape: types.SimpleNamespace(shape=shape)  # noqa: E731
    seat = lambda kind: types.SimpleNamespace(kind=kind)     # noqa: E731
    t.s = types.SimpleNamespace(
        parts={"n": part("nut"), "b": part("bolt"), "w": part("washer")},
        seats={"tray": seat(TRAY), "bore_m24": seat(HOLE), "hex_m24": seat(POCKET)}, ordered=False,
        goals=[])
    t.trace = types.SimpleNamespace(events=[])
    t.step = 0
    return t


def test_supported_forms():
    t = _teacher()
    for g in (GoalState("n", "tray"), GoalState("b", "bore_m24"), GoalState("w", "bore_m24"),
              GoalState("n", "hex_m24"), GoalState("b", "bore_m24", on="w"), GoalState("w", "", on="b")):
        assert t.goal_supported(g) == "", g


def test_unsupported_forms():
    t = _teacher()
    for g in (GoalState("n", "", on="b"), GoalState("n", "next_to"), GoalState("b", "hex_m24"),
              GoalState("n", "bore_m24"), GoalState("x", "tray"), GoalState("w", "tray", on="b")):
        assert t.goal_supported(g) != "", g


def test_do_goal_skips_without_motion():
    t = _teacher()
    acts = list(t.do_goal(GoalState("n", "", on="b")))
    assert acts == [] and "goal skipped" in t.trace.events[0]
    list(t.do_goal(GoalState("n", "", on="b")))
    assert len(t.trace.events) == 1          # logged once


def test_order_goals_unknown_seat():
    t = _teacher()
    t.s.goals = [GoalState("n", "next_to"), GoalState("b", "bore_m24")]
    assert [g.part for g in t.order_goals()] == ["b", "n"]
