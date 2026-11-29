"""Audit #3 (teacher flag replan_unordered, default off): an unordered plan with a mention the step-0 look found no
part for was never re-planned (the re-plan ran only for ordered plans). No engine: a Teacher built via __new__."""
from __future__ import annotations

import types

from rc.oracle.fastener_teacher import Teacher, TeacherConfig


def _teacher(ordered=False, missing=1, **cfg):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(**cfg)
    t.trace = types.SimpleNamespace(events=[])
    t.step, t.held = 50, None
    t.want_kit = {"b": "bolt_m16x50"}
    g_bolt = types.SimpleNamespace(part="b", seat="bore_m16", on="")
    g_nut = types.SimpleNamespace(part="n", seat="hex_m24", on="")
    parts = {"b": types.SimpleNamespace(kit_id="bolt_m16x50"), "n": types.SimpleNamespace(kit_id="nut_m24")}
    t.s = types.SimpleNamespace(goals=[g_bolt], ordered=ordered, parts=parts, extra={"plan_missing": missing})
    hints = []

    def hint(ev, part, step):
        hints.append((ev, step))
        if ev == "replan":          # the source sees the nut now and plans it
            t.s = types.SimpleNamespace(goals=[g_bolt, g_nut], ordered=ordered, parts=parts, extra={"plan_missing": 0})

    t.src = types.SimpleNamespace(hint=hint)
    t.out_of_time = lambda: False

    def hold(n, grip=None):
        for _ in range(n):
            t.step += 1
            yield (None, 1.0)
    t.hold = hold
    return t, hints, g_bolt


def test_flag_default_off():
    c = TeacherConfig()
    assert c.replan_unordered is False and c.replan_unordered_max == 3


def test_unordered_replan_adds_the_missed_goal():
    t, hints, g_bolt = _teacher(replan_unordered=True)
    goals = [g_bolt]
    steps = list(t._replan_unordered(goals))
    assert hints == [("replan", 50)] and len(steps) == 3
    assert [g.part for g in goals] == ["b", "n"] and t.want_kit["n"] == "nut_m24"
    assert list(t._replan_unordered(goals)) == []       # nothing missing any more: no more hints
    assert len(hints) == 1


def test_capped_and_ordered_and_held_skip():
    t, hints, g_bolt = _teacher(replan_unordered=True, replan_unordered_max=0)
    assert list(t._replan_unordered([g_bolt])) == [] and not hints
    t, hints, g_bolt = _teacher(ordered=True, replan_unordered=True)
    assert list(t._replan_unordered([g_bolt])) == [] and not hints      # ordered plans keep ordered_look_first
    t, hints, g_bolt = _teacher(replan_unordered=True)
    t.held = "b"
    assert list(t._replan_unordered([g_bolt])) == [] and not hints
