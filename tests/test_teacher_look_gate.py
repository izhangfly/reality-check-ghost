"""look_gate (RC_LOOK_GATE, default off): the grasp-hover look ends once the first wrist look has landed and moved
the part less than look_gate_m; a larger shift, or no look landing, keeps the full look."""
from __future__ import annotations

import inspect

from rc.oracle import fastener_teacher as ft


def test_default_off():
    c = ft.TeacherConfig()
    assert c.look_gate is False
    assert abs(c.look_gate_m - 0.0055) < 1e-9 and c.look_gate_min == 3


def test_waits_until_a_look_lands():
    for k in range(1, 13):
        assert ft.look_gate_verdict(0.0, k, 0.0055, 3) == "wait"


def test_small_shift_ends_the_look_after_the_minimum_hold():
    assert ft.look_gate_verdict(0.002, 1, 0.0055, 3) == "wait"
    assert ft.look_gate_verdict(0.002, 3, 0.0055, 3) == "end"
    assert ft.look_gate_verdict(0.0054, 5, 0.0055, 3) == "end"


def test_large_shift_keeps_the_full_look():
    assert ft.look_gate_verdict(0.0055, 1, 0.0055, 3) == "full"
    assert ft.look_gate_verdict(0.02, 6, 0.0055, 3) == "full"
    assert ft.look_gate_verdict(float("inf"), 2, 0.0055, 3) == "full"


def test_gate_only_on_a_first_unsuspected_camera_attempt():
    src = inspect.getsource(ft)
    i = src.index("gate = cfg.look_gate and")
    cond = src[i:i + 260]
    assert "not self.inhand_reliable" in cond and "attempts.get(name, 0) <= 1" in cond and "self.suspect" in cond
    assert "not short" in cond          # hover_look_n keeps precedence
