"""wrist3_short and relook_no_home (both default off).

wrist3_short picks the symmetry heading (180 deg bolt, 60 deg hex) that moves wrist joint 3 the least, unless
that heading sits inside ~0.6 rad of a joint limit. relook_no_home looks from 19 cm above the part instead of
returning to the start pose.
"""
from __future__ import annotations

import math

import numpy as np

from rc.oracle import fastener_teacher as ft


def test_both_flags_default_off():
    c = ft.TeacherConfig()
    assert c.wrist3_short is False
    assert c.relook_no_home is False
    assert c.wrist3_margin == 0.6
    assert c.relook_no_home_h == 0.19


class _Arm:
    lo = np.full(6, -6.0)
    hi = np.full(6, 6.0)

    def __init__(self, q5):
        self._q5 = q5

    def solve(self, q0, p, R, iters=100):
        y = np.asarray(R, float)[:, 1]
        yaw = math.atan2(float(y[1]), float(y[0]))
        q = np.zeros(6)
        q[5] = self._q5(yaw)
        return q, True


def _teacher(flag: bool, q5, q_now: float = 0.0):
    t = object.__new__(ft.Teacher)
    t.cfg = ft.TeacherConfig(wrist3_short=flag)
    t.q = np.zeros(6)
    t.q[5] = q_now
    t.phase = "approach:bolt"
    t._td_cache = {}
    t.arm = _Arm(q5)
    rn = ft.frame(z=ft.DOWN, y=np.array([1.0, 0.0, 0.0]))
    t.site_cmd = lambda: (np.zeros(3), rn)
    return t


def _closing_yaw(R) -> float:
    y = np.asarray(R, float)[:, 1]
    return math.atan2(float(y[1]), float(y[0]))


def test_wrist3_short_picks_the_smaller_turn_when_both_are_clear():
    """Cartesian-nearest heading needs 2.8 rad of wrist 3; the 180 deg opposite needs 0.15. Both clear the margin."""
    def q5(yaw):
        return 2.8 if abs(yaw) < 0.5 or abs(abs(yaw) - 2 * math.pi) < 0.5 else 0.15

    off = _teacher(False, q5)._topdown_R(np.array([1.0, 0.0, 0.0]))
    on = _teacher(True, q5)._topdown_R(np.array([1.0, 0.0, 0.0]))
    assert abs(_closing_yaw(off)) < 0.2
    assert abs(abs(_closing_yaw(on)) - math.pi) < 0.2


def test_wrist3_short_keeps_a_margin_to_the_limit():
    """The short turn finishes 0.1 rad from the +6 limit, so the long clear turn is used."""
    def q5(yaw):
        return 1.2 if abs(yaw) < 0.5 else 5.9

    on = _teacher(True, q5, q_now=5.4)._topdown_R(np.array([1.0, 0.0, 0.0]))
    assert abs(_closing_yaw(on)) < 0.2


def test_wrist3_choice_is_stable_for_the_phase():
    t = _teacher(True, lambda yaw: 0.15 if abs(abs(yaw) - math.pi) < 0.5 else 2.8)
    closing = np.array([1.0, 0.0, 0.0])
    a = t._topdown_R(closing)
    b = t._topdown_R(closing)
    assert np.allclose(a, b)


def test_place_yaw_uses_the_60_deg_hex_with_the_least_wrist3():
    t = object.__new__(ft.Teacher)
    t.cfg = ft.TeacherConfig(wrist3_short=True)
    t.q = np.zeros(6)
    t.arm = _Arm(lambda yaw: 0.1 if abs(abs(yaw) - 2 * math.pi / 3) < 0.15 else 2.4)
    t.T_sp = (np.zeros(3), np.eye(3))
    # site y is not the part x; key the stub off the part-x yaw via a wrapper
    def solve(q0, p, R, iters=80):
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        q = np.zeros(6)
        q[5] = 0.1 if abs(abs(yaw) - 2 * math.pi / 3) < 0.15 else 2.4
        return q, True
    t.arm.solve = solve
    got = t._yaw_least_wrist3(0.0, np.zeros(3), False, math.pi / 3)
    err = abs((got - 2 * math.pi / 3 + math.pi) % (2 * math.pi) - math.pi)
    assert err < 1e-6


def test_relook_no_home_does_not_return_to_the_start_pose():
    t = object.__new__(ft.Teacher)
    t.cfg = ft.TeacherConfig(relook_no_home=True)
    seen = {}

    def above(name, height):
        seen["name"] = name
        seen["h"] = height
        return iter(())

    t._relook_above = above
    assert list(ft.Teacher.rescan(t, "bolt")) == []
    assert seen == {"name": "bolt", "h": 0.19}
    src = ft.Teacher.rescan.__doc__ or ""
    assert "start pose" in src
