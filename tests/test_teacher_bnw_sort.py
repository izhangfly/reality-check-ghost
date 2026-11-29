"""RC_HEAD_CARRY_SLOW (default off): a blocked carry of an M30 held by the head lays the bolt down
for a shank re-grasp, instead of the 0.24 m rise that swings it out of the fingers.
"""
import types

import numpy as np
import pytest

from rc.oracle.fastener_teacher import Dropped, Teacher, TeacherConfig, Trace


def _empty():
    def gen(*_a, **_k):
        if False:
            yield
    return gen


def _carry(length: float, grasp: str = "head"):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(safety=False)
    t.trace = Trace()
    t.step = 0
    t.grip = 0.0
    t.q = np.zeros(6)
    t.plan_q = None
    t.grasp_kind = grasp
    t.held = "p0"
    kit = types.SimpleNamespace(length=length, shape="bolt")
    t.s = types.SimpleNamespace(table_z=0.0, parts={"p0": types.SimpleNamespace(shape="bolt", kit=kit)})
    t.site_cmd = lambda: (np.array([0.4, 0.0, 0.32]), np.eye(3))
    t.site_for_part = lambda _p, _R: (np.array([0.7, 0.2, 0.15]), np.eye(3))
    t.fr = []

    def move_joint(_q, frac=0.6, grip=None):
        t.fr.append(frac)
        if False:
            yield

    t.move_joint = move_joint
    t.move = _empty()
    t.hold = _empty()
    t.measure_hold = lambda _n: None
    t.grasped = lambda _n: True
    t._small = lambda _n: False
    t._box_ok = lambda _q: True
    t.head_missed = set()
    t.laid = []

    def lay_down(name):
        t.laid.append(name)
        t.held = None
        if False:
            yield

    t.lay_down = lay_down

    class _Arm:
        def solve(self, _q, _p, _R, iters=150):
            return np.ones(6), True

    t.arm = _Arm()
    t.joint_path_clear = lambda a, _b, n=8: not np.allclose(a, t.q)
    return t


def test_head_carry_slow_off_keeps_full_speed(monkeypatch):
    monkeypatch.delenv("RC_HEAD_CARRY_SLOW", raising=False)
    t = _carry(0.100)
    list(t.carry_to(np.zeros(3), np.eye(3), np.eye(3), 0.04))
    assert t.fr[0] == 1.0


def test_head_carry_slow_on_lays_down_instead_of_swinging(monkeypatch):
    monkeypatch.setenv("RC_HEAD_CARRY_SLOW", "1")
    t = _carry(0.100)
    with pytest.raises(Dropped):
        list(t.carry_to(np.zeros(3), np.eye(3), np.eye(3), 0.04))
    assert t.laid == ["p0"] and "p0" in t.head_missed and t.fr == []


def test_head_carry_slow_ignores_short_bolts(monkeypatch):
    monkeypatch.setenv("RC_HEAD_CARRY_SLOW", "1")
    t = _carry(0.050)
    list(t.carry_to(np.zeros(3), np.eye(3), np.eye(3), 0.04))
    assert t.fr[0] == 1.0


