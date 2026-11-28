"""Stub tests for TeacherConfig.live_servo_* (#120): `Teacher.servo_live_xy` cancels a steady live-vs-command offset
of the wrist before a release, in at most live_servo_steps steps. No engine needed."""
from __future__ import annotations

import numpy as np

from rc.oracle.fastener_teacher import Teacher, TeacherConfig, Trace


class _Arm:
    def step_toward(self, q, p, R, v, w):
        return np.asarray(p, float) - np.asarray(q, float), 0.0, 0.0


class _Robot:
    def __init__(self, t, bias):
        self.t, self.bias = t, np.asarray(bias, float)

    def site_live(self):
        return self.t.q + self.bias, np.eye(3)


def _teacher(bias, **cfg):
    t = object.__new__(Teacher)
    t.cfg = TeacherConfig(**cfg)
    t.q = np.array([0.40, 0.10, 0.20])       # stub: the "joints" are the site position
    t.r = _Robot(t, bias)
    t.arm = _Arm()
    t.trace = Trace()
    t.step = 0

    def emit(dq, grip):
        t.q = t.q + dq
        t.step += 1
        yield dq, grip
    t._emit = emit
    return t


def test_defaults_off():
    c = TeacherConfig()
    assert c.live_servo_bore is False and c.live_servo_pocket is True     # sub8-build: pocket on


def test_servo_cancels_steady_offset():
    bias = [-0.0004, -0.0007, 0.0]             # live wrist 0.8 mm off its command (sim: -0.3..-0.4, -0.6..-0.7 mm)
    t = _teacher(bias)
    target = np.array([0.4012, 0.0995])
    list(t.servo_live_xy(target, t.q.copy(), np.eye(3), "p0"))
    live = t.r.site_live()[0][:2]
    assert np.linalg.norm(live - target) < t.cfg.live_servo_tol
    assert t.step <= t.cfg.live_servo_steps
    assert "live servo" in t.trace.events[-1]


def test_servo_no_steps_when_already_there():
    t = _teacher([0.0, 0.0, 0.0])
    list(t.servo_live_xy(t.q[:2].copy(), t.q.copy(), np.eye(3), "p0"))
    assert t.step == 0


def test_servo_bounded():
    t = _teacher([0.01, 0.0, 0.0], live_servo_steps=3)   # 10 mm: per-step clip 2 mm -> never reaches, stops at 3
    list(t.servo_live_xy(t.q[:2].copy(), t.q.copy(), np.eye(3), "p0"))
    assert t.step == 3
