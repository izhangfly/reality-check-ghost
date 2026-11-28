"""orient_part wall clock: all searches of one control step share plan_step_s (several calls per /act each had their
own plan_hard_s, giving 3.8-4.2 s single /act calls). No engine: a stub arm whose IK takes 20 ms and never finds a
collision-free pose, so every search runs to its bound."""
import time
import types

import numpy as np

from rc.oracle.fastener_teacher import Teacher, TeacherConfig


def _teacher(**cfg):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(**cfg)
    t.T_sp = (np.zeros(3), np.eye(3))
    t.held = "p0"
    t.pose = lambda name: (np.zeros(3), np.eye(3))
    t.q = np.zeros(6)
    t.step = 10

    def solve(q0, p, R, iters=150):
        time.sleep(0.02)
        return np.asarray(q0, float), True
    t.arm = types.SimpleNamespace(solve=solve)
    t.site_for_part = lambda p, R: (np.asarray(p, float), R)
    t._box_ok = lambda q: True
    t.r = types.SimpleNamespace(collisions=lambda q, held=None: [("table", 0.01)])
    t.trace = types.SimpleNamespace(events=[])
    return t


def _three_calls(t):
    t0 = time.perf_counter()
    for _ in range(3):
        assert t.orient_part(np.array([1.0, 0, 0]), [np.array([0, 0, 1.0])], lambda zs: 0.0, np.zeros(3)) is None
    return time.perf_counter() - t0


def test_step_budget_shared_across_calls():
    t = _teacher(plan_soft_s=0.3, plan_hard_s=0.3, plan_step_s=0.5, plan_min_s=0.1)
    dt = _three_calls(t)
    # 0.3 + 0.2 + 0.1 (floor) plus at most one IK call of overshoot per call
    assert dt < 0.6 + 3 * 0.03 + 0.1, dt


def test_new_step_resets_budget():
    t = _teacher(plan_soft_s=0.3, plan_hard_s=0.3, plan_step_s=0.5, plan_min_s=0.1)
    _three_calls(t)
    t.step += 1
    t0 = time.perf_counter()
    t.orient_part(np.array([1.0, 0, 0]), [np.array([0, 0, 1.0])], lambda zs: 0.0, np.zeros(3))
    assert time.perf_counter() - t0 > 0.25          # a full plan_hard_s again


def test_off_keeps_per_call_bounds():
    t = _teacher(plan_soft_s=0.3, plan_hard_s=0.3, plan_step_s=0.0)
    assert _three_calls(t) > 0.85                   # each call its own 0.3 s, as before
