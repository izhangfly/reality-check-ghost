"""RC_BLEND_MOTION (default off): free-space moves as one joint path, lifted to a rise / cruise / fall height profile.
No engine: a stub arm whose first three joints are the site x, y, z."""
import types

import numpy as np
import pytest

from rc.oracle.fastener_geom import STEP_SAFE
from rc.oracle.fastener_state import PartState
from rc.oracle.fastener_teacher import Teacher, TeacherConfig

LIM = float(np.max(STEP_SAFE))


class _Arm:
    def fk(self, q):
        return np.asarray(q[:3], float).copy(), np.eye(3)

    def solve(self, q0, p, R, iters=100):
        q = np.asarray(q0, float).copy()
        q[:3] = p
        return q, True


def _teacher(parts=None, blocked=lambda q: False):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(safety=False)
    t.arm = _Arm()
    t.q = np.array([0.0, 0.0, 0.05, 0.0, 0.0, 0.0])
    t.step = 0
    t.held, t.T_sp = None, None
    t.s = types.SimpleNamespace(table_z=0.0, parts=parts or {})
    t.r = types.SimpleNamespace(collisions=lambda q, held=None: [("table", 0.0)] if blocked(q) else [])
    t.trace = types.SimpleNamespace(events=[])
    t._box_ok = lambda q: True
    t.sent = []

    def emit(dq, grip):
        t.sent.append(np.asarray(dq, float).copy())
        t.q = t.q + dq
        t.step += 1
        yield dq, grip
    t._emit = emit
    return t


def _run(gen):
    return sum(1 for _ in gen)


def test_flag_default_off(monkeypatch):
    monkeypatch.delenv("RC_BLEND_MOTION", raising=False)
    assert not _teacher()._blend_motion_on()
    monkeypatch.setenv("RC_BLEND_MOTION", "1")
    assert _teacher()._blend_motion_on()


def test_long_joint_move_reaches_cruise_height_and_ends_on_goal():
    t = _teacher()
    goal = np.array([0.3, 0.0, 0.05, 0.0, 0.0, 2.8])       # a 2.8 rad wrist turn: ~61 steps at the step limit
    path = t._blend_plan(goal, t.cfg.v_near, 1.0)
    assert path is not None
    assert np.allclose(path[0], t.q) and np.allclose(path[-1], goal)
    z = [q[2] for q in path]
    assert max(z) == pytest.approx(t.cfg.transit_z)
    assert z[1] > z[0] and z[-2] > z[-1]                   # rises from the start, falls into the end
    n = _run(t._blend_follow(path, 1.0, 0.0))
    assert np.allclose(t.q, goal, atol=1e-6)
    assert n <= int(np.ceil(2.8 / LIM)) + 2                 # the height profile costs (almost) no extra steps
    assert max(float(np.max(np.abs(d) / STEP_SAFE)) for d in t.sent) <= 1.0 + 1e-9    # never over the step limit


def test_short_move_uses_a_lower_apex():
    t = _teacher()
    goal = np.array([0.2, 0.0, 0.05, 0.0, 0.0, 0.3])
    path = t._blend_plan(goal, t.cfg.v_near, 1.0)
    assert path is not None
    assert 0.05 < max(q[2] for q in path) < t.cfg.transit_z


def test_blocked_low_path_falls_back_to_full_height_then_to_none():
    goal = np.array([0.2, 0.0, 0.05, 0.0, 0.0, 0.3])
    t = _teacher(blocked=lambda q: 0.08 < q[0] < 0.12 and q[2] < 0.15)
    path = t._blend_plan(goal, t.cfg.v_near, 1.0)
    assert path is not None and max(q[2] for q in path) > 0.25      # the full rise / fall, not the low triangle
    t = _teacher(blocked=lambda q: 0.08 < q[0] < 0.12)
    assert t._blend_plan(goal, t.cfg.v_near, 1.0) is None
    assert _run(t._blend_move(goal, t.cfg.v_near, 1.0, 0.0)) == 0 and t._blend_ok is False


def test_other_parts_are_kept_clear():
    nut = PartState("nut", "nut_m30", np.array([0.1, 0.0, 0.012]), np.eye(3))
    t = _teacher(parts={"nut": nut})
    assert not t._others_clear(np.array([0.1, 0.0, 0.06, 0, 0, 0.0]))       # hand 6 cm up, right over the nut
    assert t._others_clear(np.array([0.1, 0.0, 0.15, 0, 0, 0.0]))
    assert t._others_clear(np.array([0.3, 0.0, 0.06, 0, 0, 0.0]))            # low, but not over it
    assert t._others_clear(np.array([0.1, 0.0, 0.06, 0, 0, 0.0]), ignore=("nut",))


def test_follow_decelerates_into_the_end():
    t = _teacher()
    goal = np.array([0.0, 0.0, 0.05, 0.0, 0.0, 1.0])
    path = [t.q.copy(), goal]
    _run(t._blend_follow(path, 1.0, 0.0, decel=4))
    sizes = [float(np.max(np.abs(d))) for d in t.sent]
    assert np.allclose(t.q, goal, atol=1e-4)
    assert sizes[0] == pytest.approx(LIM, rel=1e-2) and sizes[-2] < 0.5 * LIM
