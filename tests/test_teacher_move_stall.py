"""move(stall=n): a free-space move toward a pose the arm cannot reach ends after n steps without progress instead
of chattering to max_steps (RC_ORGANIC). No engine: a stub arm that cannot go above z = 0.2."""
import types

import numpy as np

from rc.oracle.fastener_teacher import Teacher, TeacherConfig


class _Arm:
    """Site = q[:3]; steps 2 cm toward the target but bounces off a ceiling at z = 0.2 (down 1 cm, up 1 cm, ...)."""

    def __init__(self):
        self.flip = 1.0

    def step_toward(self, q, p, R, v, w):
        e = np.asarray(p, float) - q[:3]
        d = float(np.linalg.norm(e))
        dq = np.zeros(6)
        dq[:3] = e if d < 0.02 else e / d * 0.02
        if q[2] + dq[2] > 0.2:
            self.flip = -self.flip
            dq[:3] = [0.0, 0.0, 0.01 * self.flip]
        return dq, d, 0.0


def _teacher():
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig()
    t.arm = _Arm()
    t.q = np.array([0.0, 0.0, 0.1, 0.0, 0.0, 0.0])
    t.step, t.grip = 0, 1.0
    t.trace = types.SimpleNamespace(events=[])

    def emit(dq, grip):
        t.q = t.q + dq
        t.step += 1
        yield dq, grip
    t._emit = emit
    return t


def test_reachable_target_is_unchanged_by_stall():
    a, b = _teacher(), _teacher()
    tgt = (np.array([0.2, 0.0, 0.15]), np.eye(3))
    na = sum(1 for _ in a.move(tgt, 0.5, tol_p=0.005))
    nb = sum(1 for _ in b.move(tgt, 0.5, tol_p=0.005, stall=8))
    assert na == nb and np.allclose(a.q, b.q) and not b.trace.events


def test_unreachable_target_runs_to_the_cap_without_stall():
    t = _teacher()
    assert sum(1 for _ in t.move((np.array([0.0, 0.0, 0.3]), np.eye(3)), 0.5, tol_p=0.02)) == 200


def test_unreachable_target_ends_after_stall_steps():
    t = _teacher()
    n = sum(1 for _ in t.move((np.array([0.0, 0.0, 0.3]), np.eye(3)), 0.5, tol_p=0.02, stall=8))
    assert n < 20
    assert "stalled" in t.trace.events[-1]


def test_flag_default_off(monkeypatch):
    monkeypatch.delenv("RC_ORGANIC", raising=False)
    assert _teacher()._organic_stall() == 0
    monkeypatch.setenv("RC_ORGANIC", "1")
    assert _teacher()._organic_stall() == 8
