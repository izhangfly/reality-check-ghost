"""carry_retime: the carry's joint polyline resampled at continuous cap time (default off)."""
import numpy as np

from rc.oracle.fastener_geom import STEP_SAFE
from rc.oracle.fastener_safety import flange_speed
from rc.oracle.fastener_teacher import Teacher, TeacherConfig


def _teacher(**kw):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(**kw)
    t.q = np.array([0.0, -1.2, 1.5, -1.8, -1.57, 0.0])
    t.sent = []

    def emit(dq, g):
        t.sent.append((t.q.copy(), np.asarray(dq, float).copy()))
        t.q = t.q + dq
        yield 0

    t._emit = emit
    return t


def test_default_off():
    assert TeacherConfig().carry_retime is False and TeacherConfig().carry_retime_small is False


def test_stream_reaches_goal_within_caps():
    t = _teacher(carry_retime=True)
    q0 = t.q.copy()
    qs = [q0 + np.array([0.5, 0.2, 0, 0, 0, 0]), q0 + np.array([0.5, 0.2, -0.4, 0.1, 0, 0.3])]
    list(t._stream_retime(qs, 0.445, 0.0))
    assert np.allclose(t.q, qs[-1], atol=1e-9)
    for q, dq in t.sent:
        assert np.all(np.abs(dq) <= STEP_SAFE * 1.001)
        assert flange_speed(q, dq) <= 0.445 * 1.03


def test_stream_has_no_stop_at_the_corner():
    t = _teacher(carry_retime=True)
    q0 = t.q.copy()
    qs = [q0 + np.array([0.0, 0, 0, 0, 0, 0.6]), q0 + np.array([0.0, 0, 0, 0, 0.6, 0.6])]
    list(t._stream_retime(qs, 0.445, 0.0))
    r = t.cfg.carry_retime_ramp
    big = [float(np.max(np.abs(dq) / STEP_SAFE)) for _, dq in t.sent]
    assert min(big[r:-r]) > 0.45         # no stop: the tick that straddles the corner splits between two joints
    assert len(big) <= int(np.ceil(1.2 / float(np.max(STEP_SAFE)))) + 2 * r + 1


def test_stream_zero_length_is_silent():
    t = _teacher(carry_retime=True)
    list(t._stream_retime([t.q.copy()], 0.445, 0.0))
    assert t.sent == []
