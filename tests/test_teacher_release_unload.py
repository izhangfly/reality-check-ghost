"""release_unload (flag, default off): before the pads open, a command held far from the live wrist by a contact is
pulled back to the live pose. No engine."""
import types

import numpy as np

from rc.oracle.fastener_teacher import Teacher, TeacherConfig


def _teacher(live_z, cmd_z=0.0, **cfg):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(**cfg)
    t.held = "w"
    t.step = 0
    t.q = np.zeros(6)
    t.trace = types.SimpleNamespace(events=[])
    t.r = types.SimpleNamespace(site_live=lambda: (np.array([0.0, 0.0, live_z]), np.eye(3)))
    t.site_cmd = lambda: (np.array([0.0, 0.0, cmd_z]), np.eye(3))
    t.emitted = []
    state = {"ep": 0.02}

    def step_toward(q, p, R, v, w):
        state["ep"] = max(0.0, state["ep"] - 0.01)
        return np.zeros(6), state["ep"], 0.0
    t.arm = types.SimpleNamespace(step_toward=step_toward)
    t._emit = lambda dq, grip: (t.emitted.append(grip), iter(()))[1]
    return t


def test_defaults_off():
    c = TeacherConfig()
    assert c.release_unload is False and c.release_unload_min == 0.003


def test_small_error_no_motion():
    t = _teacher(live_z=0.001)
    list(t._unload())
    assert t.emitted == [] and t.trace.events == []


def test_large_error_pulls_the_command_back_with_pads_closed():
    t = _teacher(live_z=0.031)
    list(t._unload())
    assert t.emitted and all(g == 0.0 for g in t.emitted)
    assert len(t.emitted) <= 12 and "unload 31.0 mm" in t.trace.events[0]
