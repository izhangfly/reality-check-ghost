"""RC_NO_STALL (default off): a free-space move() leaves once its governed command has been zero for a few steps
while it is still outside its tolerance (b&n eval s9310000: the elbow on the J3 margin, two 200-step caps)."""
import importlib
import sys
import types
from pathlib import Path

import numpy as np

SUB = Path(__file__).resolve().parents[1] / "submission" / "teacher"


def _ft(monkeypatch, on: bool):
    monkeypatch.setenv("RC_NO_STALL", "0")   # stack-15: default on
    if on:
        monkeypatch.setenv("RC_NO_STALL", "1")
    monkeypatch.syspath_prepend(str(SUB))
    import ghost.fastener_teacher as ft
    return importlib.reload(ft)


def _stuck_teacher(ft, phase: str):
    """A Teacher shell whose IK step always asks for motion and whose governor sends none."""
    t = ft.Teacher.__new__(ft.Teacher)
    t.cfg = ft.TeacherConfig()
    t.phase = phase
    t.q = np.zeros(6)
    t.grip = 1.0
    t.step = 0
    t.trace = types.SimpleNamespace(events=[])
    t._dq_sent = np.zeros((3, 6))
    t.arm = types.SimpleNamespace(step_toward=lambda q, p, R, v, w: (np.full(6, 0.03), 0.05, 0.08))

    def emit(dq, g):
        t.step += 1
        yield np.zeros(6), g
    t._emit = emit
    return t


def _steps(t, **kw) -> int:
    return sum(1 for _ in t.move((np.zeros(3), np.eye(3)), 0.3, max_steps=200, **kw))


def test_default_off_runs_to_the_cap(monkeypatch):
    ft = _ft(monkeypatch, False)
    assert ft.TeacherConfig().no_stall is False
    assert _steps(_stuck_teacher(ft, "approach:p2")) == 200


def test_on_leaves_a_stalled_free_move(monkeypatch):
    ft = _ft(monkeypatch, True)
    t = _stuck_teacher(ft, "approach:p2")
    assert _steps(t) == t.cfg.no_stall_n
    assert any("no_stall" in e for e in t.trace.events)
    _ft(monkeypatch, False)


def test_on_keeps_contact_phases_and_timed_holds(monkeypatch):
    ft = _ft(monkeypatch, True)
    assert _steps(_stuck_teacher(ft, "insert:p2")) == 200
    assert _steps(_stuck_teacher(ft, "approach:p2"), tol_p=0.0, tol_r=0.0) == 200
    _ft(monkeypatch, False)
