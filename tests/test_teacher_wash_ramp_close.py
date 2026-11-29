"""RC_WASH_RAMP_CLOSE (default 0 = off): a washer is closed on in a ramp of pad gap per step, not thrown shut."""
import importlib
import types
from pathlib import Path

import numpy as np

SUB = Path(__file__).resolve().parents[1] / "submission" / "teacher"


def _ft(monkeypatch, val: str | None):
    monkeypatch.delenv("RC_WASH_RAMP_CLOSE", raising=False)
    if val is not None:
        monkeypatch.setenv("RC_WASH_RAMP_CLOSE", val)
    monkeypatch.syspath_prepend(str(SUB))
    import ghost.fastener_teacher as ft
    return importlib.reload(ft)


def _teacher(ft, gap_now: float):
    t = ft.Teacher.__new__(ft.Teacher)
    t.cfg = ft.TeacherConfig()
    t.r = types.SimpleNamespace(gap=lambda: gap_now, grip_for_gap=lambda g: 1.0 - g / 0.14)   # grip 1 = shut here

    def emit(dq, g):
        yield np.asarray(dq, float), g
    t._emit = emit
    return t


def _gaps(t, width):
    acts = list(t._ramp_close(width))
    assert all(not np.any(dq) for dq, _g in acts)       # the arm stands still
    return [(1.0 - g) * 0.14 for _dq, g in acts]


def test_default_off(monkeypatch):
    ft = _ft(monkeypatch, None)
    assert ft.TeacherConfig().wash_ramp_close == 0.0


def test_ramp_from_wide_open(monkeypatch):
    ft = _ft(monkeypatch, "0.0012")
    t = _teacher(ft, gap_now=0.14)
    gaps = _gaps(t, 0.060)
    w = t.cfg.wash_ramp_wait
    assert np.allclose(gaps[:w], 0.087)                          # OD + 27 mm, held
    steps = -np.diff(gaps[w - 1:])
    assert steps.min() > 0 and steps.max() <= 0.0012 + 1e-9      # never faster than the rate
    assert abs(gaps[-1] - 0.058) < 1e-9                          # ends 2 mm under the OD
    assert len(gaps) == w + 25                                   # 29 mm at 1.2 mm per step
    _ft(monkeypatch, None)


def test_never_opens_wider_than_the_hand_is(monkeypatch):
    ft = _ft(monkeypatch, "0.0012")
    gaps = _gaps(_teacher(ft, gap_now=0.070), 0.060)
    assert max(gaps) <= 0.070 + 1e-9 and abs(gaps[-1] - 0.058) < 1e-9
    _ft(monkeypatch, None)
