"""verify_release (RC_VERIFY_RELEASE, default off): after a washer-on-bolt release, a wrist look decides ok / corrected
retry / stop-loss; the corrected bolt axis wins over later estimates."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from rc.oracle import fastener_teacher as ft


def test_flag_default_off(monkeypatch):
    monkeypatch.delenv("RC_VERIFY_RELEASE", raising=False)
    assert not ft.verify_release_on()
    monkeypatch.setenv("RC_VERIFY_RELEASE", "1")
    assert ft.verify_release_on()


def test_decide():
    d = ft.vr_decide
    assert d(False, 0.035, True, 0.0, 0) == "unseen"           # washer not found: the normal path
    assert d(True, 0.002, False, 0.0, 0) == "ok"               # on the shank
    assert d(True, 0.002, True, 0.0, 0) == "retry"             # centred but at table height: not on it
    assert d(True, 0.035, True, 0.0, 0) == "retry"             # SUB22 seed 2214002: 35 mm beside the bolt
    assert d(True, 0.035, True, 0.0, 1) == "retry"
    assert d(True, 0.035, True, 0.0, 2) == "stop"              # two corrected retries spent
    assert d(True, 0.035, True, 0.025, 1) == "retry"           # 25 mm from step 0: a correction, not a push
    assert d(True, 0.035, True, 0.050, 0) == "stop"            # the verified bolt moved > 45 mm: stop pushing


class _Part:
    def __init__(self, xy, stamp=0, conf=0.9, z=0.0, cls="standing"):
        self.kit = SimpleNamespace(under_head_x=0.0, tip_x=0.05, head_height=0.01, thickness=0.003)
        self.pos = np.array([xy[0], xy[1], z])
        self.stamp, self.confidence, self._cls = stamp, conf, cls

    def point(self, x):
        return self.pos + np.array([0.0, 0.0, x])

    def cls(self):
        return self._cls


def _teacher(bolt_xy, washer_xy, washer_z, look_bolt_xy):
    t = ft.Teacher.__new__(ft.Teacher)
    bolt, washer = _Part(bolt_xy), _Part(washer_xy, z=washer_z, cls="flat")
    t.s = SimpleNamespace(parts={"b": bolt, "w": washer}, table_z=0.0)
    t.step, t.placed, t._pressed, t.trace = 100, {"w": (90, None, None)}, {"w"}, ft.Trace()

    def look(part):
        t.step += 20
        if part == "b":
            t.s.parts["b"] = _Part(look_bolt_xy, stamp=t.step)
        else:
            t.s.parts["w"].stamp = t.step
        return iter(())

    t._vr_look = look
    return t


def _run(t):
    gen = t.verify_release(SimpleNamespace(on="b", part="w"), "w")
    try:
        while True:
            next(gen)
    except StopIteration as e:
        return e.value


def test_washer_beside_bolt_corrects_axis_and_retries():
    # bolt estimated at (828, -386) mm, really at (824, -414); washer released 35 mm beside it on the table
    t = _teacher((0.828, -0.386), (0.824 + 0.035, -0.414), 0.0015, (0.824, -0.414))
    assert _run(t) is False
    assert np.allclose(t._vr_axis["b"], [0.824, -0.414])
    assert "w" not in t.placed and "w" not in t._pressed and t._vr_n["w"] == 1
    line = t.trace.events[-1]
    assert "verify_release:" in line and "action=retry" in line and "bolt_corr=28.3mm" in line


def test_too_large_correction_is_not_taken():
    t = _teacher((0.828, -0.386), (0.9, -0.414), 0.0015, (0.828, -0.386 - 0.06))
    _run(t)
    assert "b" not in t._vr_axis


def test_stop_loss_after_two_retries():
    t = _teacher((0.824, -0.414), (0.86, -0.414), 0.0015, (0.824, -0.414))
    t._vr_n = {"w": 2}
    assert _run(t) is True
    assert "w" in t._vr_stop


def test_two_look_correction_is_not_drift():
    # SUB22 seed 2214002 smoke: the first look corrects 5.8 mm, the second the remaining ~22 mm (28 mm from step 0)
    t = _teacher((0.828, -0.386), (0.86, -0.414), 0.0015, (0.827, -0.392))
    assert _run(t) is False and t._vr_n["w"] == 1
    t.s.parts["w"].pos = np.array([0.85, -0.41, 0.0015])
    t.placed["w"] = (300, None, None)

    def look(part):
        t.step += 20
        if part == "b":
            t.s.parts["b"] = _Part((0.824, -0.414), stamp=t.step)
        else:
            t.s.parts["w"].stamp = t.step
        return iter(())
    t._vr_look = look
    assert _run(t) is False
    assert "action=retry" in t.trace.events[-1] and t._vr_n["w"] == 2
    assert np.allclose(t._vr_axis["b"], [0.824, -0.414])
