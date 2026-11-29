"""Stub tests for TeacherConfig.seat_mouth_look (#182): `_place_flat`, hovering a flat part over a bore / pocket,
asks the source for one wrist look at the seat's mouth (hint "seat_mouth") and releases at the reading
(state.extra["seat_mouth"][seat]) when it is fresh, confident and near the seat's xy. No engine needed."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from rc.oracle.fastener_teacher import Teacher, TeacherConfig, Trace

SEAT_XY = np.array([0.600, 0.150])
TOP_Z, THICK = 0.050, 0.004


class _Src:
    """Camera-like source (no inhand_reliable). `answer(step)` -> the reading written on the hint, or None."""

    def __init__(self, answer=None):
        self.answer, self.hints, self.extra = answer, [], {}

    def hint(self, event, part, step):
        self.hints.append((event, part, step))
        if event == "seat_mouth" and self.answer is not None:
            r = self.answer(step)
            if r is not None:
                self.extra = {"seat_mouth": {part: r}}


def _teacher(src, **cfg):
    t = object.__new__(Teacher)
    t.cfg = TeacherConfig(**cfg)
    t.src, t.trace, t.step, t.grip = src, Trace(), 0, 0.0
    t.T_sp = (np.zeros(3), np.eye(3))
    t._fix_corr = np.zeros(2)
    t.calls = []                                    # (what, xy) in call order
    kit = SimpleNamespace(thickness=THICK, width=0.03)
    state = lambda: SimpleNamespace(parts={"w0": SimpleNamespace(kit=kit, shape="washer")}, extra=src.extra)  # noqa: E731
    t.s = state()

    def emit(dq, grip):
        t.step += 1
        t.s = state()
        yield dq, grip

    def motion(what, n=1):
        def f(*a, **k):
            for _ in range(n):
                yield from emit(np.zeros(6), 0.0)
        return f

    def move(tgt, *a, **k):
        t.calls.append(("move", np.asarray(tgt(), float)[:2].copy()))
        yield from emit(np.zeros(6), 0.0)

    def align(name, c_xy, z, Rp, steps, **k):
        t.calls.append(("align", np.asarray(c_xy, float).copy()))
        yield from emit(np.zeros(6), 0.0)

    def release(*a, **k):
        t.calls.append(("release", None))
        yield from emit(np.zeros(6), 0.0)

    t._emit, t.move, t.align_part_xy, t.release = emit, move, align, release
    t.carry_to = motion("carry", 3)
    t._set_phase = lambda p: None
    t.pose = lambda name: (np.zeros(3), np.eye(3))
    t.site_for_part = lambda p, Rp: np.asarray(p, float)
    return t


def _place(t):
    seat = SimpleNamespace(seat_id="bore_m16", xy=SEAT_XY.copy(), top_z=TOP_Z)
    t.measure_hold = lambda name: None
    list(t.place_washer_over_hole("w0", seat))
    return t


def _release_xy(t):
    """xy of the last alignment before the release (what the washer is let go at)."""
    return [xy for what, xy in t.calls if what == "align"][-1]


def _reading(dxy, conf=0.9):
    return lambda step: {"xy": (SEAT_XY + np.asarray(dxy)).tolist(), "conf": conf, "step": step}


def test_default_off():
    assert TeacherConfig().seat_mouth_look is False


def test_flag_off_is_the_old_sequence():
    """Flag off: no hint, no extra step, release at the state's seat xy even when a reading is on offer."""
    plain = _place(_teacher(_Src()))
    off = _place(_teacher(_Src(_reading([0.003, -0.002]))))
    assert [e for e, _p, _s in off.src.hints] == [e for e, _p, _s in plain.src.hints] == ["place_pre"]
    assert off.step == plain.step
    assert [w for w, _ in off.calls] == [w for w, _ in plain.calls]
    for (_w, a), (_w2, b) in zip(off.calls, plain.calls):
        assert a is None and b is None or np.array_equal(a, b)
    assert np.array_equal(_release_xy(off), SEAT_XY)
    assert not off.trace.events


def test_confident_reading_corrects_the_release_xy():
    d = np.array([0.003, -0.002])
    plain = _place(_teacher(_Src()))
    t = _place(_teacher(_Src(_reading(d)), seat_mouth_look=True))
    looks = [h for h in t.src.hints if h[0] == "seat_mouth"]
    assert len(looks) == 1 and looks[0][1] == "bore_m16"            # exactly one look, at the seat
    assert t.src.hints.index(looks[0]) < [h[0] for h in t.src.hints].index("place_pre")
    aligns = [xy for what, xy in t.calls if what == "align"]
    assert all(np.allclose(xy, SEAT_XY + d) for xy in aligns)        # hover alignment and release both moved
    assert np.allclose([xy for w, xy in t.calls if w == "move"][-1], SEAT_XY + d)   # ... and the descent
    assert t.step - plain.step == t.cfg.seat_mouth_steps             # the look's whole cost
    assert "release xy moved 3.6 mm" in t.trace.events[-1]


def test_reading_follows_the_touch_learned_fixture_offset():
    """state.seats are shifted by _fix_corr before the teacher sees them: the source's reading gets the same shift."""
    t = _teacher(_Src(_reading([0.001, 0.0])), seat_mouth_look=True)
    t._fix_corr = np.array([0.002, 0.001])
    _place(t)
    assert np.allclose(_release_xy(t), SEAT_XY + [0.003, 0.001])


@pytest.mark.parametrize("answer, why", [
    (None, "no reading"),                                            # a source that does not measure seat mouths
    (lambda step: None, "no reading"),                               # the look found nothing
    (lambda step: {"xy": SEAT_XY.tolist(), "conf": 0.9, "step": step - 50}, "no reading"),   # a stale reading
    (_reading([0.003, 0.0], conf=0.2), "confidence 0.20"),
    (_reading([0.020, 0.0]), "20.0 mm from the seat"),               # disagrees wildly
    (lambda step: {"xy": [float("nan"), 0.1], "conf": 0.9, "step": step}, "bad reading"),
    (lambda step: {"xy": None, "conf": 0.9, "step": step}, "bad reading"),
])
def test_unusable_reading_keeps_the_old_xy(answer, why):
    t = _place(_teacher(_Src(answer), seat_mouth_look=True))
    assert sum(h[0] == "seat_mouth" for h in t.src.hints) == 1
    assert all(np.array_equal(xy, SEAT_XY) for what, xy in t.calls if what in ("align", "move"))
    assert t.trace.events[-1].endswith(f"{why}, release xy kept")


def test_no_look_for_a_truth_source_or_a_washer_on_a_bolt():
    src = _Src(_reading([0.003, 0.0]))
    src.inhand_reliable = True                                       # exact state: nothing to refine
    t = _place(_teacher(src, seat_mouth_look=True))
    assert not [h for h in src.hints if h[0] == "seat_mouth"]
    assert np.array_equal(_release_xy(t), SEAT_XY)
    t = _teacher(_Src(_reading([0.003, 0.0])), seat_mouth_look=True)     # no seat id: tray / on-bolt callers
    list(t._place_flat("w0", np.array([*SEAT_XY, TOP_Z])))
    assert not [h for h in t.src.hints if h[0] == "seat_mouth"]
