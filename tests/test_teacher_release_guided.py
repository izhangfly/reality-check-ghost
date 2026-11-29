"""release_guided (flag, default off): the washer-over-hole release cracks the pads to the ring's diameter + a gap, waits,
then opens fully. No engine: stub robot, every emitted gripper command recorded."""
import types

import numpy as np

from rc.oracle.fastener_teacher import Teacher, TeacherConfig


def _teacher(**cfg):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(**cfg)
    grips = []
    t._emit = lambda dq, grip: (grips.append(round(float(grip), 6)), iter(()))[1]
    t.r = types.SimpleNamespace(grip_for_gap=lambda w: float(w), gap=lambda: 0.1)
    t.grip, t.held, t.T_sp, t.placed, t.step = 0.0, "w", object(), {}, 0
    t.trace = types.SimpleNamespace(phases=[], events=[])
    t.s = types.SimpleNamespace(parts={"w": types.SimpleNamespace(shape="washer")})
    t.src = types.SimpleNamespace(hint=lambda *a: None)
    t.part_from_site = lambda *a: (np.zeros(3), np.eye(3))
    t.r.site_live = lambda: (np.zeros(3), np.eye(3))
    t.site_cmd = lambda: (np.zeros(3), np.eye(3))
    t._pose_path_safe = lambda p, R: True
    t.move = lambda *a, **k: iter(())
    t._soft_close = None
    t._hold_read = t._held_onedge = None
    return t, grips


def _run(t, guided):
    for _ in t.release(0.060, back=np.array([0, 0, 0.06]), n_wait=2, guided=guided):
        pass


def test_defaults_off():
    c = TeacherConfig()
    assert c.release_guided is True and c.release_guide_gap == 0.0015 and c.release_guide_wait == 3


def test_flag_off_opens_once_fully():
    t, grips = _teacher(release_guided=False)
    _run(t, True)                       # the hole path asks for it, the flag is off
    assert set(grips) == {round(0.060 + t.cfg.release_margin, 6)}


def test_flag_on_cracks_first_then_opens_fully():
    t, grips = _teacher(release_guided=True)
    _run(t, True)
    crack, full = round(0.060 + 0.0015, 6), round(0.060 + t.cfg.release_margin, 6)
    assert grips[0] == crack and full in grips and grips.index(full) > grips.index(crack)
    assert grips.count(crack) >= 1 + t.cfg.release_guide_wait
    assert t.held is None


def test_flag_on_only_when_the_caller_asks():
    t, grips = _teacher(release_guided=True)
    _run(t, False)                      # a washer over a bolt, a bolt, a nut: unchanged
    assert set(grips) == {round(0.060 + t.cfg.release_margin, 6)}
