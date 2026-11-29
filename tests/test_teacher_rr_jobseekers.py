"""rr-jobseekers ports (flags, default off): precise_settle (RC_PRECISE_SETTLE) holds until the live wrist is still
before a bore / hex-pocket release; push_settle (RC_PUSH_SETTLE) shortens the wait after a push-over with cameras.
No engine: stub robot, every emitted gripper command recorded."""
import types

import numpy as np

from rc.oracle.fastener_teacher import Teacher, TeacherConfig


def _teacher(live, **cfg):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(**cfg)
    grips = []
    t._emit = lambda dq, grip: (grips.append(round(float(grip), 6)), iter(()))[1]
    t.r = types.SimpleNamespace(grip_for_gap=lambda w: float(w), gap=lambda: 0.1)
    t.grip, t.held, t.T_sp, t.placed, t.step = 0.0, "b", object(), {}, 0
    t.trace = types.SimpleNamespace(phases=[], events=[])
    t.s = types.SimpleNamespace(parts={"b": types.SimpleNamespace(shape="bolt")}, goals=[])
    t.src = types.SimpleNamespace(hint=lambda *a: None, inhand_reliable=False)
    t.part_from_site = lambda *a: (np.zeros(3), np.eye(3))
    seq = iter(live)
    last = [np.zeros(3)]

    def site_live():
        last[0] = next(seq, last[0])
        return np.array([0.0, 0.0, float(np.ravel(last[0])[-1])]), np.eye(3)

    t.r.site_live = site_live
    t.site_cmd = lambda: (np.zeros(3), np.eye(3))
    t._pose_path_safe = lambda p, R: True
    t.move = lambda *a, **k: iter(())
    t._soft_close = None
    t._hold_read = t._held_onedge = None
    t._picked_state, t._oe_now = "flat", None
    return t, grips


def _run(t, precise):
    for _ in t.release(0.030, back=np.array([0, 0, 0.06]), n_wait=2, precise=precise):
        pass


def _closed_before_open(grips, t):
    full = round(0.030 + t.cfg.release_margin, 6)
    return grips.index(full) if full in grips else len(grips)


def test_defaults_off(monkeypatch):
    monkeypatch.delenv("RC_PRECISE_SETTLE", raising=False)
    monkeypatch.delenv("RC_PUSH_SETTLE", raising=False)
    c = TeacherConfig()
    assert c.precise_settle == 0 and c.push_settle == -1


def test_flag_off_no_extra_hold():
    t, grips = _teacher([0.0], precise_settle=0, fast_contact=False)
    _run(t, True)
    assert _closed_before_open(grips, t) == 0


def test_flag_on_holds_until_still_then_opens():
    # live wrist still sinking 1 mm a step for three readings, then at rest
    t, grips = _teacher([0.003, 0.002, 0.001, 0.0, 0.0, 0.0], precise_settle=15, fast_contact=False)
    _run(t, True)
    n = _closed_before_open(grips, t)
    assert 3 <= n <= 5 and all(g == 0.0 for g in grips[:n])
    assert t.held is None and any("precise_settle" in e for e in t.trace.events)


def test_flag_on_caps_at_n():
    t, grips = _teacher([0.001 * k for k in range(100, 0, -1)], precise_settle=6, fast_contact=False)
    _run(t, True)
    assert _closed_before_open(grips, t) == 6


def test_flag_on_only_for_precise_seats():
    t, grips = _teacher([0.003, 0.002, 0.001, 0.0], precise_settle=15, fast_contact=False)
    _run(t, False)                      # tray, washer, lay-down: unchanged
    assert _closed_before_open(grips, t) == 0


def test_push_settle():
    t, _ = _teacher([0.0])
    assert t._push_settle_steps() == 4                      # default: unchanged (push_quick on)
    t.cfg = TeacherConfig(push_settle=1)
    assert t._push_settle_steps() == 1
    t.cfg = TeacherConfig(push_settle=30)
    assert t._push_settle_steps() == 4                      # never longer than before
    t.src.inhand_reliable = True
    t.cfg = TeacherConfig(push_settle=1)
    assert t._push_settle_steps() == 4                      # truth mode keeps its wait


def _go_high_caps(held, **cfg):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(**cfg)
    t.held = held
    t.arm = types.SimpleNamespace(step_safe=0.0)
    seen = []

    def inner(grip, p_next=None, R_next=None):
        seen.append((t._step_cap(), t.arm.step_safe))
        yield None

    t._go_high = inner
    list(t.go_high(0.0))
    return seen[0], (t._step_cap(), t.arm.step_safe)


def test_step_safe_empty():
    from rc.oracle.fastener_geom import STEP_SAFE
    assert TeacherConfig().step_safe_empty == 0.0
    assert _go_high_caps(None) == ((STEP_SAFE, 0.0), (STEP_SAFE, 0.0))                       # off: unchanged
    inside, after = _go_high_caps(None, step_safe_empty=0.049)
    assert inside == (0.049, 0.049) and after == (STEP_SAFE, 0.0)                            # empty hand, restored
    assert _go_high_caps("b", step_safe_empty=0.049)[0] == (STEP_SAFE, 0.0)                  # a held part: unchanged
    assert _go_high_caps(None, step_safe_empty=0.2)[0][0] == 0.0495                          # never past the clamp
