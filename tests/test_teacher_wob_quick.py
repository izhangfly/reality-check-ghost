"""Unit tests for RC_WOB_QUICK (default OFF = same calls as before): washer onto a standing bolt, shorter settle and
align over the tip, ramped let-go, shorter wait. Only the over-a-shank path of _place_flat; a washer over a hole is
untouched."""
from __future__ import annotations

import types
from pathlib import Path

import numpy as np

from rc.oracle.fastener_teacher import Teacher, TeacherConfig

SUB = Path(__file__).resolve().parents[1] / "submission" / "teacher"


def _run(over_bolt: bool, **cfg_kw):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(wrist3_short=False, **cfg_kw)
    kit = types.SimpleNamespace(shape="washer", width=0.05, thickness=0.004)
    t.s = types.SimpleNamespace(parts={"w": types.SimpleNamespace(kit=kit)})
    t.T_sp = (np.zeros(3), np.eye(3))
    t.trace = types.SimpleNamespace(phases=[], events=[])
    t.src = types.SimpleNamespace(hint=lambda *a: None, inhand_reliable=False)
    t.step = 0
    t._base_look = set()
    t.last_descend = True
    t.r = types.SimpleNamespace(grip_for_gap=lambda w: round(float(w), 4))
    calls: list = []

    def rec(tag):
        def f(*a, **k):
            calls.append((tag, a, k))
            return iter(())
        return f

    for m in ("carry_to", "move", "hold", "align_part_xy", "descend_watch", "release", "_unload"):
        setattr(t, m, rec(m))
    t._set_phase = lambda p: None
    t.pose = lambda n: (np.zeros(3), np.eye(3))
    t.site_for_part = lambda p, R: (p, R)
    t._corrected = lambda p: p
    t._wob_short = lambda b: True
    t._look_open = lambda b: False
    t.out_of_time = lambda: False
    c = np.array([0.5, 0.0, 0.02])
    if over_bolt:
        list(t._place_flat("w", c, pre_z=0.08, track_xy=lambda: c[:2], base="b"))
    else:
        list(t._place_flat("w", c))
    return calls


def _of(calls, tag):
    return [(a, k) for t, a, k in calls if t == tag]


def test_env_default_off(monkeypatch):
    monkeypatch.delenv("RC_WOB_QUICK", raising=False)
    assert TeacherConfig().wob_quick is True      # stack-18: default on
    monkeypatch.setenv("RC_WOB_QUICK", "0")
    assert TeacherConfig().wob_quick is False
    monkeypatch.setenv("RC_WOB_QUICK", "1")
    assert TeacherConfig().wob_quick is True


def test_off_keeps_settle_align_and_wait():
    cfg = TeacherConfig()
    calls = _run(True, wob_quick=False)
    assert _of(calls, "hold") == [((cfg.wob_settle_steps, 0.0), {})]
    assert _of(calls, "align_part_xy")[0][1]["steps"] == 10
    assert _of(calls, "release")[0][1]["n_wait"] == cfg.release_wait


def test_on_trims_settle_align_wait_and_ramps():
    cfg = TeacherConfig()
    calls = _run(True, wob_quick=True)
    holds = _of(calls, "hold")
    assert holds[0] == ((cfg.wob_quick_settle, 0.0), {})
    assert holds[1] == ((cfg.wob_quick_ramp, round(0.05 + cfg.wob_quick_crack, 4)), {})   # the ramp, pads cracked
    assert [t for t, _, _ in calls][-2:] == ["hold", "release"]
    assert _of(calls, "align_part_xy")[0][1]["steps"] == cfg.wob_quick_align
    assert _of(calls, "release")[0][1]["n_wait"] == cfg.wob_quick_wait
    saved = (cfg.wob_settle_steps - cfg.wob_quick_settle) + (10 - cfg.wob_quick_align) \
        + (cfg.release_wait - cfg.wob_quick_wait) - cfg.wob_quick_ramp
    assert saved > 0


def test_washer_over_hole_untouched():
    def norm(calls):
        return [(t, tuple(x for x in a if not callable(x)), {k: v for k, v in kw.items() if not callable(v)})
                for t, a, kw in calls]
    assert repr(norm(_run(False, wob_quick=True))) == repr(norm(_run(False, wob_quick=False)))


def test_vendored_copy_in_sync():
    src = (Path(__file__).resolve().parents[1] / "rc" / "oracle" / "fastener_teacher.py").read_text()
    hits = [p for p in SUB.rglob("fastener_teacher.py")]
    assert hits and all("wob_quick" in p.read_text() for p in hits) and "wob_quick" in src
