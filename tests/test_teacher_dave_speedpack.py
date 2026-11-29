"""Unit tests for RC_TRAY_DIRECT (default OFF = unchanged; tray goals without a pose, not small, not coaxial)."""
from __future__ import annotations

import importlib
import types
from pathlib import Path

import numpy as np

from rc.oracle.fastener_state import PartState
from rc.oracle.fastener_teacher import Teacher, TeacherConfig

SUB = Path(__file__).resolve().parents[1] / "submission" / "teacher"


def _teacher(parts: dict, grasp_kind: str = "", **cfg_kw):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(**cfg_kw)
    t.s = types.SimpleNamespace(parts=parts, goals=[], table_z=-0.187)
    t.grasp_kind = grasp_kind
    return t


def _part(name: str, kit_id: str) -> PartState:
    return PartState(name=name, kit_id=kit_id, pos=np.zeros(3), R=np.eye(3), pose_class="flat")


def test_default_off_and_env_toggle(monkeypatch):
    monkeypatch.delenv("RC_TRAY_DIRECT", raising=False)
    assert TeacherConfig().tray_direct is False
    monkeypatch.setenv("RC_TRAY_DIRECT", "1")
    assert TeacherConfig().tray_direct is True
    monkeypatch.setenv("RC_TRAY_DIRECT", "0")
    assert TeacherConfig().tray_direct is False


def test_vendored_copy_has_the_flag(monkeypatch):
    monkeypatch.syspath_prepend(str(SUB))
    import ghost.fastener_teacher as gft
    importlib.reload(gft)
    monkeypatch.delenv("RC_TRAY_DIRECT", raising=False)
    assert gft.TeacherConfig().tray_direct is False
    monkeypatch.setenv("RC_TRAY_DIRECT", "1")
    assert gft.TeacherConfig().tray_direct is True


def test_scope():
    parts = {
        "b30": _part("b30", "bolt_m30x100"),
        "n30": _part("n30", "nut_m30"),
        "n12": _part("n12", "nut_m12"),
        "w16": _part("w16", "washer_m16"),
    }
    off = _teacher(parts)
    assert not off._tray_direct_ok("b30")
    on = _teacher(parts, tray_direct=True)
    assert on._tray_direct_ok("b30") and on._tray_direct_ok("n30")
    assert not on._tray_direct_ok("b30", "standing")      # a pose goal is measured: keep the lowered placement
    assert not on._tray_direct_ok("n12")                  # small parts keep the staged release
    assert on._tray_direct_ok("w16") == (not on._small("w16"))
    assert not on._tray_direct_ok("missing")
    assert not _teacher(parts, grasp_kind="coaxial", tray_direct=True)._tray_direct_ok("b30")


def test_wob_fast_down_and_press_fast_flags(monkeypatch):
    for env, attr in (("RC_WOB_FAST_DOWN", "wob_fast_down"), ("RC_PRESS_FAST", "press_fast")):
        monkeypatch.delenv(env, raising=False)
        assert getattr(TeacherConfig(), attr) is False
        monkeypatch.setenv(env, "1")
        assert getattr(TeacherConfig(), attr) is True
        monkeypatch.delenv(env)
    assert TeacherConfig().wob_fast_down_v == 0.25


def test_press_fast_shortens_the_press():
    def run(fast: bool):
        t = Teacher.__new__(Teacher)
        t.cfg = TeacherConfig(press_fast=fast)
        t.trace = types.SimpleNamespace(phases=[], events=[])
        log = []
        t._set_phase = lambda p: None
        t.gripper = lambda *a, **k: iter(())
        t.r = types.SimpleNamespace(reach_for_gap=lambda g: 0.0, gap=lambda: 0.0, pad_half=np.zeros(3))
        t.site_cmd = lambda: (np.zeros(3), np.eye(3))
        t._topdown_R = lambda y, p=None: np.eye(3)
        t.go_high = lambda g, p, R: (log.append(("above", round(float(p[2]), 4))), iter(()))[1]
        t.move = lambda *a, **k: iter(())
        t.descend_watch = lambda *a, **k: iter(())
        t.hold = lambda n, g=None: (log.append(("hold", n)), iter(()))[1]
        t.lift = lambda dz=0.10, **k: (log.append(("lift", dz)), iter(()))[1]
        list(t.press_head("b", np.zeros(2), 0.0))
        return log

    assert run(False) == [("above", 0.03), ("hold", 3), ("lift", 0.05)]
    assert run(True) == [("above", 0.015), ("hold", 2), ("lift", 0.02)]


def test_v_near_env(monkeypatch):
    monkeypatch.delenv("RC_V_NEAR", raising=False)
    assert TeacherConfig().v_near == 0.30
    monkeypatch.setenv("RC_V_NEAR", "0.45")
    assert TeacherConfig().v_near == 0.45
    assert TeacherConfig(v_near=0.2).v_near == 0.2
