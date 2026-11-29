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
