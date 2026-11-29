"""Unit tests for RC_FAST_CONTACT (default OFF = bit-identical; bolts & flat non-small nuts only; washers untouched)."""
from __future__ import annotations

import importlib
import types
from pathlib import Path

import numpy as np

from rc.oracle.fastener_state import HOLE, PartState
from rc.oracle.fastener_teacher import Teacher, TeacherConfig

SUB = Path(__file__).resolve().parents[1] / "submission" / "teacher"


def _stub_teacher(parts: dict, goals: list | None = None, **cfg_kw):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(**cfg_kw)
    t.s = types.SimpleNamespace(parts=parts, goals=goals or [], table_z=-0.187)
    t.alias = {}
    t._picked_state = "flat"
    t._held_onedge = None
    t._oe_now = None
    t.grasp_kind = ""
    t._soft_close = None
    t._soft_gap = None
    t._hold_read = None
    t.placed = {}
    t.step = 0
    t.grip = 1.0
    t.held = None
    t.T_sp = (np.zeros(3), np.eye(3))
    t.trace = types.SimpleNamespace(phases=[], events=[], attempts={})
    t.src = types.SimpleNamespace(hint=lambda *a: None, inhand_reliable=True)
    t._goal_done = lambda g: False
    t._pose_path_safe = lambda p, R: True
    t.part_from_site = lambda *a: (np.zeros(3), np.eye(3))
    t.site_cmd = lambda: (np.zeros(3), np.eye(3))
    t.r = types.SimpleNamespace(
        grip_for_gap=lambda w: float(w),
        gap=lambda: 0.10,
        site_live=lambda: (np.zeros(3), np.eye(3)),
        joint_pos=lambda: np.zeros(6),
        joint_vel=lambda: np.zeros(6),
    )
    return t


def _part(name: str, kit_id: str, pose_class: str = "flat") -> PartState:
    return PartState(name=name, kit_id=kit_id, pos=np.zeros(3), R=np.eye(3), pose_class=pose_class)


def test_default_off_and_env_toggle(monkeypatch):
    monkeypatch.delenv("RC_FAST_CONTACT", raising=False)
    assert TeacherConfig().fast_contact is True     # stack-13: default on
    monkeypatch.setenv("RC_FAST_CONTACT", "0")
    assert TeacherConfig().fast_contact is False
    monkeypatch.setenv("RC_FAST_CONTACT", "")
    assert TeacherConfig().fast_contact is False
    monkeypatch.setenv("RC_FAST_CONTACT", "1")
    assert TeacherConfig().fast_contact is True

    monkeypatch.syspath_prepend(str(SUB))
    import ghost.fastener_teacher as gft
    importlib.reload(gft)
    monkeypatch.setenv("RC_FAST_CONTACT", "0")
    assert gft.TeacherConfig().fast_contact is False
    monkeypatch.setenv("RC_FAST_CONTACT", "1")
    assert gft.TeacherConfig().fast_contact is True
    monkeypatch.setenv("RC_FAST_CONTACT", "0")


def test_scope_bolts_and_flat_nuts_only():
    parts = {
        "b16": _part("b16", "bolt_m16x50", "lying"),
        "b30": _part("b30", "bolt_m30x100", "lying"),
        "n30": _part("n30", "nut_m30", "flat"),
        "n16": _part("n16", "nut_m16", "flat"),
        "n12": _part("n12", "nut_m12", "flat"),       # small / soft-closed
        "w16": _part("w16", "washer_m16", "flat"),
        "w33": _part("w33", "washer_m33", "flat"),
    }
    t_off = _stub_teacher(parts, fast_contact=False)
    assert all(not t_off._fast_contact_ok(k) for k in parts)

    t = _stub_teacher(parts, fast_contact=True)
    assert t._fast_contact_ok("b16") is True
    assert t._fast_contact_ok("b30") is True
    assert t._fast_contact_ok("n30") is True
    assert t._fast_contact_ok("n16") is True
    assert t._fast_contact_ok("n12") is False
    assert t._fast_contact_ok("w16") is False
    assert t._fast_contact_ok("w33") is False

    t._picked_state = "on_edge"
    assert t._fast_contact_ok("n30") is False
    t._picked_state = "flat"
    t._held_onedge = "n30"
    assert t._fast_contact_ok("n30") is False
    t._held_onedge = None
    t._oe_now = "n30"
    assert t._fast_contact_ok("n30") is False


def test_fast_release_bolt_vs_last_goal_vs_washer():
    g1 = types.SimpleNamespace(part="b16")
    g2 = types.SimpleNamespace(part="n30")
    parts = {
        "b16": _part("b16", "bolt_m16x50", "lying"),
        "w33": _part("w33", "washer_m33", "flat"),
    }

    # Bolt with another open goal -> open_clear 0.008, wait 0, smooth v_near back-off
    t = _stub_teacher(parts, goals=[g1, g2], fast_contact=True)
    t.held = "b16"
    gaps = iter([0.033, 0.036])
    t.r.gap = lambda: next(gaps)
    emits, holds, moves = [], [], []
    t._emit = lambda dq, grip: (emits.append(grip), iter(()))[1]
    t.hold = lambda n, grip=None: (holds.append(n), iter(()))[1]
    t.move = lambda tgt, v, **kw: (moves.append(v), iter(()))[1]
    list(t.release(0.024, back=np.array([0.0, 0.0, 0.06]), n_wait=4))
    assert len(emits) == 2              # broke at i=1 when gap 0.033 >= 0.024 + 0.008
    assert holds == [0]                 # n_wait=0 because n30 is still open
    assert moves == [t.cfg.v_near]

    # Bolt as last open goal -> open_clear 0.008, keeps n_wait=4, smooth v_near back-off
    t2 = _stub_teacher(parts, goals=[g1], fast_contact=True)
    t2.held = "b16"
    gaps2 = iter([0.033, 0.036])
    t2.r.gap = lambda: next(gaps2)
    holds2, moves2 = [], []
    t2._emit = lambda dq, grip: iter(())
    t2.hold = lambda n, grip=None: (holds2.append(n), iter(()))[1]
    t2.move = lambda tgt, v, **kw: (moves2.append(v), iter(()))[1]
    list(t2.release(0.024, back=np.array([0.0, 0.0, 0.06]), n_wait=4))
    assert holds2 == [4]
    assert moves2 == [t2.cfg.v_near]

    # Washer (guided=True) -> completely untouched
    t3 = _stub_teacher(parts, goals=[types.SimpleNamespace(part="w33"), g2], fast_contact=True)
    t3.held = "w33"
    grips3, holds3, moves3 = [], [], []
    t3._emit = lambda dq, grip: (grips3.append(round(float(grip), 5)), iter(()))[1]
    t3.hold = lambda n, grip=None: (holds3.append(n), iter(()))[1]
    t3.move = lambda tgt, v, **kw: (moves3.append(v), iter(()))[1]
    list(t3.release(0.060, back=np.array([0.0, 0.0, 0.06]), n_wait=2, guided=True))
    assert round(0.060 + t3.cfg.release_guide_gap, 5) in grips3
    assert holds3 == [t3.cfg.release_guide_wait, 2]
    assert moves3 == [t3.cfg.v_near]

    # Flag off -> bolt uses full gripper() + keeps n_wait=4
    t4 = _stub_teacher(parts, goals=[g1, g2], fast_contact=False)
    t4.held = "b16"
    gripper_calls, holds4 = [], []
    t4.gripper = lambda g, max_steps=25, min_steps=3: (gripper_calls.append(g), iter(()))[1]
    t4.hold = lambda n, grip=None: (holds4.append(n), iter(()))[1]
    t4.move = lambda tgt, v, **kw: iter(())
    list(t4.release(0.024, back=np.array([0.0, 0.0, 0.06]), n_wait=4))
    assert len(gripper_calls) == 1
    assert holds4 == [4]


def test_place_hole_try0_speed_and_retry_fallback():
    b = _part("b16", "bolt_m16x50", "lying")
    seat = types.SimpleNamespace(seat_id="h0", kind=HOLE, xy=np.array([0.5, 0.0]), top_z=0.115, radius=0.010, chamfer=0.002)

    def run_hole(fc: bool):
        t = _stub_teacher({"b16": b}, fast_contact=fc)
        t.held = "b16"
        t.grasp_kind = "head"
        t.s.fixture = types.SimpleNamespace(yaw=0.0, x=0.0, y=0.0)
        t.measure_hold = lambda name: None
        t.orient_part = lambda *a, **k: (np.eye(3), np.eye(3))
        t.carry_to = lambda *a, **k: iter(())
        t.align_part_xy = lambda *a, **k: iter(())
        t.pad_low_z_free = lambda *a, **k: 0.25
        t.release = lambda *a, **k: iter(())
        t.pose = lambda name: (np.array([0.5, 0.0, 0.14]), np.eye(3))
        t._insert_stalled = {}
        t.out_of_time = lambda: False
        t.move = lambda *a, **k: iter(())
        desc_vs = []

        def fake_dw(tgt, v, *a, **k):
            desc_vs.append(v)
            t.last_descend = len(desc_vs) >= 2
            return iter(())

        t.descend_watch = fake_dw
        list(t.place_hole("b16", seat))
        return desc_vs

    assert run_hole(False) == [0.06, 0.06]
    assert run_hole(True) == [0.10, 0.06]
