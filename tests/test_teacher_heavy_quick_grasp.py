"""RC_HEAVY_QUICK_GRASP (default off): M24/M30 bolts to the tray and M24/M30/M36 nuts descend at 0.20 m/s,
close in 9 steps and lift at 0.25 m/s. Bolts into holes, M16 parts and washers stay on the normal grasp."""
import os
import types

import numpy as np

from rc.oracle.fastener_state import HOLE, KIT, POCKET, TRAY
from rc.oracle.fastener_teacher import Teacher, TeacherConfig


def _part(kit_id: str):
    return types.SimpleNamespace(kit_id=kit_id, kit=KIT[kit_id])


def _teacher(kit_id: str = "bolt_m30x100", **cfg):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(**cfg)
    t._hq = False
    t.s = types.SimpleNamespace(parts={"p": _part(kit_id)})
    return t


def _seat(kind):
    return None if kind is None else types.SimpleNamespace(kind=kind)


def test_flag_default_off():
    assert TeacherConfig().heavy_quick_grasp is False
    t = _teacher()
    assert not t._heavy_quick_enabled()
    assert not t._heavy_quick("p", _seat(TRAY))
    assert not t._hq_now()


def test_env_enables_without_the_config_field(monkeypatch):
    monkeypatch.setenv("RC_HEAVY_QUICK_GRASP", "1")
    t = _teacher()
    assert t._heavy_quick_enabled()
    assert t._heavy_quick("p", _seat(TRAY))
    monkeypatch.setenv("RC_HEAVY_QUICK_GRASP", "0")
    assert not _teacher()._heavy_quick("p", _seat(TRAY))


def test_scope_bolts_tray_only_and_large_nuts():
    t = _teacher(heavy_quick_grasp=True)
    tray, hole, pocket = _seat(TRAY), _seat(HOLE), _seat(POCKET)
    for kid in ("bolt_m24x70", "bolt_m30x100"):
        t.s.parts["p"] = _part(kid)
        assert t._heavy_quick("p", tray)
        assert not t._heavy_quick("p", hole)
        assert not t._heavy_quick("p", pocket)
        assert not t._heavy_quick("p", None)
    t.s.parts["p"] = _part("bolt_m16x50")
    assert not t._heavy_quick("p", tray)
    for kid in ("nut_m24", "nut_m30", "nut_m36"):
        t.s.parts["p"] = _part(kid)
        assert t._heavy_quick("p", pocket)
        assert t._heavy_quick("p", tray)
    for kid in ("nut_m12", "nut_m16", "nut_m20", "washer_m16", "washer_m33"):
        t.s.parts["p"] = _part(kid)
        assert not t._heavy_quick("p", tray)
        assert not t._heavy_quick("p", pocket)


def _drive(t):
    moves, grips, lifts = [], [], []
    t.platform = "sim"
    t.src = types.SimpleNamespace(inhand_reliable=True)
    t.preshape = lambda w: 0.4
    t._set_phase = lambda name: None
    t._gm_active = lambda: False
    t._look_open = lambda name: False
    t._onedge_abort_now = lambda name: False
    t.go_high = lambda *a, **k: iter(())
    t.move = lambda target, v, **k: moves.append(v) or iter(())
    t.gripper = lambda g, max_steps=25, min_steps=3: grips.append((max_steps, min_steps)) or iter(())
    t.hold = lambda *a, **k: iter(())
    t.r = types.SimpleNamespace(grip_for_gap=lambda w: float(w))
    R = np.eye(3)
    for _ in t._grasp_at("p", np.zeros(3), R, 0.03, np.array([0.0, 0.0, -1.0])):
        pass
    real_lift = Teacher.lift

    def lift(self, dz=0.10, v=None, back=None):
        lifts.append(v)
        return iter(())

    t.lift = types.MethodType(lift, t)
    return moves, grips, lifts


def test_grasp_speeds_when_armed():
    t = _teacher("nut_m30", heavy_quick_grasp=True)
    t._hq = True
    moves, grips, _ = _drive(t)
    assert moves[-1] == 0.20
    assert grips == [(9, 9)]


def test_grasp_unchanged_when_not_armed():
    t = _teacher("bolt_m16x50")
    moves, grips, _ = _drive(t)
    assert moves[-1] == t.cfg.v_near
    assert grips == [(30, 3)]


def test_lift_speed_only_while_armed():
    t = _teacher("bolt_m24x70", heavy_quick_grasp=True)
    t.grip = 0.0
    t.site_cmd = lambda: (np.zeros(3), np.eye(3))
    seen = []
    t.move = lambda target, v, **k: seen.append(v) or iter(())
    t._hq = False
    list(t.lift(0.06))
    t._hq = True
    list(t.lift(0.06, v=0.25))
    assert seen == [t.cfg.v_near, 0.25]
    assert os.environ.get("RC_HEAVY_QUICK_GRASP", "") != "1"
