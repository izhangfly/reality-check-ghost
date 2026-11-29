"""RC_WASHER_SEAT_RELEASE (default off): a washer on a standing bolt stays closed until its underside is on
the bearing face, opens first to OD + 1.5 mm, unloads, then opens fully. The off path is the old release."""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from rc.oracle import fastener_teacher as ft
from rc.oracle.fastener_state import KIT, PartState, rotation_from_axis


def test_flag_default_off(monkeypatch):
    monkeypatch.delenv("RC_WASHER_SEAT_RELEASE", raising=False)
    c = ft.TeacherConfig()
    assert c.washer_seat_release is False
    t = type("T", (), {"cfg": c})()
    assert ft.Teacher._seat_release_on(t) is False
    monkeypatch.setenv("RC_WASHER_SEAT_RELEASE", "0")
    assert ft.Teacher._seat_release_on(t) is False
    monkeypatch.setenv("RC_WASHER_SEAT_RELEASE", "1")
    assert ft.Teacher._seat_release_on(t) is True
    monkeypatch.delenv("RC_WASHER_SEAT_RELEASE")
    t.cfg = ft.TeacherConfig(washer_seat_release=True)
    assert ft.Teacher._seat_release_on(t) is True


def _scene(washer_z: float):
    bolt = PartState(
        "bolt", "bolt_m16x50", np.array([0.5, 0.0, 0.03]),
        rotation_from_axis("bolt", np.array([0.0, 0.0, -1.0])), pose_class="standing")
    washer = PartState(
        "washer", "washer_m16", np.array([0.5, 0.0, washer_z]),
        rotation_from_axis("washer", np.array([0.0, 0.0, 1.0])), pose_class="flat")
    t = type("T", (), {})()
    t.s = type("S", (), {"parts": {"bolt": bolt, "washer": washer}})()
    t.pose = lambda name: (t.s.parts[name].pos.copy(), t.s.parts[name].R.copy())
    t._bearing_face_z = lambda base: ft.Teacher._bearing_face_z(t, base)
    t._seat_release_on = lambda: ft.Teacher._seat_release_on(t)
    return t, bolt


def test_on_face_is_the_bearing_face():
    # standing M16: bearing face at z = 0.03 - under_head_x (0.02) = 0.01; washer half-thickness 1.5 mm
    face = 0.01
    seated_z = face + 0.5 * KIT["washer_m16"].thickness
    t, _bolt = _scene(seated_z)
    assert ft.Teacher._washer_on_face(t, "washer", "bolt")
    high, _b = _scene(seated_z + 0.003)
    assert not ft.Teacher._washer_on_face(high, "washer", "bolt")
    assert ft.Teacher._bearing_face_z(t, "bolt") == pytest.approx(face)


def test_aim_stays_2mm_clear_unless_the_flag_is_on(monkeypatch):
    monkeypatch.delenv("RC_WASHER_SEAT_RELEASE", raising=False)
    t, bolt = _scene(0.02)
    seen = {}

    def place_flat(name, c, **_kw):
        seen["z"] = float(c[2])
        if False:
            yield None

    t.cfg = ft.TeacherConfig()
    t.measure_hold = lambda _name: None
    t.inhand_reliable = True
    t._place_flat = place_flat
    t._pressed = set()
    t._base_look = {}
    face = float(bolt.point(bolt.kit.under_head_x)[2])
    list(ft.Teacher.place_washer_on_bolt(t, "washer", "bolt"))
    assert seen["z"] == pytest.approx(face + 0.5 * KIT["washer_m16"].thickness + 0.002)
    monkeypatch.setenv("RC_WASHER_SEAT_RELEASE", "1")
    list(ft.Teacher.place_washer_on_bolt(t, "washer", "bolt"))
    assert seen["z"] == pytest.approx(face + 0.5 * KIT["washer_m16"].thickness - ft._SEAT_INTO)


def test_seat_release_cracks_unloads_then_opens_fully():
    events = []
    t = type("T", (), {})()
    t.cfg = ft.TeacherConfig(release_wait=2)
    t.held = "washer"
    t.step = 40
    t.trace = type("Tr", (), {"events": []})()
    t.r = type("R", (), {"grip_for_gap": staticmethod(lambda gap: round(gap, 5))})()
    t._set_phase = lambda phase: events.append(("phase", phase))

    def gripper(g, max_steps=25, min_steps=3):
        events.append(("grip", g))
        yield ("grip", g)

    def move(target, v, **kw):
        events.append(("lift", float(target[0][2]), kw.get("grip")))
        yield ("move",)

    def release(width, back, n_wait=6):
        events.append(("full", width, float(back[2]), n_wait))
        yield ("full",)

    t.gripper = gripper
    t.move = move
    t.release = release
    t.site_cmd = lambda: (np.array([0.1, 0.2, 0.30]), np.eye(3))
    kit = KIT["washer_m16"]
    list(ft.Teacher._washer_seat_release(t, "washer", kit, np.array([0.0, 0.0, 0.05])))
    assert events[0] == ("phase", "release:washer")
    assert events[1] == ("grip", round(kit.outer_diameter + ft._SEAT_CRACK, 5))
    assert events[2][0] == "lift"
    assert events[2][1] == pytest.approx(0.30 + ft._SEAT_LIFT)
    assert events[2][2] == events[1][1]
    assert events[3] == ("full", kit.width, 0.05, 2)
    assert ft._SEAT_CRACK == pytest.approx(0.0015)
    assert ft._SEAT_LIFT == pytest.approx(0.0015)


def test_off_path_still_calls_the_plain_release():
    src = inspect.getsource(ft.Teacher._place_flat)
    assert "not seat_rel or self._washer_on_face(name, base)" in src
    assert (
        "yield from self.release(g.width, back=np.array([0, 0, release_up]), "
        "n_wait=self.cfg.release_wait)"
    ) in src
    aim = inspect.getsource(ft.Teacher.place_washer_on_bolt)
    assert "0.5 * g.thickness + 0.002" in aim
