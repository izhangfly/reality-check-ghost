"""Issue #168: onedge_grasp (flag, default off). A small nut read ON EDGE with a tray goal is grasped on edge (pads
across its thickness, closing along its axis) instead of being pushed over. No engine."""
import math
import types

import numpy as np

from rc.oracle.fastener_state import KIT, TRAY, HOLE
from rc.oracle.fastener_teacher import Teacher, TeacherConfig, frame


def _teacher(**cfg):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(**cfg)
    t._oe_grasps = {}
    axis = np.array([math.cos(0.3), math.sin(0.3), 0.0])          # on edge: the nut axis lies flat
    part = types.SimpleNamespace(R=frame(z=axis, x=np.array([0.0, 0.0, 1.0])))
    t.s = types.SimpleNamespace(parts={"p1": part})
    return t


def test_flag_default_off():
    c = TeacherConfig()
    assert c.onedge_grasp is True          # sub12n build: on (#175)
    assert c.onedge_grasp_max_af >= KIT["nut_m20"].across_flats > KIT["nut_m16"].across_flats
    assert c.onedge_grasp_max_af < KIT["nut_m24"].across_flats
    assert _teacher()._onedge_grasp_ok("p1", KIT["nut_m12"], types.SimpleNamespace(kind=TRAY), "on_edge")   # on in the sub12n build


def test_only_small_on_edge_nuts_to_the_tray():
    t = _teacher(onedge_grasp=True)
    tray, hole = types.SimpleNamespace(kind=TRAY), types.SimpleNamespace(kind=HOLE)
    for kid in ("nut_m12", "nut_m16", "nut_m20"):
        assert t._onedge_grasp_ok("p1", KIT[kid], tray, "on_edge")
    assert not t._onedge_grasp_ok("p1", KIT["nut_m24"], tray, "on_edge")      # pocket sizes: push as before
    assert not t._onedge_grasp_ok("p1", KIT["nut_m12"], tray, "flat")
    assert not t._onedge_grasp_ok("p1", KIT["nut_m12"], hole, "on_edge")
    assert not t._onedge_grasp_ok("p1", KIT["nut_m12"], None, "on_edge")
    assert not t._onedge_grasp_ok("p1", KIT["washer_m12"], tray, "on_edge")


def test_cap_and_unknown_axis():
    t = _teacher(onedge_grasp=True, onedge_grasp_max=2)
    tray = types.SimpleNamespace(kind=TRAY)
    t._oe_grasps["p1"] = 2
    assert not t._onedge_grasp_ok("p1", KIT["nut_m12"], tray, "on_edge")     # then the push path
    t._oe_grasps["p1"] = 0
    t.s.parts["p1"].R = np.eye(3)                                            # axis vertical: not on edge after all
    assert not t._onedge_grasp_ok("p1", KIT["nut_m12"], tray, "on_edge")
