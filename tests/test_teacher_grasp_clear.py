"""grasp_clear_fixture: a top-down grasp of a flat washer / nut next to the fixture turns about the vertical so
neither finger comes down on the fixture footprint (the sweep's 'descend stalls on the block' miss loop)."""
import math
from types import SimpleNamespace

import numpy as np

from rc.oracle import fastener_teacher as ft
from rc.oracle.fastener_geom import frame

DOWN = np.array([0.0, 0.0, -1.0])


def _teacher(on: bool = True):
    cfg = ft.TeacherConfig()
    cfg.grasp_clear_fixture = on
    fixture = SimpleNamespace(x=0.60, y=0.00, yaw=0.0, half_footprint=(0.10, 0.17))   # block edge at y = -0.17
    t = SimpleNamespace(cfg=cfg, s=SimpleNamespace(fixture=fixture, table_z=0.0), r=SimpleNamespace(pad_half=(0.011, 0.02, 0.004)),
                        phase="approach:p0", step=0, trace=SimpleNamespace(events=[]))
    t._finger_clearance = lambda p, c, g: ft.Teacher._finger_clearance(t, p, c, g)
    t._wrist_margin = lambda R, p=None: 1.0
    return t


def test_default_off():
    assert ft.TeacherConfig().grasp_clear_fixture is False


def test_clearance_sign():
    t = _teacher()
    p = np.array([0.60, -0.20, 0.0])                  # 3 cm in front of the block edge
    toward = ft.Teacher._finger_clearance(t, p, np.array([0.0, 1.0, 0.0]), 0.059)   # closing toward the block
    along = ft.Teacher._finger_clearance(t, p, np.array([1.0, 0.0, 0.0]), 0.059)    # closing along the edge
    assert toward < 0 < along


def test_turns_only_when_a_finger_is_over_the_fixture():
    t = _teacher()
    p = np.array([0.60, -0.20, 0.0])
    Rs = frame(z=DOWN, y=np.array([0.0, 1.0, 0.0]))
    R = ft.Teacher._clear_R(t, "p0", p, Rs, 0.059, math.pi)
    assert abs(float(R[:, 1] @ np.array([0.0, 1.0, 0.0]))) < 0.3          # now closes roughly along the edge
    assert any("grasp turned" in e for e in t.trace.events)
    t2 = _teacher()
    far = np.array([0.60, -0.40, 0.0])                # 23 cm from the block: unchanged
    assert ft.Teacher._clear_R(t2, "p0", far, Rs, 0.059, math.pi) is Rs and not t2.trace.events
    t4 = _teacher()
    on_block = np.array([0.60, -0.10, 0.0])           # inside the footprint (on the block / in a seat): no turn
    assert ft.Teacher._clear_R(t4, "p0", on_block, Rs, 0.059, math.pi) is Rs and not t4.trace.events
    t3 = _teacher(on=False)
    assert ft.Teacher._clear_R(t3, "p0", p, Rs, 0.059, math.pi) is Rs


def test_nut_turns_keep_flats_on_the_pads():
    t = _teacher()
    p = np.array([0.60, -0.20, 0.0])
    Rs = frame(z=DOWN, y=np.array([0.0, 1.0, 0.0]))
    R = ft.Teacher._clear_R(t, "p0", p, Rs, 0.040, math.pi / 3)
    ang = math.degrees(math.acos(max(-1.0, min(1.0, abs(float(R[:, 1] @ Rs[:, 1]))))))
    assert min(abs(ang - 60.0), abs(ang - 0.0)) < 1e-6 and ang > 1.0     # a 60-deg multiple (flats on the pads)
