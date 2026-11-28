"""touch_onedge (issue #116): a touch reject that a wanted nut held ON EDGE explains gives the nut's axis."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from rc.oracle.fastener_state import KIT, PartState
from rc.oracle.fastener_teacher import Teacher, TeacherConfig


class _Robot:
    def __init__(self, gap: float, closing=(1.0, 0.0)):
        self._gap = gap
        self.arm = None
        R = np.eye(3)
        R[:, 1] = [closing[0], closing[1], 0.0]
        R[:, 2] = [0.0, 0.0, -1.0]
        R[:, 0] = np.cross(R[:, 1], R[:, 2])
        self._R = R

    def gap(self) -> float:
        return self._gap

    def site_live(self):
        return np.array([0.8, -0.1, 0.2]), self._R


def _teacher(gap: float, parts: dict[str, str] | None = None, closing=(1.0, 0.0)) -> Teacher:
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(touch_onedge=True)
    t.r = _Robot(gap, closing)
    t.platform = "sim"
    parts = parts or {"nut": "nut_m30"}
    t.s = SimpleNamespace(parts={n: PartState(n, k, np.zeros(3), np.eye(3)) for n, k in parts.items()})
    return t


def test_default_off_in_sub8():
    assert TeacherConfig().touch_onedge is False and TeacherConfig().touch_head_keep is False  # touch_v2 instead


def test_thickness_hold_gives_the_closing_axis():
    # census: an on-edge M30 closed across its 25.6 mm thickness reads ~15.6 mm ("touch reads nut_m20")
    ax = _teacher(0.0156, closing=(0.0, 1.0)).touch_onedge_axis("nut", "nut_m30", "nut_m20")
    assert ax is not None and abs(abs(ax[1]) - 1.0) < 1e-9


def test_face_hold_gives_the_axis_across_the_pads():
    # census: an on-edge M30 closed across its face reads ~44.9 mm ("touch reads nut_m36")
    ax = _teacher(0.0449, closing=(0.0, 1.0)).touch_onedge_axis("nut", "nut_m30", "nut_m36")
    assert ax is not None and abs(abs(ax[0]) - 1.0) < 1e-9


def test_a_part_of_the_measured_size_in_the_scene_is_a_label_swap_not_an_edge():
    t = _teacher(0.0449, parts={"nut": "nut_m30", "other": "nut_m36"})
    assert t.touch_onedge_axis("nut", "nut_m30", "nut_m36") is None


def test_flat_reading_and_far_readings_are_not_edges():
    from rc.oracle.fastener_teacher import TOUCH_GAP
    assert _teacher(TOUCH_GAP[("nut_m30", "")]).touch_onedge_axis("nut", "nut_m30", "nut_m36") is None
    assert _teacher(0.060).touch_onedge_axis("nut", "nut_m30", "nut_m36") is None
    assert _teacher(0.0050).touch_onedge_axis("nut", "nut_m30", "nut_m16") is None


def test_only_nuts():
    t = _teacher(0.0156, parts={"b": "bolt_m16x50"})
    assert t.touch_onedge_axis("b", "bolt_m16x50", "bolt_m24x70") is None
    assert KIT["bolt_m16x50"].shape == "bolt"


def test_touch_head_keep_lone_bolt_head_reading():
    # census: the only bolt (M24) on a shank grasp read 31.5 mm = its head reading ("touch reads bolt_m30x100")
    t = _teacher(0.0315, parts={"b": "bolt_m24x70"})
    t.grasp_kind = ""
    assert TeacherConfig().touch_head_keep is False
    assert t.touch_other_hold("b", "bolt_m24x70")
    t2 = _teacher(0.0315, parts={"b": "bolt_m24x70", "c": "bolt_m16x50"})
    t2.grasp_kind = ""
    assert not t2.touch_other_hold("b", "bolt_m24x70")      # another bolt: could be the decoy
    t3 = _teacher(0.0200, parts={"b": "bolt_m24x70"})
    t3.grasp_kind = ""
    assert not t3.touch_other_hold("b", "bolt_m24x70")
