"""nut_inhand_y (default 0 = off): a nut going into a pocket gets a held-part offset along the site y (sim, camera)."""
from types import SimpleNamespace

import numpy as np

from rc.oracle.fastener_state import KIT
from rc.oracle.fastener_teacher import Teacher, TeacherConfig


def _teacher(kit_id: str, reliable: bool = False, platform: str = "sim", **cfg):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(**cfg)
    t.src = SimpleNamespace(inhand_reliable=reliable)
    t.platform = platform
    t.step = 7
    t.trace = SimpleNamespace(events=[])
    t.s = SimpleNamespace(parts={"p": SimpleNamespace(kit=KIT[kit_id])})
    t.T_sp = (np.array([0.001, 0.002, 0.003]), np.eye(3))
    return t


def test_default_is_off_and_leaves_the_held_frame_alone():
    assert TeacherConfig().nut_inhand_y == 0.0
    t = _teacher("nut_m24")
    before = t.T_sp
    assert t._nut_inhand_shift("p") is False
    assert t.T_sp is before and not t.trace.events


def test_on_shifts_site_y_once_per_grasp():
    t = _teacher("nut_m24", nut_inhand_y=0.00068)
    assert t._nut_inhand_shift("p") is True
    np.testing.assert_allclose(t.T_sp[0], [0.001, 0.00268, 0.003])
    assert t._nut_inhand_shift("p") is False            # same grasp: not twice
    np.testing.assert_allclose(t.T_sp[0], [0.001, 0.00268, 0.003])
    t.T_sp = (np.zeros(3), np.eye(3))                   # a new grasp makes a new frame
    assert t._nut_inhand_shift("p") is True
    np.testing.assert_allclose(t.T_sp[0], [0.0, 0.00068, 0.0])


def test_not_on_truth_state_the_real_arm_other_shapes_or_other_kits():
    assert _teacher("nut_m24", reliable=True, nut_inhand_y=0.00068)._nut_inhand_shift("p") is False
    assert _teacher("nut_m24", platform="real", nut_inhand_y=0.00068)._nut_inhand_shift("p") is False
    assert _teacher("washer_m16", nut_inhand_y=0.00068)._nut_inhand_shift("p") is False
    assert _teacher("nut_m24", nut_inhand_y=0.00068, nut_inhand_kits="nut_m30")._nut_inhand_shift("p") is False
    assert _teacher("nut_m30", nut_inhand_y=0.00068, nut_inhand_kits="nut_m30")._nut_inhand_shift("p") is True
