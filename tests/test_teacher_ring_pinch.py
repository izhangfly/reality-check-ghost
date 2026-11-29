"""`ring_pinch` (RC_RING_PINCH): a fully closed washer held by one ring wall (a pad down its bore) is picked again."""
from __future__ import annotations

from types import SimpleNamespace

from rc.oracle.fastener_state import KIT
from rc.oracle.fastener_teacher import TOUCH_GAP, Teacher, TeacherConfig, Trace


def _teacher(kit_id, gap, on=True, soft=None, platform="sim"):
    cfg = TeacherConfig()
    cfg.ring_pinch = on
    t = SimpleNamespace(cfg=cfg, platform=platform, _soft_close=soft, trace=Trace(), step=7,
                        s=SimpleNamespace(parts={"w": SimpleNamespace(kit=KIT[kit_id])}),
                        r=SimpleNamespace(gap=lambda: gap), touch_expected=Teacher.touch_expected)
    return t


def test_default_is_off(monkeypatch):
    monkeypatch.delenv("RC_RING_PINCH", raising=False)
    assert TeacherConfig().ring_pinch is False
    assert Teacher.ring_pinched(_teacher("washer_m33", 0.010, on=False), "w") is False


def test_wall_gap_is_a_pinch_once_per_part():
    t = _teacher("washer_m33", 0.012)            # wall = (60 - 34) / 2 = 13 mm
    assert Teacher.ring_pinched(t, "w") is True
    assert "ring wall" in t.trace.events[-1]
    assert Teacher.ring_pinched(t, "w") is False  # the second time the touch check decides
    assert len(t.trace.events) == 1


def test_a_proper_hold_is_not_a_pinch():
    t = _teacher("washer_m33", TOUCH_GAP[("washer_m33", "")])
    assert Teacher.ring_pinched(t, "w") is False
    assert Teacher.ring_pinched(_teacher("washer_m33", 0.0155), "w") is False   # over wall + 2 mm
    assert not t.trace.events


def test_soft_closed_washers_other_shapes_and_the_real_gripper_are_skipped():
    assert Teacher.ring_pinched(_teacher("washer_m16", 0.004, soft=0.3), "w") is False
    assert Teacher.ring_pinched(_teacher("nut_m30", 0.004), "w") is False
    assert Teacher.ring_pinched(_teacher("washer_m33", 0.012, platform="real"), "w") is False
    assert Teacher.ring_pinched(_teacher("washer_m33", 0.012), "missing") is False
