"""touch_bolt_retry: a bolt's first disagreeing touch read that is the wanted kit's other hold, or no bolt's own
reading (a bad hold), is re-looked and re-grasped instead of rejected at once."""
from __future__ import annotations

from types import SimpleNamespace

from rc.oracle.fastener_teacher import Teacher, TeacherConfig


def _teacher(gap: float, kind: str = "shank") -> Teacher:
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(touch_bolt_retry=True)
    t.r = SimpleNamespace(gap=lambda: gap)
    t.platform = "sim"
    t.grasp_kind = kind
    return t


def test_default_off():
    assert TeacherConfig().touch_bolt_retry is False


def test_m16_head_read_on_a_shank_grasp_is_ambiguous():
    # an M16 closed on its head (14.27 mm) reads like an M24 shank (13.78 mm): the census / b&n eval signature
    assert _teacher(0.0142)._touch_bolt_ambiguous("bolt_m16x50")
    assert _teacher(0.0143)._touch_bolt_ambiguous("bolt_m16x50")


def test_between_kit_values_is_a_bad_hold():
    for gap in (0.0064, 0.0092, 0.0122, 0.0285):
        assert _teacher(gap)._touch_bolt_ambiguous("bolt_m30x100")


def test_a_clean_other_bolt_read_is_rejected_at_once():
    # an M30 shank (20.21) when the M16 is wanted, an M24 shank (13.78) when the M30 is wanted: no retry
    assert not _teacher(0.0202)._touch_bolt_ambiguous("bolt_m16x50")
    assert not _teacher(0.0138)._touch_bolt_ambiguous("bolt_m30x100")
    assert not _teacher(0.0028)._touch_bolt_ambiguous("bolt_m24x70")


def test_not_for_nuts():
    assert not _teacher(0.0064)._touch_bolt_ambiguous("nut_m24")
