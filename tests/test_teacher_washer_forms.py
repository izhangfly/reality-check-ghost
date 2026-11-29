"""Stub tests for the washer-form flags (#155): all default off, and the in-hand look over a standing bolt is skipped
only when asked. No engine needed."""
from __future__ import annotations

from rc.oracle.fastener_teacher import TeacherConfig


def test_defaults_off():
    c = TeacherConfig()
    assert c.wob_skip_inhand_look and c.wob_press          # sub13b build: on (#169 gated)
    assert c.wob_tip_look and not c.wob_low_release   # tip look on (standing-bolt depth error), keep 45 mm
    assert c.wob_look_keep == 0.045
    assert c.wob_settle_steps == 12          # only used when a flag skips the in-hand look


def test_flags_parse_from_overrides():
    c = TeacherConfig(wob_skip_inhand_look=True, wob_settle_steps=0)
    assert c.wob_skip_inhand_look and c.wob_settle_steps == 0
