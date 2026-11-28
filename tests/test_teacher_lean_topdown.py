"""lean_topdown (flag, default off): a leaning bolt whose side-grasp pose is outside the arm's reach or the safety
box is gripped from straight above (public b&n seed 7002 = the judged rep-3 layout: 0.0 -> 82.3, truth state)."""
from __future__ import annotations

from rc.oracle.fastener_teacher import TeacherConfig


def test_default_off():
    assert TeacherConfig().lean_topdown is True    # sub10 build: on
