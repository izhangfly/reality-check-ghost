"""probe_gate (flag, default off): a bolt whose bore probe finds no wall, or a bore centre far from the camera's,
is laid down and grasped again instead of being let go and counted as placed."""
from __future__ import annotations

from rc.oracle.fastener_teacher import TeacherConfig


def test_default_on_in_sub8():
    assert TeacherConfig().probe_gate == 0.0   # sub16: off (LOO + audit #1)
