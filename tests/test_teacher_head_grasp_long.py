"""head_grasp_long (flag, default off): the M30x100 is grasped by the head. Config only (the grasp choice sits in do_goal)."""
from rc.oracle.fastener_state import KIT
from rc.oracle.fastener_teacher import TeacherConfig


def test_defaults_off_and_limits():
    c = TeacherConfig()
    assert c.head_grasp_long is False and c.head_grasp_max_len == 0.08
    assert KIT["bolt_m30x100"].length > c.head_grasp_max_len          # shank grasp without the flag
    assert KIT["bolt_m30x100"].length <= c.head_grasp_long_len        # head grasp with it
    assert KIT["bolt_m24x70"].length <= c.head_grasp_max_len          # shorter bolts: unchanged either way
