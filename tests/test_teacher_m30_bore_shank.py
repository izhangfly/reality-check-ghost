"""RC_M30_BORE_SHANK (default off): the M30x100 into a hole is grasped on the shank, not the head."""
from rc.oracle.fastener_state import KIT
from rc.oracle.fastener_teacher import TeacherConfig, head_grasp_len_limit


def test_flag_off_still_head_grasps_the_m30(monkeypatch):
    monkeypatch.delenv("RC_M30_BORE_SHANK", raising=False)
    c = TeacherConfig()
    assert head_grasp_len_limit(c) == c.head_grasp_long_len
    assert KIT["bolt_m30x100"].length <= head_grasp_len_limit(c)
    assert KIT["bolt_m24x70"].length <= head_grasp_len_limit(c)


def test_flag_on_caps_the_head_grasp_at_80mm(monkeypatch):
    monkeypatch.setenv("RC_M30_BORE_SHANK", "1")
    c = TeacherConfig()
    assert head_grasp_len_limit(c) == c.head_grasp_max_len == 0.08
    assert KIT["bolt_m30x100"].length > head_grasp_len_limit(c)   # shank grasp
    assert KIT["bolt_m24x70"].length <= head_grasp_len_limit(c)   # shorter bolts stay on the head
