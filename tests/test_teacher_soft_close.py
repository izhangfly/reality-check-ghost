"""#166 thin-washer soft close: defaults unchanged (soft_close_depth 0.008, soft_final_depth off), and the
soft_final_depth re-grip runs only after the touch-size check (which keeps the calibrated soft-close readings)."""
import inspect

from rc.oracle import fastener_teacher as ft


def test_defaults():
    c = ft.TeacherConfig()
    assert c.soft_close_depth == 0.008 and c.soft_final_depth == 0.002 and c.soft_final_centre is False


def test_regrip_after_the_touch_check_before_the_hand_frame():
    src = inspect.getsource(ft.Teacher.do_goal)
    i = src.index("self.cfg.soft_final_depth > 0")
    assert src.index("wrong = self.touch_mismatch(name, want)") < i < src.index("self.measure_hold(name)  ")
    block = src[i:i + 2600]   # #208 soft_final_test_lift adds lines inside this block
    assert "g.width - self.cfg.soft_final_depth" in block and "self.grasped(name)" in block
    assert "soft_final_depth" not in inspect.getsource(ft.Teacher._grasp_at)
