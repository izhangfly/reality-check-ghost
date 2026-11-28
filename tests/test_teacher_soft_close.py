"""#166 thin-washer soft close: defaults unchanged (soft_close_depth 0.008, soft_final_depth off), and the
soft_final_depth step re-targets the soft close after the catch."""
import inspect

from rc.oracle import fastener_teacher as ft


def test_defaults():
    c = ft.TeacherConfig()
    assert c.soft_close_depth == 0.008 and c.soft_final_depth == 0.0


def test_final_depth_retargets_after_the_catch():
    src = inspect.getsource(ft.Teacher._grasp_at)
    i = src.index("cfg.soft_final_depth > 0")
    block = src[i:i + 1400]
    assert "centre_squeeze(name, g_open, 1, 90.0)" in block
    assert "width - cfg.soft_final_depth" in block and "self._soft_close = self.r.grip_for_gap(self._soft_gap)" in block
