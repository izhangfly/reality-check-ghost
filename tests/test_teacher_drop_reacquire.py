"""drop_reacquire: after a carry drop the handler tells the source RELEASED (so its release-claim moves the track off
the pickup spot) before the re-look, and a dropped washer read inside the block footprint is aimed at on the block top."""
import inspect
from types import SimpleNamespace

from rc.oracle import fastener_teacher as ft


def test_default_off():
    assert ft.TeacherConfig().drop_reacquire is False


def test_handler_hints_released_before_the_relook():
    src = inspect.getsource(ft.Teacher.do_goal)
    i = src.index("except Dropped:")
    block = src[i:i + 1800]
    assert "self.cfg.drop_reacquire" in block and "self._dropped.add(name)" in block
    assert block.index("Hint.RELEASED") < block.index("self.relook(name, force=True)")
    assert "self._dropped.discard(name)" in src


def test_block_top_under():
    fx = SimpleNamespace(x=0.60, y=0.0, yaw=0.0, block_top_z=-0.0705, block_x=(-0.026, 0.125),
                         half_footprint=(0.125, 0.115))
    t = SimpleNamespace(s=SimpleNamespace(fixture=fx))
    assert ft.Teacher._block_top_under(t, [0.65, 0.0, 0.0]) == -0.0705       # over the block
    assert ft.Teacher._block_top_under(t, [0.53, 0.0, 0.0]) is None          # over the tray (local x -0.07)
    assert ft.Teacher._block_top_under(t, [0.65, -0.20, 0.0]) is None        # on the table beside it
    assert "_block_top_under" in inspect.getsource(ft.Teacher.pose)
