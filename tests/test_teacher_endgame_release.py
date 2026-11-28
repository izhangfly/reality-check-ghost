"""End-game release: a part still held when the step budget runs out scores 0, so the insertion retry loops let go
on the seat instead of starting a retry that cannot finish (regression hunt sub2 -> sub4: a nut stalled on the
pocket lead-in was held through 6 retries to step 1200, an exact 0)."""
import inspect
from types import SimpleNamespace

from rc.oracle import fastener_teacher as ft


def _t(step, **cfg):
    t = SimpleNamespace(step=step, cfg=ft.TeacherConfig(**cfg), s=SimpleNamespace(step=step))
    t._ep_left = lambda: ft.Teacher._ep_left(t)       # the episode's step (state), as the ladder counts it
    return t


def test_defaults_on():
    c = ft.TeacherConfig()
    assert c.endgame_release and c.step_budget == 1200 and 130 < c.endgame_steps < 300


def test_out_of_time_threshold():
    f = ft.Teacher.out_of_time
    assert not f(_t(0))
    assert not f(_t(1200 - 171))
    assert f(_t(1200 - 170))
    assert f(_t(1199))
    assert not f(_t(1199, endgame_release=False))
    assert not f(_t(1500, step_budget=2400))


def test_every_insertion_retry_loop_checks_the_budget():
    for meth, word in (("place_pocket", "pocket"), ("place_hole", "bore"), ("_place_flat", "shank")):
        src = inspect.getsource(getattr(ft.Teacher, meth))
        assert "self.out_of_time()" in src and f"let go on the {word}" in src, meth
