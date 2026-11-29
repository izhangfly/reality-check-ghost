"""#206 speed flags (j6_min_turn, stream_moves): default off, and the clearance test that gates the fast legs."""
from types import SimpleNamespace

import numpy as np

from rc.oracle import fastener_teacher as ft
from rc.oracle.fastener_state import FixtureState


def test_defaults_off():
    c = ft.TeacherConfig()
    assert not c.j6_min_turn and not c.stream_moves
    assert c.stream_v <= 0.5          # the engine protective-stops at 0.6 m/s flange speed


def _t(site_z, held=None, fixture=None, parts=None, **cfg):
    """A stub with the attributes _stream_clear / _stream_ok read: site straight down at (0.5, 0, site_z)."""
    R = np.diag([1.0, -1.0, -1.0])
    t = SimpleNamespace(cfg=ft.TeacherConfig(stream_moves=True, **cfg), q=np.zeros(6), held=held, T_sp=None,
                        s=SimpleNamespace(table_z=0.0, fixture=fixture, seats={}, parts=parts or {}))
    t.arm = SimpleNamespace(fk=lambda q: (np.array([0.5, 0.0, site_z]), R))
    t.r = SimpleNamespace(gap=lambda: 0.05)
    t.pad_low_z_free = lambda ps, Rs, w: float(ps[2]) - 0.137     # pad tips ~0.137 m under the site
    t._small = lambda n: False
    return t


def test_clear_needs_palm_and_pads_above_table():
    assert not ft.Teacher._stream_clear(_t(0.10))      # palm under 0.15 m
    assert not ft.Teacher._stream_clear(_t(0.16))      # palm ok, pads 2 cm over the table (< 4 cm)
    assert ft.Teacher._stream_clear(_t(0.20))
    assert not ft.Teacher._stream_clear(_t(0.20), ahead=0.03)   # one step lower is not


def test_clear_over_fixture_block():
    fx = FixtureState(x=0.5, y=0.0, yaw=0.0, block_top_z=0.115, block_x=(-0.1, 0.1), half_footprint=(0.125, 0.115))
    assert not ft.Teacher._stream_clear(_t(0.25, fixture=fx))   # pads 2.8 cm over the block
    assert ft.Teacher._stream_clear(_t(0.30, fixture=fx))


def test_stream_ok_skips_small_and_coaxial():
    t = _t(0.3)
    assert ft.Teacher._stream_ok(t)
    t.cfg.stream_moves = False
    assert not ft.Teacher._stream_ok(t)
    t = _t(0.3, held="w", parts={"w": SimpleNamespace()})
    t._small = lambda n: True
    assert not ft.Teacher._stream_ok(t)
    t = _t(0.3)
    t.held, t.grasp_kind = "b", "coaxial"
    assert not ft.Teacher._stream_ok(t)
