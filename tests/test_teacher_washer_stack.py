"""Washer stacks on the camera path (issue #49): the geometry helpers behind TeacherConfig.wob_fix and
thru_washer_centre, on a bare Teacher (no simulator)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rc.oracle.fastener_state import KIT, PartState, SeatState  # noqa: E402
from rc.oracle.fastener_teacher import Teacher, TeacherConfig  # noqa: E402

TABLE = -0.187
DOWN_X = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])   # bolt body +x (tip -> head) points down


class _State:
    def __init__(self, parts, seats=None):
        self.parts, self.seats, self.table_z = parts, seats or {}, TABLE


class _Trace:
    def __init__(self):
        self.events = []


def _teacher(parts, seats=None, **cfg) -> Teacher:
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(**cfg)
    t.s = _State(parts, seats)
    t.src = object()                    # no inhand_reliable attribute: a camera source
    t.placed, t._base_look, t.step, t.trace = {}, {}, 0, _Trace()
    return t


def _bolt(z_bias=0.0, xy=(0.80, -0.20), stamp=0):
    k = KIT["bolt_m30x100"]
    z = TABLE + 0.5 * (k.length + k.head_height) + z_bias
    return PartState("bolt", "bolt_m30x100", np.array([xy[0], xy[1], z]), DOWN_X.copy(), "standing", 1.0, stamp)


def _washer(pos, stamp=0):
    return PartState("washer", "washer_m33", np.asarray(pos, float), np.eye(3), "flat", 1.0, stamp)


class _Goal:
    def __init__(self, part, seat="", on=""):
        self.part, self.seat, self.on = part, seat, on


def test_standing_base_heights_from_the_kit():
    k = KIT["bolt_m30x100"]
    parts = {"bolt": _bolt(z_bias=0.0096), "washer": _washer([0.6, 0.0, TABLE + 0.0025])}
    xy, uz, tz = _teacher(parts, wob_fix=True)._standing_base("bolt")
    assert np.allclose(xy, [0.80, -0.20], atol=1e-6)
    assert abs(uz - (TABLE + k.head_height)) < 1e-6
    assert abs(tz - (TABLE + k.length + k.head_height)) < 1e-6
    # flag off: the camera heights, as before
    _xy, uz0, tz0 = _teacher(parts)._standing_base("bolt")
    assert abs(tz0 - tz - 0.0096) < 1e-6 and abs(uz0 - uz - 0.0096) < 1e-6


def test_standing_base_keeps_the_close_look_xy():
    parts = {"bolt": _bolt(xy=(0.803, -0.20))}
    t = _teacher(parts, wob_fix=True)
    t._base_look["bolt"] = np.array([0.800, -0.201])
    assert np.allclose(t._standing_base("bolt")[0], [0.800, -0.201])
    t.s.parts["bolt"] = _bolt(xy=(0.85, -0.20))           # moved by > 1 cm since the look: the new estimate
    assert np.allclose(t._standing_base("bolt")[0], [0.85, -0.20])


def test_on_bolt_release_trusted_until_a_look_says_it_fell():
    k = KIT["bolt_m30x100"]
    w_on = [0.801, -0.20, TABLE + k.head_height + 0.0045]       # around the shank, 1 mm off the axis
    parts = {"bolt": _bolt(z_bias=0.0096), "washer": _washer([0.80, -0.20, TABLE + 0.0025], stamp=60)}
    t = _teacher(parts, wob_fix=True)
    goal = _Goal("washer", on="bolt")
    t.placed["washer"] = (49, np.array(w_on), np.eye(3))
    assert t._on_bolt_released(goal) is True                   # the look reads it at table height: ignored
    t.s.parts["washer"] = _washer([0.85, -0.20, TABLE + 0.0025], stamp=60)
    assert t._on_bolt_released(goal) is False                  # a fresh look 5 cm off the axis: it fell
    # let go on the tip (above it): not decided here
    t.s.parts["washer"] = _washer([0.80, -0.20, TABLE + 0.0025], stamp=10)
    t.placed["washer"] = (49, np.array([0.80, -0.20, TABLE + k.length + k.head_height + 0.003]), np.eye(3))
    assert t._on_bolt_released(goal) is None
    assert _teacher(parts)._on_bolt_released(goal) is None    # flag off


def test_through_washer_aim_balances_both_clearances():
    seat = SeatState("bore_m30", "hole_vertical", np.array([0.70, 0.10]), 0.115 + TABLE, 0.01 + TABLE, 0.0,
                     diameter=0.035, chamfer=0.008)
    g = KIT["bolt_m30x100"]
    wk = KIT["washer_m33"]
    parts = {"washer": _washer([0.703, 0.10, seat.top_z + 0.0025], stamp=5)}
    t = _teacher(parts, {"bore_m30": seat}, thru_washer_centre=True)
    aim = t._through_washer_xy("washer", seat, g)
    rw, rb = 0.5 * (wk.hole - g.diameter), seat.radius - 0.5 * g.diameter
    m_w = rw - float(np.linalg.norm(aim - [0.703, 0.10]))
    m_b = rb - float(np.linalg.norm(aim - seat.xy))
    assert m_w > 0 and m_b > 0 and abs(m_w - m_b) < 1e-6
    # the hand's release pose wins over a look that moved it by < 1 cm (the wrist look reads it on the table plane)
    t.placed["washer"] = (4, np.array([0.701, 0.10, seat.top_z + 0.0025]), np.eye(3))
    aim2 = t._through_washer_xy("washer", seat, g)
    assert abs(float(np.linalg.norm(aim2 - seat.xy)) - 0.5 * (0.001 + rb - rw)) < 1e-6
    # washer centred on the bore: aim at the bore
    t.placed["washer"] = (4, np.array([0.70, 0.10, seat.top_z + 0.0025]), np.eye(3))
    assert np.allclose(t._through_washer_xy("washer", seat, g), seat.xy)
