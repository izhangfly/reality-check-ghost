"""Issue #50: stale / phantom part tracks on the camera path (perception track reset + teacher trust rule).

Engine-free: the perception Estimator is exercised on synthetic part lists (no detector, no images)."""
from __future__ import annotations

import numpy as np

from rc.oracle import fastener_state as FS
from rc.perception import fastener_source as src


def _part(name, kit, xy, stamp, z=0.01):
    R = np.eye(3)
    return FS.PartState(name, kit, np.array([xy[0], xy[1], z]), R, FS.FLAT, 0.9, stamp)


def _seat(sid, xy, kind=FS.HOLE):
    return FS.SeatState(sid, kind, np.array(xy, float), 0.115, 0.1, 0.0, diameter=0.034)


def _est(parts, goals, seats):
    e = src.Estimator.__new__(src.Estimator)           # no detector / vision: only the bookkeeping under test
    e.FS = FS
    e.match_radius, e.held, e.log, e.pending = 0.07, None, [], []
    e.reset, e._last_ev = {}, {}
    fx = FS.FixtureState(0.6, 0.1, 0.0, 0.115, (-0.026, 0.125), (0.125, 0.115))
    e.state = FS.FastenerState(10, "t", parts, seats, fx, goals)
    return e


def test_released_stale_track_rematched_near_seat_by_shape():
    seats = {"bore_m30": _seat("bore_m30", (0.6, 0.1))}
    old = {"p0": _part("p0", "washer_m33", (0.40, -0.20), stamp=0)}       # pre-grasp pose, 36 cm from the seat
    e = _est(old, [FS.GoalState("p0", "bore_m30")], seats)
    e.hint("released", "p0", 100)
    e.hint("track_reset", "p0", 100)
    assert e.pending == [("released", "p0", 100)]       # bookkeeping only: the release look is not displaced
    assert e.reset["p0"][2] == "seat"
    # the tripods now see a washer (read with another size) 9 cm from the seat: the part fell off the block
    seen = [_part("n0", "washer_m20", (0.69, 0.10), stamp=120)]
    out = e._match(seen, old)
    assert set(out) == {"p0"} and out["p0"].kit_id == "washer_m33" and out["p0"].stamp == 120


def test_without_reset_the_same_detection_becomes_a_new_track():
    seats = {"bore_m30": _seat("bore_m30", (0.6, 0.1))}
    old = {"p0": _part("p0", "washer_m33", (0.40, -0.20), stamp=0)}
    e = _est(old, [FS.GoalState("p0", "bore_m30")], seats)
    out = e._match([_part("n0", "washer_m20", (0.69, 0.10), stamp=120)], old)
    assert "p0" not in out and len(out) == 1               # the old behaviour (default): a phantom id, p0 stale


def test_fresh_track_is_left_alone_and_seat_view_only_when_stale():
    seats = {"hex_m30": _seat("hex_m30", (0.6, 0.1), kind=FS.POCKET)}
    old = {"p0": FS.PartState("p0", "nut_m30", np.array([0.6, 0.1, 0.12]), np.eye(3), FS.FLAT, 0.9, 130)}
    e = _est(old, [FS.GoalState("p0", "hex_m30")], seats)
    e.hint("released", "p0", 100)
    e.hint("track_reset", "p0", 100)
    assert e._reset_seat_view("p0") is None                # re-found after the release (stamp 130 > 100)
    e.state.parts["p0"] = FS.PartState("p0", "nut_m30", np.array([0.3, -0.2, 0.01]), np.eye(3), FS.FLAT, 0.9, 50)
    xy, z = e._reset_seat_view("p0")
    assert np.allclose(xy, [0.6, 0.1]) and abs(z - (0.1 + 0.5 * FS.KIT["nut_m30"].thickness)) < 1e-9
