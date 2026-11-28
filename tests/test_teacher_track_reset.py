"""Issue #50: the perception side of TeacherConfig.track_reset (strict release claims). Engine-free."""
from __future__ import annotations

import numpy as np

from rc.oracle import fastener_state as FS
from rc.perception import fastener_source as src


def _est():
    e = src.Estimator.__new__(src.Estimator)           # no detector / vision: only the bookkeeping under test
    e.FS = FS
    e.held, e.log, e.pending = None, [], []
    seats = {"hex_m30": FS.SeatState("hex_m30", FS.POCKET, np.array([0.6, 0.1]), 0.115, 0.102, 0.0,
                                     across_flats=0.051)}
    fx = FS.FixtureState(0.6, 0.1, 0.0, 0.115, (-0.026, 0.125), (0.125, 0.115))
    p0 = FS.PartState("p0", "nut_m30", np.array([0.3, -0.2, 0.01]), np.eye(3), FS.FLAT, 0.9, 0)
    e.state = FS.FastenerState(10, "t", {"p0": p0}, seats, fx, [FS.GoalState("p0", "hex_m30")])
    return e


def test_strict_claims_hint_is_bookkeeping_only():
    e = _est()
    e.hint("strict_claims", "", 0)
    assert e.strict_claims and e.pending == []


def test_unseen_release_claim_is_marked_only_when_strict():
    for strict, conf in ((False, 0.9), (True, 0.3)):
        e = _est()
        e.strict_claims = strict
        e._claim_at_release("p0", np.array([0.6, 0.1]), set(e.state.parts), 120)
        p = e.state.parts["p0"]
        assert np.allclose(p.pos[:2], [0.6, 0.1]) and p.stamp == 120 and abs(p.confidence - conf) < 1e-9


def test_track_reset_hint_forces_a_full_refresh_without_queueing():
    e = _est()
    e.last_full = 100
    e.hint("track_reset", "p0", 110)
    assert e.last_full < 0 and e.pending == []
