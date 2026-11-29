"""Audit #4 (flag RC_CLAIM_FRESH_GUARD): the release claim must not write the release point over a fresh measurement.
A nut let go over the hex_m30 pocket slides 4 cm off it; the release refresh (or a later verify look) measures it
there. Off (the aef71ab behaviour): the claim puts it back at the pocket centre with a fresh stamp. On: the
measurement stands. No engine, no weights: the tripod refresh is a stub that places parts where the test says."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SUBMISSION = Path(__file__).resolve().parents[1] / "submission/teacher"
sys.path[:0] = [str(SUBMISSION), str(SUBMISSION / "ghost/perception")]

from ghost import fastener_state as FS  # noqa: E402
from ghost import perception  # noqa: E402

POCKET = np.array([0.70, 0.10])
SLID = POCKET + np.array([0.04, 0.0])          # 4 cm off the pocket: beyond RELEASE_CLAIM_M (3 cm)
TABLE_XY = np.array([0.50, -0.20])


def _estimator(monkeypatch, scene: dict):
    """A real Estimator whose tripod refresh re-measures (stamp = step) every part named in `scene` at its xy; parts
    not in `scene` are not seen. The wrist re-look is the real one: with no wrist image it measures nothing."""
    monkeypatch.setattr(perception, "_imports", lambda: (FS, None, None, None))
    est = perception.Estimator()
    monkeypatch.setattr(est, "_base_world", lambda: np.zeros(3))

    def full(obs, step, first):
        est.last_full = step
        if first:
            parts = {"p0": FS.PartState("p0", "nut_m30", np.array([*TABLE_XY, 0.012]), np.eye(3), stamp=step)}
            seats = {"hex_m30": FS.SeatState("hex_m30", "hex_pocket", POCKET.copy(), 0.115, 0.095, 0.0)}
            fixture = FS.FixtureState(0.70, 0.20, 0.0, 0.115, (-0.026, 0.125), (0.125, 0.115))
            est.state = FS.FastenerState(step, "t", parts, seats, fixture, [FS.GoalState("p0", "hex_m30")])
            return
        parts = dict(est.state.parts)
        for k, xy in scene.items():
            if k != est.held:
                parts[k] = perception.replace(parts[k], pos=np.array([xy[0], xy[1], 0.012]), stamp=step)
        est.state = perception.replace(est.state, parts=parts, step=step)

    monkeypatch.setattr(est, "_full", full)
    return est


def _obs(step: int, xy=(0.49, 0.13)) -> dict:
    return {"step": step, "proprio": {"ee_pos": [xy[0], xy[1], 0.2]}, "images": {}}


def _carry_and_release(est):
    est.update(_obs(0), 0)
    est.hint("grasped", "p0", 10)
    est.update(_obs(10), 10)
    est.hint("released", "p0", 100)
    return est.update(_obs(100, POCKET), 100)          # the palm is over the pocket centre


def _xy(st):
    return np.asarray(st.parts["p0"].pos[:2])


@pytest.mark.parametrize("guard", [False, True])
def test_release_refresh_measures_slid_nut(monkeypatch, guard):
    monkeypatch.setattr(perception, "CLAIM_FRESH_GUARD", guard)
    scene = {}
    est = _estimator(monkeypatch, scene)
    est.update(_obs(0), 0)
    est.hint("grasped", "p0", 10)
    est.update(_obs(10), 10)
    scene["p0"] = SLID                                  # the release refresh sees the nut 4 cm off the pocket
    est.hint("released", "p0", 100)
    st = est.update(_obs(100, POCKET), 100)
    if guard:
        assert np.allclose(_xy(st), SLID)                # the fresh measurement survives
        assert st.parts["p0"].stamp == 100
        assert est._open_claim is None
        assert any(e.get("kind") == "release_seen_away" for e in est.log)
    else:
        assert np.allclose(_xy(st), POCKET)              # aef71ab: put back at the pocket centre, fresh stamp
        assert st.parts["p0"].stamp == 100
        assert any(e.get("kind") == "release_unseen" for e in est.log)


@pytest.mark.parametrize("guard", [False, True])
def test_verify_look_after_unseen_release(monkeypatch, guard):
    monkeypatch.setattr(perception, "CLAIM_FRESH_GUARD", guard)
    scene = {}
    est = _estimator(monkeypatch, scene)
    st = _carry_and_release(est)                        # the hand hides the pocket: not seen at the release
    assert np.allclose(_xy(st), POCKET)                 # both: the track goes where the hand let go
    assert st.parts["p0"].stamp == (0 if guard else 100)  # on: the old measurement's stamp is kept, not refreshed
    assert est._open_claim is not None
    scene["p0"] = SLID                                  # the verify look measures it 4 cm off the pocket
    est.hint("verify", "p0", 110)
    st = est.update(_obs(110), 110)
    assert est._relook_at == 110                        # the (real) wrist re-look ran in this step
    if guard:
        assert np.allclose(_xy(st), SLID)
        assert st.parts["p0"].stamp == 110
        assert not any(e.get("step") == 110 and str(e.get("kind", "")).startswith("release") for e in est.log)
    else:
        assert np.allclose(_xy(st), POCKET)              # aef71ab: the open claim overwrites the verify measurement
        assert st.parts["p0"].stamp == 110


@pytest.mark.parametrize("guard", [False, True])
def test_unseen_release_still_claims_at_palm(monkeypatch, guard):
    """Not re-seen anywhere at a later refresh: both keep the track at the release point (the guard only protects
    fresh measurements)."""
    monkeypatch.setattr(perception, "CLAIM_FRESH_GUARD", guard)
    est = _estimator(monkeypatch, {})
    _carry_and_release(est)
    est.last_full = -10**9
    st = est.update(_obs(150), 150)                     # refresh inside the open claim, part still unseen
    assert np.allclose(_xy(st), POCKET)
