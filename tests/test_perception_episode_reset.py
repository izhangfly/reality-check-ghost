"""Audit #15: the judged runner plays a task's repetitions through ONE policy process, so the second episode of an
Estimator must behave exactly like the first episode of a new one, whatever the first episode left behind
(a queued hint, a held part, a pending follow-up look, a plan with a missing part). No engine, no weights."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SUBMISSION = Path(__file__).resolve().parents[1] / "submission/teacher"
sys.path[:0] = [str(SUBMISSION), str(SUBMISSION / "ghost/perception")]

from ghost import fastener_state as FS  # noqa: E402
from ghost import perception  # noqa: E402

HOME = [0.49, 0.13, 0.49]


def _estimator(monkeypatch, trace: list):
    """A real Estimator whose camera work is replaced by recorders: `trace` gets every look it takes."""
    monkeypatch.setattr(perception, "_imports", lambda: (FS, None, None, None))
    est = perception.Estimator()
    monkeypatch.setattr(est, "_base_world", lambda: np.zeros(3))

    def full(obs, step, first):
        trace.append(("full", step, first))
        est.last_full = step
        if first:
            parts = {f"p{i}": FS.PartState(f"p{i}", "hex_m24", np.array([0.55 + 0.1 * i, -0.2, 0.01]), np.eye(3))
                     for i in range(2)}
            seats = {"tray": FS.SeatState("tray", "tray", np.array([0.7, 0.2]), 0.022, 0.002, 0.0)}
            fixture = FS.FixtureState(0.70, 0.20, 0.0, 0.115, (-0.026, 0.125), (0.125, 0.115))
            est.state = FS.FastenerState(step, "t", parts, seats, fixture, [FS.GoalState("p0", "tray")])

    def relook(obs, step, part):
        trace.append(("relook", step, part))
        return True

    monkeypatch.setattr(est, "_full", full)
    monkeypatch.setattr(est, "_wrist_relook", relook)
    monkeypatch.setattr(est, "_replan_missing", lambda step: trace.append(("replan", step)))
    monkeypatch.setattr(est, "_seatcheck", lambda obs, step, part: trace.append(("seatcheck", step, part)))
    return est


def _obs(step: int) -> dict:
    return {"step": step, "proprio": {"ee_pos": HOME}, "images": {}}


def _second_episode(est, trace: list) -> dict:
    """Steps 0..89 with a hover on p0 at step 20 and a grasp at 85: what the teacher sees and what was looked at."""
    del trace[:]
    seen = []
    for step in range(90):
        st = est.update(_obs(step), step)
        seen.append((step, sorted((k, tuple(np.round(p.pos, 6)), p.stamp) for k, p in st.parts.items())))
        if step == 20:
            est.hint("hover", "p0", step)
        if step == 85:
            est.hint("grasped", "p0", step)
    return {"trace": list(trace), "seen": seen, "held": est.held, "pending": list(est.pending),
            "followup": est.followup, "open_claim": est._open_claim,
            "plan_missing": (getattr(est, "_plan_missing", 0), list(getattr(est, "_plan_missing_kinds", []))),
            "order_cue": getattr(est, "_order_cue", ""), "n_log": len(est.log)}


def _end_after_released_hint(est):       # success declared right after the RELEASED hint: the hint stays queued
    est.hint("hover", "p1", 100)
    est.update(_obs(101), 101)
    est.hint("grasped", "p1", 150)
    est.update(_obs(151), 151)
    est.hint("released", "p1", 200)


def _end_while_held(est):                # success declared while the gripper opens: RELEASED is never sent
    est.hint("grasped", "p1", 150)
    est.update(_obs(151), 151)


def _end_mid_hover(est):                 # step limit during an approach: a queued hover
    est.hint("hover", "p0", 1199)


def _end_with_followup(est):             # ended between the hover look and its second look
    est.hint("hover", "p0", 5)
    est.update(_obs(6), 6)
    assert est.followup is not None


def _end_with_missing_plan(est):         # the last plan had an unmatched mention and an order cue
    est._plan_missing, est._plan_missing_kinds, est._order_cue, est._plan_instr = 1, ["nut"], "then", "x"
    est._last_wrist = (np.zeros((4, 4, 3), np.uint8), None)
    est.hint("verify", "p0", 300)


@pytest.mark.parametrize("ending", [_end_after_released_hint, _end_while_held, _end_mid_hover, _end_with_followup,
                                    _end_with_missing_plan])
def test_second_episode_equals_a_fresh_process(monkeypatch, ending):
    fresh_trace: list = []
    fresh = _second_episode(_estimator(monkeypatch, fresh_trace), fresh_trace)

    trace: list = []
    est = _estimator(monkeypatch, trace)
    est.update(_obs(0), 0)               # episode 1 (also what the runner's warm-up calls leave: a step-0 state)
    ending(est)
    again = _second_episode(est, trace)

    assert again == fresh
    assert est._last_wrist is None or ending is not _end_with_missing_plan


def test_reset_keeps_a_hint_sent_at_step_0(monkeypatch):
    """The policy calls estimate() and then the teacher on every step: a hint the teacher sends at step 0 comes
    after the reset and must survive it."""
    trace: list = []
    est = _estimator(monkeypatch, trace)
    est.update(_obs(0), 0)
    est.hint("hover", "p0", 0)
    est.update(_obs(1), 1)
    assert ("relook", 1, "p0") in trace


def test_module_new_episode_builds_a_new_estimator(monkeypatch):
    """ghost.perception.new_episode (called by the policy on a new episode_id or step 0): a new Estimator, so a
    field added later cannot leak either; a no-op before load() and with RC_EPISODE_RESET=0."""
    monkeypatch.setattr(perception, "_imports", lambda: (FS, None, None, None))
    monkeypatch.setattr(perception, "_EST", None)
    perception.new_episode()
    assert perception._EST is None
    old = perception.Estimator(refresh=45)
    old.hint("released", "p0", 9)
    old.some_future_field = "stale"
    monkeypatch.setattr(perception, "_EST", old)
    perception.new_episode()
    new = perception._EST
    assert new is not old and new.pending == [] and new.refresh == 45 and not hasattr(new, "some_future_field")
    monkeypatch.setattr(perception, "EPISODE_RESET", False)
    perception.new_episode()
    assert perception._EST is new
