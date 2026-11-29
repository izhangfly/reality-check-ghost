"""Audit #15 (default on; RC_EST_EPISODE_RESET=0 is the old behaviour): the judge keeps one Estimator for every
episode, so per-episode state leaked into the next rep. Driven through the policy entry
(submission/teacher/policy/teacher.py) with perception's full look stubbed (no images), part names reused per rep:
  (a) the rep ends with a part held (GRASPED sent, the engine ended the rep before RELEASED): 'held' disables every
      periodic refresh of the next rep;
  (b) the rep ends with ('released', pK) still queued (a successful rep: RELEASED goes out after the gripper opened):
      at step 1 of the next rep the release claim writes pK onto the home palm xy;
  (c) the runner's warm-up calls (episode id warmup-..., step 0) before rep 1."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submission" / "teacher"
sys.path.insert(0, str(SUB))
sys.path.insert(0, str(ROOT))


class Rig:
    def __init__(self, monkeypatch, reset: str):
        monkeypatch.setenv("RC_EST_EPISODE_RESET", reset)
        from policy.teacher import TeacherPolicy
        self.pol = pol = TeacherPolicy()
        pol.load()
        pol._make_controller = None               # perception only: the hold controller
        self.perc = pol._perception
        self.est = est = self.perc._EST
        FS = est.FS
        self.fulls: list[tuple[str, int, bool]] = []
        self.claims: list[tuple[str, int]] = []
        self.ep = ""
        part = FS.PartState("p1", "bolt_m16x50", np.array([0.7, -0.2, 0.012]), np.eye(3), FS.LYING, 0.9, 0, "")

        def full(obs, step, first):
            self.fulls.append((self.ep, step, first))
            est.last_full = step
            if first or est.state is None:
                est.state = FS.FastenerState(step, "t", {"p1": part}, {}, None, [])

        monkeypatch.setattr(est, "_full", full)
        monkeypatch.setattr(est, "_out", lambda st: st)
        monkeypatch.setattr(est, "_wrist_relook", lambda obs, step, part: True)
        monkeypatch.setattr(est, "_palm_xy", lambda obs: np.array([0.45, 0.0]))     # the home pose's palm
        monkeypatch.setattr(est, "_claim_at_release", lambda nm, anc, before, step: self.claims.append((self.ep, step)))

    def run(self, ep: str, steps) -> None:
        self.ep = ep
        for s in steps:
            self.pol.act({"episode_id": ep, "step": s, "task_id": "1", "instruction": "", "images": {}, "proprio": {}})

    def snapshot(self) -> dict:
        e = self.est
        return dict(held=e.held, pending=list(e.pending), followup=e.followup, wrist=e._last_wrist,
                    miss=getattr(e, "_plan_missing", 0), log=len(e.log) == 0, claim=e._open_claim)

    def refreshed(self, ep: str, step: int) -> bool:
        return any(f == (ep, step, False) for f in self.fulls)


CLEAN = dict(held=None, pending=[], followup=None, wrist=None, miss=0, log=True, claim=None)


def _end_rep_1(r: Rig, case: str) -> None:
    r.run("e1", range(0, 30))
    r.perc.hint("grasped", "p1", 29)             # consumed at step 30; the part rides in the hand
    r.run("e1", range(30, 40))
    if case == "b":
        r.perc.hint("released", "p1", 40)        # sent, never processed: the engine ended the rep on success
    r.est.followup = ("p1", 45)
    r.est._last_wrist = (np.zeros((4, 4, 3), np.uint8), "wrist")
    r.est._plan_missing, r.est._plan_missing_kinds = 1, ["nut"]
    r.est.log.append({"kind": "x"})


def test_a_held_part_does_not_leak(monkeypatch):
    r = Rig(monkeypatch, "1")
    _end_rep_1(r, "a")
    r.run("e2", [0])
    assert r.snapshot() == CLEAN, r.snapshot()
    r.run("e2", range(1, 62))
    assert r.fulls[[f[0] for f in r.fulls].index("e2")] == ("e2", 0, True) and r.refreshed("e2", 60)


def test_b_queued_release_does_not_claim_in_the_next_rep(monkeypatch):
    r = Rig(monkeypatch, "1")
    _end_rep_1(r, "b")
    r.run("e2", [0])
    assert r.snapshot() == CLEAN, r.snapshot()
    r.run("e2", range(1, 62))
    assert not [c for c in r.claims if c[0] == "e2"] and r.refreshed("e2", 60)


def test_c_warmup_then_rep_1(monkeypatch):
    r = Rig(monkeypatch, "1")
    for _ in range(3):                           # the runner's warm-up calls
        r.run("warmup-abc", [0])
    r.perc.hint("hover", "p1", 0)                # a warm-up controller's hint, never processed
    r.perc.hint("grasped", "p1", 0)
    r.run("rep-1", [0])
    assert r.snapshot() == CLEAN, r.snapshot()
    assert r.fulls[-1] == ("rep-1", 0, True)


def test_old_behaviour_leaks(monkeypatch):
    """RC_EST_EPISODE_RESET=0: the leaks the audit describes (the reset is what fixes them)."""
    r = Rig(monkeypatch, "0")
    _end_rep_1(r, "a")
    r.run("e2", [0])
    assert r.est.held == "p1" and r.est.followup is not None
    r.run("e2", range(1, 62))
    assert not r.refreshed("e2", 60)             # 'held' from rep 1: no periodic refresh
    r = Rig(monkeypatch, "0")
    _end_rep_1(r, "b")
    r.run("e2", range(0, 3))
    assert ("e2", 1) in r.claims                 # rep 1's release claimed at rep 2's home palm


def test_episode_id_change_without_step_zero(monkeypatch):
    """A new episode id resets even when the first request of it is not step 0."""
    monkeypatch.setenv("RC_EST_EPISODE_RESET", "1")
    from rc.perception.fastener_source import Estimator
    e = Estimator.__new__(Estimator)
    e.held, e.pending, e.followup, e._last_wrist = "p1", [("released", "p1", 5)], ("p1", 9), object()
    e.state, e.log = None, []
    calls = []
    e._full = lambda obs, step, first: calls.append((step, first)) or setattr(e, "last_full", step)
    e._out = lambda st: st
    e._episode_id = "a"
    e.update({"episode_id": "b"}, 7)
    assert (e.held, e.pending, e.followup, e._last_wrist) == (None, [], None, None) and calls == [(7, True)]
