"""Wrist-specific freshness, bounded hover motion, and legacy grasp behavior."""
from types import SimpleNamespace

import numpy as np
import pytest

from rc.oracle import fastener_teacher as ft

PART = "ring"


def part(x, stamp, kit_id="washer_m16"):
    return SimpleNamespace(pos=np.array([x, 0.0, 0.0]), kit_id=kit_id, stamp=stamp, R=np.eye(3))


class HoverRig:
    def __init__(self, samples, *, cap=3, box_ok=True, collisions=False, episode_left=300,
                 never_arrive=False):
        self.samples = iter(samples)
        self.hints = []
        self.moves = []
        self.holds = []
        self.budget = cap
        self.teacher = t = ft.Teacher.__new__(ft.Teacher)
        t.cfg = ft.TeacherConfig(look_cap=cap)
        t.step = 100
        t.s = SimpleNamespace(step=100, parts={PART: part(0.0, 90)}, extra={"wrist_stamps": {PART: 90}})
        t.q = np.r_[[0.0, 0.0, 0.25], np.zeros(3)]
        t.trace = ft.Trace()
        t.src = SimpleNamespace(hint=lambda *x: self.hints.append(x))
        t.r = SimpleNamespace(collisions=lambda q, held: collisions)
        t.held = None
        t._ep_left = lambda: episode_left
        t._look_open = lambda name: self.budget > 0
        t._spend_look = self.spend_look
        t._box_ok = lambda q: box_ok
        t._onedge_abort_now = lambda name: False
        t.pose = lambda n: (t.s.parts[n].pos.copy(), t.s.parts[n].R.copy())
        t.site_cmd = lambda: (t.q[:3].copy(), np.eye(3))
        t.hold = self.hold
        t.arm = SimpleNamespace(step_toward=lambda q, p, R, v, w: (
            np.r_[p-q[:3], np.zeros(3)], np.linalg.norm(p-q[:3]), 0.0))
        t._emit = self.emit if not never_arrive else self.emit_stalled

    def spend_look(self, name):
        self.budget -= 1

    def hold(self, n, grip):
        self.holds.append(n)
        yield np.zeros(6), grip
        t = self.teacher
        t.step += 1
        t.s.step = t.step
        x, ordinary, wrist, kit = next(self.samples)
        current = part(x, ordinary, kit) if x is not None else None
        if current is not None:
            current.kit = SimpleNamespace(shape="washer", thickness=0.004)
        t.s.parts = {PART: current} if current is not None else {}
        t.s.extra = {"wrist_stamps": {PART: wrist}} if wrist is not None else {}

    def emit(self, dq, grip):
        self.moves.append(dq.copy())
        self.teacher.q += dq
        self.teacher.step += 1
        yield dq, grip

    def emit_stalled(self, dq, grip):
        self.moves.append(dq.copy())
        self.teacher.step += 1
        yield dq, grip

    def run(self, first):
        t = self.teacher
        x, ordinary, wrist, kit = first
        t.step = t.s.step = 112
        t.s.parts = {PART: part(x, ordinary, kit)} if x is not None else {}
        t.s.extra = {"wrist_stamps": {PART: wrist}} if wrist is not None else {}
        target = lambda: t.pose(PART) if PART in t.s.parts else (np.zeros(3), np.eye(3))
        t.pose = lambda name: ((t.s.parts[name].pos.copy(), t.s.parts[name].R.copy())
                               if name in t.s.parts else (np.zeros(3), np.eye(3)))
        hover_pose = lambda: (target()[0] + [0.0, 0.0, 0.25], np.eye(3))
        gen = t._hover_grasp_correct(PART, target, hover_pose, 1.0, 100, "washer_m16")
        while True:
            try:
                next(gen)
            except StopIteration as end:
                frozen, estimate = end.value
                return frozen[0], estimate[0]


def test_two_fresh_corrections_stay_horizontal_and_bound_look_count():
    rig = HoverRig([(0.016, 114, 114, "washer_m16")])
    frozen, estimated = rig.run((0.010, 108, 108, "washer_m16"))
    assert len(rig.hints) == 1 and len(rig.moves) == 2 and rig.holds == [1]
    np.testing.assert_allclose(np.asarray(rig.moves)[:, :3], [[0.010, 0.0, 0.0], [0.006, 0.0, 0.0]])
    np.testing.assert_allclose(frozen, [0.016, 0.0, 0.0])
    np.testing.assert_allclose(estimated, frozen)


def test_converged_wrist_sample_needs_no_correction_motion():
    rig = HoverRig([])
    frozen, _ = rig.run((0.001, 108, 108, "washer_m16"))
    assert not rig.hints and not rig.moves
    np.testing.assert_allclose(frozen, [0.001, 0.0, 0.0])


@pytest.mark.parametrize(("position", "ordinary", "wrist", "kit"), [
    (0.010, 101, None, "washer_m16"),
    (0.010, 101, 90, "washer_m16"),
    (0.010, 102, 101, "washer_m16"),
    (0.010, 101, 101, "washer_m33"),
    (0.040, 101, 101, "washer_m16"),
    (float("nan"), 101, 101, "washer_m16"),
    (None, 101, 101, "washer_m16"),
])
def test_no_reaim_without_a_fresh_valid_measurement(position, ordinary, wrist, kit):
    rig = HoverRig([])
    rig.run((position, ordinary, wrist, kit))
    assert not rig.hints and not rig.moves


def test_exhausted_look_cap_allows_first_correction_without_spending_an_extra_look():
    rig = HoverRig([], cap=0)
    rig.run((0.010, 108, 108, "washer_m16"))
    assert not rig.hints and len(rig.moves) == 1


def test_episode_reserve_prevents_correcting():
    rig = HoverRig([], episode_left=150)
    rig.run((0.010, 108, 108, "washer_m16"))
    assert not rig.hints and not rig.moves


@pytest.mark.parametrize("kwargs", [{"box_ok": False}, {"collisions": True}])
def test_correction_never_issues_an_unsafe_move(kwargs):
    rig = HoverRig([], **kwargs)
    rig.run((0.010, 108, 108, "washer_m16"))
    assert not rig.hints and not rig.moves


def test_stalled_correction_has_a_twelve_step_cap():
    rig = HoverRig([], never_arrive=True)
    rig.run((0.010, 108, 108, "washer_m16"))
    assert len(rig.moves) == 12 and not rig.hints


@pytest.mark.parametrize("enabled", [False, True])
def test_grasp_path_preserves_legacy_or_skips_converged_motion(monkeypatch, enabled):
    monkeypatch.setattr(ft, "HOVER_LOOK_CORRECT", enabled)
    rig = HoverRig([(0.001, 101, 101, "washer_m16")] if enabled else [])
    t = rig.teacher
    t.platform, t._centre_plan = "sim", (0, 0.0)
    t.s.parts[PART].kit = SimpleNamespace(shape="washer", thickness=0.004)
    t.preshape = lambda width: 1.0
    t.go_high = lambda *args: ()
    t.gripper = lambda *args, **kwargs: ()
    measurement_hold = t.hold
    t.hold = lambda n, grip: measurement_hold(n, grip) if n == 1 else ()
    calls = []

    def move(target, speed, **kwargs):
        calls.append((t.phase, kwargs))
        return ()
    t.move = move
    actions = list(t._grasp_at(PART, np.zeros(3), np.eye(3), 0.01, ft.DOWN, track=lambda: t.pose(PART)))
    assert not actions and not rig.moves
    assert [(phase, kwargs.get("max_steps")) for phase, kwargs in calls] == [
        ("approach:ring", None), ("approach:ring", 12), ("descend:ring", 120)]
    assert rig.hints == [(ft.Hint.HOVER, PART, 100)]
