"""Wrist-specific freshness, bounded hover motion, and legacy grasp behavior."""
from types import SimpleNamespace

import numpy as np
import pytest

from rc.oracle import fastener_teacher as ft
from rc.oracle.fastener_state import GoalState, PartState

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


@pytest.mark.parametrize(("second_kit", "relabel_on_descent"), [
    ("washer_m33", False),
    (None, False),
    ("washer_m16", False),
    ("washer_m16", True),
])
def test_washer_skill_rechecks_kit_after_extra_hover_look(monkeypatch, second_kit, relabel_on_descent):
    monkeypatch.setattr(ft, "HOVER_LOOK_CORRECT", True)
    rig = HoverRig([])
    t = rig.teacher
    t.platform, t.grip = "sim", 1.0
    t.q[2] = t.cfg.hover
    t.s.parts[PART] = PartState(PART, "washer_m16", np.zeros(3), np.eye(3), stamp=90)
    t.s.seats, t.s.table_z = {}, 0.0
    goal = GoalState(PART, "")
    t.s.goals = [goal]
    t.r.joint_pos = lambda: t.q
    t.r.joint_vel = lambda: np.zeros(6)
    t.go_high = lambda *args: ()
    t._topdown_R = lambda *args, **kwargs: np.eye(3)
    t._site_for_pad_tip = lambda p, *args: p
    widths = []
    t.preshape = lambda width: widths.append(width) or 1.0
    t._reopened = {PART: object()}
    t.alias, t.want_kit, t.touch_kit, t.suspect, t.pushes, t.miss_spots = {}, {}, {}, {}, {}, {}
    t._seatcheck = lambda goal: PART in t.placed
    t.state_of = lambda name: "flat"
    t.touch_mismatch = lambda *args: None
    t.centre_squeeze = lambda *args: ()
    t.r.grip_for_gap = lambda gap: gap
    t.r.gap = lambda: 0.023
    t.measure_hold = lambda name: setattr(t, "held", name)
    t.lift = lambda *args: ()
    t._reading = lambda: 0.1
    t.placed = {}
    def place(goal, name, *args):
        t.placed[name] = ()
        return ()

    t._place = place
    t.gripper = lambda grip, **kwargs: t._emit(np.zeros(6), grip)
    t.hold = ft.Teacher.hold.__get__(t)
    grasp_checks = []
    t.grasped = lambda name: grasp_checks.append(name) or True
    scheduled = {}
    observations = iter([(12, 0.010, "washer_m16"), (1, 0.026, second_kit)])

    def hint(kind, name, step):
        rig.hints.append((kind, name, step))
        if kind == ft.Hint.HOVER:
            delay, x, kit_id = next(observations)
            scheduled[step + delay] = (x, kit_id)

    def emit(dq, grip):
        t.grip = grip
        yield dq, grip
        t.q += dq
        t.step += 1
        t.s.step = t.step
        if relabel_on_descent and t.phase == "descend:ring":
            t.s.parts[PART].kit_id = "washer_m33"
        if t.step in scheduled:
            x, kit_id = scheduled.pop(t.step)
            t.s.parts = {PART: PartState(PART, kit_id, np.array([x, 0.0, 0.0]),
                                         np.eye(3), stamp=t.step)} if kit_id is not None else {}
            t.s.extra = {"wrist_stamps": {PART: t.step}}

    t.src.hint, t._emit = hint, emit
    actions = list(t.do_goal(goal))
    assert widths == [ft.KIT["washer_m16"].width]
    assert sum(kind == ft.Hint.HOVER for kind, _, _ in rig.hints) == 2
    phases = [phase for _, phase in t.trace.phases]
    if second_kit == "washer_m16" and not relabel_on_descent:
        assert phases == ["approach:ring", "descend:ring", "close:ring", "lift:ring"]
        assert any(grip == 0.0 for _, grip in actions)
        np.testing.assert_allclose(t._grasp_est[1], [0.026, 0.0, 0.0])
        assert grasp_checks and PART in t.placed
    else:
        assert phases == (["approach:ring", "descend:ring"] if relabel_on_descent else ["approach:ring"])
        assert all(grip == 1.0 for _, grip in actions)
        assert not grasp_checks and not t.placed and not t.miss_spots
        assert not hasattr(t, "_grasp_est")
        assert PART in t._reopened
        assert t._centre_plan == (0, 0.0)
