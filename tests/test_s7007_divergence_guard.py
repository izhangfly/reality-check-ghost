"""Unit tests for the b&n seed 7007 (eval) divergence guards (TICKET-S7007-DIVERGENCE).

Covers:
1. Default-off contract for RC_MATCH_GUARD_RELEASED, blocked_descent_reacquire, and overwidth_miss_relook.
2. Estimator._match under RC_MATCH_GUARD: blocks the step-28 first-hover 175 mm phantom jump on leaning M16,
   and with RC_MATCH_GUARD_RELEASED=1 unlocks far rematches after the arm itself carried and released the part
   (e.g. post-laydown roll > 80 mm), preventing permanent orphan-track lockout.
3. Teacher.grasped(): records _overwidth_miss on over-width closes (e.g. 0.323 / 30.9 mm on an M16 shank)
   without altering return values, clears it on air/valid closes, and rejects open-pad holds after a blocked
   descent abort.
4. Teacher._grasp_at() with blocked_descent_reacquire=True: aborts stalled descents far from the target early
   without closing on the obstacle, while never firing during normal motion or near-target settling.
5. Teacher.do_goal() with overwidth_miss_relook=True: forces an immediate relook (and rescan if stale) on the
   first over-width close instead of retrying the same bad pose blindly.
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from rc.oracle import fastener_geom as fg
from rc.oracle import fastener_state as fs
from rc.oracle import fastener_teacher as ft
from rc.perception import fastener_source as src


def _make_part(name: str, kit_id: str, pos, pose_class: str, stamp: int = 0, conf: float = 0.9) -> fs.PartState:
    return fs.PartState(
        name=name,
        kit_id=kit_id,
        pos=np.asarray(pos, float),
        R=np.eye(3),
        confidence=conf,
        stamp=stamp,
        pose_class=pose_class,
    )


def _make_estimator() -> src.Estimator:
    est = object.__new__(src.Estimator)
    est.match_radius = 0.08
    est.held = None
    est._approached = {}
    est.log = []
    return est


def test_defaults_off(monkeypatch):
    monkeypatch.delenv("RC_MATCH_GUARD_RELEASED", raising=False)
    cfg = ft.TeacherConfig()
    assert cfg.blocked_descent_reacquire is False
    assert cfg.overwidth_miss_relook is False
    assert src._match_guard_released() is False


def test_match_guard_blocks_step28_phantom_jump_on_first_hover(monkeypatch):
    """Exact s7007 step-28 geometry: leaning M16 disappears from tripods on first hover while a wrist phantom
    bolt_m16x50 appears 166-175 mm away at [0.265, +0.047, 0.012]."""
    old = {
        "p0": _make_part("p0", "nut_m30", [0.808, -0.223, 0.019], fs.FLAT),
        "p1": _make_part("p1", "bolt_m24x70", [0.663, -0.302, 0.018], fs.LYING),
        "p2": _make_part("p2", "washer_m20", [0.715, -0.340, 0.004], fs.FLAT),
        "p3": _make_part("p3", "bolt_m16x50", [0.405, -0.039, 0.032], fs.TILTED),
    }
    step28_dets = [
        _make_part("n0", "nut_m30", [0.807, -0.227, 0.018], fs.FLAT, stamp=28),
        _make_part("n1", "bolt_m24x70", [0.661, -0.306, 0.018], fs.LYING, stamp=28),
        _make_part("n2", "washer_m20", [0.714, -0.344, 0.003], fs.FLAT, stamp=28),
        _make_part("n3", "bolt_m16x50", [0.265, 0.047, 0.012], fs.LYING, stamp=28, conf=0.71),
    ]

    # Without RC_MATCH_GUARD: p3 jumps 166 mm to the phantom (reproduces A10 s7007a10.json)
    monkeypatch.setenv("RC_MATCH_GUARD", "0")
    monkeypatch.setenv("RC_MATCH_GUARD_RELEASED", "0")
    est_off = _make_estimator()
    est_off._approached["p3"] = 1
    out_off = est_off._match(step28_dets, old)
    assert "p3" in out_off
    assert np.allclose(out_off["p3"].pos[:2], [0.265, 0.047])
    assert any(e.get("kind") == "rematched_moved" and e.get("part") == "p3" for e in est_off.log)

    # With RC_MATCH_GUARD=1 (even with RC_MATCH_GUARD_RELEASED=1): p3 is NOT handed the phantom; phantom is p4
    monkeypatch.setenv("RC_MATCH_GUARD", "1")
    monkeypatch.setenv("RC_MATCH_GUARD_RELEASED", "1")
    est_on = _make_estimator()
    est_on._approached["p3"] = 1
    out_on = est_on._match(step28_dets, old)
    assert "p3" not in out_on
    assert "p4" in out_on and np.allclose(out_on["p4"].pos[:2], [0.265, 0.047])


def test_match_guard_released_unlocks_post_laydown_rematch(monkeypatch):
    """After p3 is grasped on attempt 1 (_approached == 1) and laid down > 80 mm away (Hint.RELEASED),
    RC_MATCH_GUARD_RELEASED=1 unlocks Pass 2 so p3 follows the laid-down bolt instead of spawning an orphan."""
    old = {
        "p0": _make_part("p0", "nut_m30", [0.808, -0.223, 0.019], fs.FLAT),
        "p3": _make_part("p3", "bolt_m16x50", [0.405, -0.039, 0.032], fs.TILTED, stamp=148),
    }
    post_laydown = [
        _make_part("n0", "nut_m30", [0.807, -0.223, 0.019], fs.FLAT, stamp=191),
        _make_part("n1", "bolt_m16x50", [0.5055, -0.039, 0.012], fs.LYING, stamp=191),  # 100.5 mm away
    ]

    monkeypatch.setenv("RC_MATCH_GUARD", "1")
    monkeypatch.setenv("RC_MATCH_GUARD_RELEASED", "0")
    est_legacy = _make_estimator()
    est_legacy.pending = []
    est_legacy.hint("hover", "p3", 28)
    est_legacy.hint("grasped", "p3", 63)
    est_legacy.hint("released", "p3", 148)
    out_legacy = est_legacy._match(post_laydown, old)
    # On this base the touched-only guard (match-guard-touched 6c78e75) already lets a grasped / released part
    # rematch far away, so the flag-off arm follows the laid-down bolt too (on gyro3-s7007-divergence alone it
    # spawned an orphan p4 here). RC_MATCH_GUARD_RELEASED is therefore redundant in this build; both arms agree.
    assert "p3" in out_legacy and "p4" not in out_legacy
    assert np.allclose(out_legacy["p3"].pos[:2], [0.5055, -0.039])

    monkeypatch.setenv("RC_MATCH_GUARD_RELEASED", "1")
    est_fix = _make_estimator()
    est_fix.pending = []
    est_fix.hint("hover", "p3", 28)
    est_fix.hint("grasped", "p3", 63)
    est_fix.hint("released", "p3", 148)
    out_fix = est_fix._match(post_laydown, old)
    assert "p3" in out_fix
    assert "p4" not in out_fix
    assert np.allclose(out_fix["p3"].pos[:2], [0.5055, -0.039])
    assert out_fix["p3"].cls() == fs.LYING


def _fake_grasp_teacher(reading: float, gap: float, blocked: bool = False):
    p3 = _make_part("p3", "bolt_m16x50", [0.405, -0.039, 0.032], fs.TILTED)
    state = fs.FastenerState(0, "bolt_and_nut_to_fixture", {"p3": p3}, {}, None, [], False)

    class _FakeRobot:
        def grip_for_gap(self, g: float) -> float:
            # Linear approximation matching 2F-140 sim calibration (0 mm -> 0.073, 40 mm -> 0.385)
            return 0.073 + (g / 0.040) * (0.385 - 0.073)

        def gap(self) -> float:
            return gap

    t = object.__new__(ft.Teacher)
    t.cfg = ft.TeacherConfig()
    t.s = state
    t.r = _FakeRobot()
    t.platform = "sim"
    t.empty_reading = ft.SIM_EMPTY_READING
    t.grasp_kind = ""
    t.step = 165
    t.trace = ft.Trace()
    t._reading = lambda: reading
    t.expected_reading = lambda kit_id, kind="": 0.149
    t._descent_blocked = "p3" if blocked else None
    t._overwidth_miss = None
    return t


def test_grasped_records_overwidth_miss_without_changing_return():
    # Exact s7007 0.323 (30.9 mm) close on M16 shank: rejected AND flagged as over-width
    t_ow = _fake_grasp_teacher(reading=0.323, gap=0.0309)
    assert t_ow.grasped("p3") is False
    assert t_ow._overwidth_miss == ("p3", 0.323, 0.0309)

    # Empty-air close (0.073 / -0.3 mm): rejected, NOT over-width
    t_air = _fake_grasp_teacher(reading=0.073, gap=-0.0003)
    assert t_air.grasped("p3") is False
    assert t_air._overwidth_miss is None

    # Valid M16 shank close (0.149 / 14.3 mm): accepted, NOT over-width
    t_ok = _fake_grasp_teacher(reading=0.149, gap=0.0143)
    assert t_ok.grasped("p3") is True
    assert t_ok._overwidth_miss is None

    # Aborted blocked descent with open pads (0.37): rejected, NOT falsely held and NOT over-width
    t_blk = _fake_grasp_teacher(reading=0.370, gap=0.038, blocked=True)
    assert t_blk.grasped("p3") is False
    assert t_blk._overwidth_miss is None


def _run_grasp_at_mock(cfg: ft.TeacherConfig, stall_pos: np.ndarray | None):
    p3 = _make_part("p3", "bolt_m16x50", [0.265, 0.047, 0.012], fs.LYING)
    state = fs.FastenerState(0, "bolt_and_nut_to_fixture", {"p3": p3}, {}, None, [], False)
    target_p = np.array([0.265, 0.047, 0.140], float)
    target_R = np.eye(3)
    cur_p = target_p + np.array([0.0, 0.0, 0.08], float)

    class _FakeArm:
        def step_toward(self, q, p, R, v, w):
            return np.zeros(6), 0.05, 0.0

        def fk(self, q):
            return cur_p.copy(), target_R.copy()

    class _FakeRobot:
        def __init__(self):
            self.arm = _FakeArm()
            self.live_p = cur_p.copy()

        def site_live(self):
            return self.live_p.copy(), target_R.copy()

        def joint_pos(self):
            return np.zeros(6)

        def joint_vel(self):
            return np.zeros(6)

        def grip_for_gap(self, g: float) -> float:
            return 0.37

        def gap(self) -> float:
            return 0.038

    robot = _FakeRobot()
    t = object.__new__(ft.Teacher)
    t.cfg = cfg
    t.s = state
    t.r = robot
    t.arm = robot.arm
    t.q = np.zeros(6)
    t.grip = 1.0
    t.step = 39
    t.platform = "sim"
    t.phase = "approach:p3"
    t.trace = ft.Trace()
    t.src = SimpleNamespace(inhand_reliable=False, hint=lambda *a, **k: None)
    t.preshape = lambda w: 0.37
    t._look_open = lambda name: False
    t._onedge_abort_now = lambda name: False
    t.pose = lambda name: (p3.pos.copy(), p3.R.copy())
    t.go_high = lambda *a, **k: iter(())
    t.gripper = lambda *a, **k: iter(())
    t.hold = lambda *a, **k: iter(())
    t.grasped = lambda name: False
    t._centre_plan = (0, 0.0)

    def _emit(dq, g):
        t.step += 1
        if t.phase.startswith("descend:"):
            if stall_pos is not None:
                robot.live_p = stall_pos.copy()
            else:
                # Normal smooth descent toward target_p
                d = target_p - robot.live_p
                dist = float(np.linalg.norm(d))
                if dist > 1e-4:
                    robot.live_p = robot.live_p + d * min(1.0, 0.005 / dist)
        yield (dq, g)

    t._emit = _emit

    # Bypass approach hover move; jump directly into descend via move wrapper on approach
    orig_move = ft.Teacher.move

    def _move(self, target, v, w=None, grip=None, tol_p=0.002, tol_r=0.02, max_steps=200, settle=None, stop=None):
        if self.phase.startswith("approach:"):
            return
            yield
        if stall_pos is None:
            # Reach target smoothly in 20 steps so normal-descent test checks failure-gating
            for _ in range(max_steps):
                p, _R = target() if callable(target) else target
                if float(np.linalg.norm(robot.live_p - p)) < 0.002:
                    return
                if stop is not None and stop():
                    return
                yield from self._emit(np.zeros(6), grip if grip is not None else self.grip)
            return
        yield from orig_move(self, target, v, w=w, grip=grip, tol_p=tol_p, tol_r=tol_r,
                             max_steps=max_steps, settle=settle, stop=stop)

    t.move = lambda *a, **k: _move(t, *a, **k)
    steps = list(t._grasp_at("p3", target_p, target_R, width=0.016, approach=np.array([0.0, 0.0, -1.0]), hover=0.08))
    return t, len(steps)


def test_blocked_descent_aborts_early_and_skips_close():
    # Blocked 110 mm short of target: legacy burns all 120 steps and enters close:p3
    stall = np.array([0.371, 0.025, 0.140], float)
    t_off, n_off = _run_grasp_at_mock(ft.TeacherConfig(blocked_descent_reacquire=False), stall_pos=stall)
    assert n_off == 120
    assert any(ph == "close:p3" for _, ph in t_off.trace.phases)
    assert t_off._descent_blocked is None

    # With guard on: aborts on step 19 before emitting (18 steps emitted), never enters close:p3
    t_on, n_on = _run_grasp_at_mock(ft.TeacherConfig(blocked_descent_reacquire=True), stall_pos=stall)
    assert n_on == 18
    assert not any(ph == "close:p3" for _, ph in t_on.trace.phases)
    assert t_on._descent_blocked == "p3"
    assert any("descent blocked" in e for e in t_on.trace.events)

    # Normal unobstructed descent: guard NEVER fires and proceeds to close:p3
    t_ok, n_ok = _run_grasp_at_mock(ft.TeacherConfig(blocked_descent_reacquire=True), stall_pos=None)
    assert n_ok <= 20
    assert any(ph == "close:p3" for _, ph in t_ok.trace.phases)
    assert t_ok._descent_blocked is None


def test_overwidth_miss_relook_forces_relook_and_rescan_on_first_miss():
    p3 = _make_part("p3", "bolt_m16x50", [0.265, 0.047, 0.012], fs.TILTED, stamp=28)
    seat = fs.SeatState("bore_m16", fs.HOLE, np.array([0.539, 0.050]), 0.115, 0.070, -2.04)
    goal = fs.GoalState("p3", "bore_m16")
    state = fs.FastenerState(28, "bolt_and_nut_to_fixture", {"p3": p3}, {"bore_m16": seat}, None, [goal], False)

    t = object.__new__(ft.Teacher)
    t.cfg = ft.TeacherConfig(overwidth_miss_relook=True, max_attempts=2)
    t.s = state
    t.platform = "sim"
    t.step = 165
    t.held = None
    t.trace = ft.Trace()
    t.want_kit = {"p3": "bolt_m16x50"}
    t.alias = {}
    t.touch_kit = {}
    t.suspect = {}
    t._suspect_step = {}
    t.pushes = {}
    t.pushed = {}
    t._pred_refuted = set()
    t._reopened = {}
    t._rescanned = set()
    t.miss_spots = {}
    t.head_missed = set()
    t.force_flat = set()
    t.src = SimpleNamespace(inhand_reliable=False, hint=lambda *a, **k: None)
    t.pose = lambda name: (t.s.parts[name].pos.copy(), t.s.parts[name].R.copy())
    t.state_of = lambda name: t.s.parts[name].cls()
    t._seatcheck = lambda g: None
    t.seat_ok = lambda g: False
    t.trust_own_placement = lambda g: False
    t._onedge_grasp_ok = lambda *a, **k: False
    t._order_skip = lambda g: False
    t.preshape = lambda w: 0.37
    t.gripper = lambda *a, **k: iter(())
    t.lift = lambda *a, **k: iter(())

    calls = []

    def fake_pick_side(name):
        t._grasp_est = (name, t.s.parts[name].pos.copy(), t.s.parts[name].R.copy())
        t._overwidth_miss = (name, 0.323, 0.0309)
        calls.append(("pick", name, t.s.parts[name].pos[:2].tolist()))
        return
        yield

    def fake_relook(name, force=False, at=None):
        calls.append(("relook", name, force))
        return
        yield

    def fake_rescan(name):
        calls.append(("rescan", name))
        # Rescan rediscovers real bolt 166 mm away!
        new_p3 = replace(t.s.parts[name], pos=np.array([0.405, -0.039, 0.032]), stamp=200)
        t.s = replace(t.s, parts={"p3": new_p3})
        return
        yield

    t.pick_side_bolt = fake_pick_side
    t.relook = fake_relook
    t.rescan = fake_rescan
    t.grasped = lambda name: False  # first miss triggers overwidth recovery, second terminates loop cleanly

    list(t.do_goal(goal))
    assert ("relook", "p3", True) in calls
    assert ("rescan", "p3") in calls
    assert any("over-width close (30.9 mm, r=0.323): relook" in e for e in t.trace.events)
    # Second attempt aimed at the rediscovered true bolt position, not the stale phantom
    picks = [c for c in calls if c[0] == "pick"]
    assert len(picks) == 2
    assert np.allclose(picks[0][2], [0.265, 0.047])
    assert np.allclose(picks[1][2], [0.405, -0.039])


def test_vendored_copies_expose_s7007_guards():
    from submission.teacher.ghost import fastener_teacher as vft
    from submission.teacher.ghost import perception as vsrc

    cfg = vft.TeacherConfig()
    assert hasattr(cfg, "blocked_descent_reacquire") and cfg.blocked_descent_reacquire is False
    assert hasattr(cfg, "overwidth_miss_relook") and cfg.overwidth_miss_relook is False
    assert hasattr(vsrc, "_match_guard_released")
