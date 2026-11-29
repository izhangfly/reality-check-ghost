"""bore_stall_recovery (#191): a bolt whose descent into its bore stalls above the insert depth is lifted and
circled outward under a light press until the tool drops. Unit tests on a bare Teacher over a point 'arm' and a flat
rim with a hole in it (numpy only); the flag-off check runs the engine when it is there."""
from __future__ import annotations

import inspect
import os
from types import SimpleNamespace

import numpy as np
import pytest

from rc.oracle.fastener_teacher import Teacher, TeacherConfig

DT = 0.05
RIM_Z, DEPTH_Z = 0.100, 0.060          # site height when the tip sits on the rim / at the insert depth


class _Arm:
    """The command is the site position itself (q = xyz), one step moves it at most v * DT."""

    def fk(self, q):
        return np.asarray(q, float).copy(), np.eye(3)

    def step_toward(self, q, p_des, R_des, vmax, wmax, iters=2):
        ep = np.asarray(p_des, float) - q
        n = float(np.linalg.norm(ep))
        return ep * min(1.0, vmax * DT / max(n, 1e-9)), n, 0.0


class _Rig(Teacher):
    """A Teacher with the insert's surroundings only: the tool follows its command, but cannot go under the rim
    unless it is within `capture` of the hole axis `hole` (xy)."""

    def __init__(self, hole, capture=0.0015, start_xy=(0.0, 0.0), **cfg):
        self.cfg = TeacherConfig(bore_stall_recovery=True, **cfg)
        self.arm = _Arm()
        self.q = np.array([start_xy[0], start_xy[1], RIM_Z + 0.02])
        self.hole, self.capture = (None if hole is None else np.asarray(hole, float)), capture
        self.live = self.q.copy()
        self.r = SimpleNamespace(site_live=lambda: (self.live.copy(), np.eye(3)))
        self.trace = SimpleNamespace(events=[])
        self.step, self.last_descend, self.sent = 0, False, []
        self.late = False

    def _floor(self, xy) -> float:
        over = self.hole is not None and float(np.linalg.norm(np.asarray(xy) - self.hole)) <= self.capture
        return DEPTH_Z if over else RIM_Z

    def _emit(self, dq, grip):
        self.q = self.q + np.asarray(dq, float)
        self.live = np.array([self.q[0], self.q[1], max(self.q[2], self._floor(self.q[:2]))])
        self.step += 1
        self.sent.append(np.asarray(dq, float).copy())
        yield (dq, grip)

    def move(self, target, v, w=None, grip=None, tol_p=0.002, tol_r=0.02, max_steps=200, settle=None, stop=None):
        for _ in range(max_steps):
            dq, ep, _ = self.arm.step_toward(self.q, target[0], target[1], v, 0.5)
            if ep < tol_p:
                return
            yield from self._emit(dq, grip)

    def out_of_time(self):
        return self.late

    def target(self, d):
        return np.array([d[0], d[1], DEPTH_Z]), np.eye(3)

    def descend(self):
        return list(self.descend_watch(lambda: self.target(np.zeros(3)), self.cfg.v_fine))

    def recover(self, tries=None):
        gen = self.bore_stall_recover("bolt", self.target, self.cfg.bore_stall_tries if tries is None else tries)
        acts = []
        while True:
            try:
                acts.append(next(gen))
            except StopIteration as stop:
                return acts, stop.value


def test_flag_defaults_off_and_is_one_gate():
    assert TeacherConfig().bore_stall_recovery is False
    src = inspect.getsource(Teacher)
    assert src.count("self.cfg.bore_stall_recovery") == 1          # one `if` in the insert, nothing else reads it


def test_stall_detected_recovery_finds_the_bore():
    t = _Rig(hole=(0.003, 0.0))                 # the bore axis is 3 mm from where the tip came down
    t.descend()
    assert not t.last_descend and t.live[2] == pytest.approx(RIM_Z)      # stalled on the rim, 40 mm above depth
    assert t.bore_stalled(DEPTH_Z)
    acts, used = t.recover()
    assert used == 1 and len(acts) > 10
    assert t.last_descend and t.live[2] == pytest.approx(DEPTH_Z, abs=0.0015)
    ev = " | ".join(t.trace.events)
    assert "insert stalled 40.0 mm above depth: lift and circle out (try 1)" in ev and "dropped at" in ev
    assert float(np.linalg.norm(t.live[:2] - t.hole)) <= t.capture + 1e-9


def test_recovery_lifts_then_circles_out_under_a_light_press():
    t = _Rig(hole=None)
    t.descend()
    n0 = len(t.sent)
    z, r = [], []
    gen = t.bore_stall_recover("bolt", t.target, 1)
    for _ in gen:
        z.append(t.q[2])
        r.append(float(np.hypot(t.q[0], t.q[1])))
    cfg = t.cfg
    assert max(z) == pytest.approx(RIM_Z + cfg.bore_stall_lift, abs=0.0011)          # lift 8 mm above the stall
    top = z.index(max(z))                                                            # after the lift: the circle
    assert min(z[top:]) >= RIM_Z - cfg.bore_stall_press - 1e-9                       # never pressed deeper than 3 mm
    assert max(r) <= cfg.bore_stall_r1 + 1e-9 and max(r) > cfg.bore_stall_r0         # circled out to 4 mm, no further
    assert len(t.sent) - n0 <= 1 + 40 + cfg.bore_stall_steps


def test_no_stall_no_extra_actions():
    t = _Rig(hole=(0.0, 0.0), capture=0.01)     # over the bore: the descent follows
    t.descend()
    assert t.last_descend
    q0, n0 = t.q.copy(), len(t.sent)
    acts, used = t.recover()
    assert used == 0 and acts == [] and len(t.sent) == n0 and np.array_equal(t.q, q0) and t.trace.events == []


def test_shallow_stall_is_not_a_stall():
    # held up 5 mm above depth (under bore_stall_above): the seat's own finish handles it, no recovery
    t = _Rig(hole=None)
    t.q = np.array([0.0, 0.0, DEPTH_Z - 0.01])
    t.live = np.array([0.0, 0.0, DEPTH_Z + 0.005])
    assert not t.bore_stalled(DEPTH_Z)
    acts, used = t.recover()
    assert used == 0 and acts == []


def test_stall_must_hold_on_two_consecutive_steps():
    t = _Rig(hole=None)
    t.descend()
    real = t._emit

    def freed(dq, grip):                         # the part slips free during the confirming step
        yield from real(dq, grip)
        t.live = t.q.copy()
    t._emit = freed
    acts, used = t.recover()
    assert used == 0 and len(acts) == 1 and not np.any(acts[0][0]) and t.trace.events == []


def test_cap_of_two_tries():
    t = _Rig(hole=None)                         # no bore within reach: every try ends without a drop
    t.descend()
    n0 = len(t.sent)
    acts, used = t.recover()
    assert used == 2 and not t.last_descend
    assert sum("lift and circle out" in e for e in t.trace.events) == 2
    assert sum("no drop in 48 steps" in e for e in t.trace.events) == 2
    assert len(t.sent) - n0 <= 1 + 2 * (40 + t.cfg.bore_stall_steps)
    # the insert's counter hands on what is left: nothing more once both are spent
    acts, used = t.recover(tries=0)
    assert used == 0 and acts == []


def test_second_try_circles_the_other_way():
    t = _Rig(hole=None)
    t.descend()
    turn = []
    prev = None
    for _ in t.bore_stall_recover("bolt", t.target, 2):
        if t.q[2] < RIM_Z and float(np.hypot(t.q[0], t.q[1])) > 0.0015:
            ang = float(np.arctan2(t.q[1], t.q[0]))
            if prev is not None and prev[0] == len(t.trace.events):
                turn.append((len(t.trace.events), float(np.sign(np.sin(ang - prev[1])))))
            prev = (len(t.trace.events), ang)
    first = {s_ for n, s_ in turn if n == 1}
    second = {s_ for n, s_ in turn if n == 3}
    assert first == {1.0} and second == {-1.0}


def test_out_of_time_no_recovery():
    t = _Rig(hole=(0.003, 0.0))
    t.descend()
    t.late = True
    acts, used = t.recover()
    assert used == 0 and acts == []


def test_flag_off_same_actions_on_the_engine():
    """bolt_and_nut_to_fixture seed 0, truth state: every action with the flag at its default equals the action with
    the flag forced on in an episode that never stalls, and the flag-off insert never calls the recovery."""
    if not os.environ.get("RC_ENGINE"):
        pytest.skip("RC_ENGINE not set")
    try:
        from rc.sim.tabletop_env import TabletopCell
        from tools.eval_fastener import truth_parts  # noqa: F401
        cell = TabletopCell(render=False)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"engine not available: {exc}")
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for p in (str(root / "tools"), str(root / "submission" / "teacher")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import eval_teacher_submission as ets
    import ghost.fastener_teacher as ft

    def run(flag):
        calls, orig_init, orig_rec = [], ft.TeacherConfig.__init__, ft.Teacher.bore_stall_recover

        def init(self, *a, **k):
            orig_init(self, *a, **k)
            if flag is not None:
                self.bore_stall_recovery = flag

        def rec(self, *a, **k):
            calls.append(self.step)
            return (yield from orig_rec(self, *a, **k))

        ft.TeacherConfig.__init__, ft.Teacher.bore_stall_recover = init, rec
        try:
            cell.reset("bolt_and_nut_to_fixture", 0)
            ets._W.update(cell=cell, state="truth", limits="official", phase_errors=False, profile="public")
            row = ets.run_one(("bolt_and_nut_to_fixture", 0, True))
        finally:
            ft.TeacherConfig.__init__, ft.Teacher.bore_stall_recover = orig_init, orig_rec
        return row, calls

    off, calls_off = run(None)
    on, calls_on = run(True)
    assert calls_off == [] and off["success"]
    assert (off["steps"], off["points"], off["events"]) == (on["steps"], on["points"], on["events"])
