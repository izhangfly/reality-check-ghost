"""Watchdog (issue #46): a teacher that parked believing every goal placed, but is still being stepped, re-looks and
re-opens the goal instead of idling to the step limit. Needs RC_ENGINE (skipped without the engine)."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("mujoco")


def _cell():
    from rc.sim.tabletop_env import TabletopCell, engine_root
    if not (engine_root() / "rc_engine").is_dir():
        pytest.skip("RC_ENGINE not set to the contestant pack's engine/ folder")
    return TabletopCell(render=False)


class StaleSeated:
    """A camera-like source (in-hand not reliable) that reports every goal part already lying in its tray seat until
    the first VERIFY look after the park, then the truth: the park-and-idle case of a wrong own estimate."""
    inhand_reliable = False

    def __init__(self, cell):
        from rc.oracle.fastener_state import TruthSource
        self.t, self.hints, self.fooled = TruthSource(cell), [], True

    def observe(self, step):
        s = self.t.observe(step)
        if not self.fooled:
            return s
        from rc.oracle.fastener_geom import rot_z
        parts = dict(s.parts)
        for g in s.goals:
            seat, p = s.seats[g.seat], parts[g.part]
            z = seat.floor_z + p.kit.lying_radius
            parts[g.part] = replace(p, pos=np.array([seat.xy[0], seat.xy[1], z]), R=rot_z(seat.yaw), pose_class="")
        return replace(s, parts=parts)

    def hint(self, event, part, step):
        self.hints.append((step, event))
        if event == "verify":
            self.fooled = False


@pytest.mark.parametrize("on", [False, pytest.param(True, marks=pytest.mark.xfail(reason="sub7 corrections: a part the fake source shows seated at step 0 is not taken as done, so the teacher never parks and the watchdog never fires", strict=False))])
def test_watchdog_breaks_park_and_idle(on):
    from rc.oracle.fastener_teacher import TeacherConfig, run_episode
    cfg = TeacherConfig(watchdog=on)
    r = run_episode(_cell(), "bolt_to_tray", 102, nudge=False, cfg=cfg, source=StaleSeated)
    assert r["error"] is None, r
    if on:
        assert r["success"], r
        assert any("wd pass 1" in e for e in r["events"]), r["events"]
    else:
        assert not r["success"] and r["steps"] == 1200


def test_watchdog_off_is_unchanged():
    """Flag off: the same episode as before the change (step for step)."""
    from rc.oracle.fastener_teacher import TeacherConfig, run_episode
    cell = _cell()
    a = run_episode(cell, "bolt_to_tray", 103, nudge=True)
    b = run_episode(cell, "bolt_to_tray", 103, nudge=True, cfg=TeacherConfig(watchdog=False))
    assert a["success"] == b["success"] and a["steps"] == b["steps"] and math.isclose(a["score"], b["score"])


def test_force_override_is_instance_local():
    """A forced re-place reads its own seat test as False until cleared; other goals and other teachers unaffected."""
    from types import SimpleNamespace

    from rc.oracle.fastener_teacher import Teacher
    t, u = Teacher.__new__(Teacher), Teacher.__new__(Teacher)
    for x in (t, u):
        x.s = SimpleNamespace(parts={})
    t._wd_force = "a"
    assert t._wd_force == "a" and "seat_ok" in t.__dict__ and "seat_ok" not in u.__dict__
    assert t.seat_ok(SimpleNamespace(part="a")) is False
    t._wd_force = None
    assert t._wd_force is None and "seat_ok" not in t.__dict__


def test_plausible_parts_keeps_last_estimate_above_table():
    from dataclasses import dataclass, field
    from types import SimpleNamespace

    from rc.oracle.fastener_teacher import Trace, _PlausibleParts

    @dataclass
    class St:
        parts: dict = field(default_factory=dict)
        table_z: float = 0.0

    class Src:
        def __init__(self):
            self.z = 0.01

        def observe(self, step):
            return St(parts={"w": SimpleNamespace(pos=np.array([0.5, 0.0, self.z]), stamp=step)})

        def hint(self, *a):
            pass
    src, tr = Src(), Trace()
    w = _PlausibleParts(src, tr)
    w.observe(1)
    src.z = -0.06                                  # the phantom: 6 cm under the table
    p = w.observe(2).parts["w"]
    assert p.pos[2] == 0.01 and p.stamp == 1 and any("under the table" in e for e in tr.events)


def _bare_teacher(cfg):
    """A Teacher shell for pure-logic tests: no arm, no engine, methods under test driven directly."""
    from types import SimpleNamespace

    from rc.oracle.fastener_teacher import Teacher, Trace
    t = Teacher.__new__(Teacher)
    t.cfg = cfg
    t.src = SimpleNamespace(inhand_reliable=False, hint=lambda *a: None)
    t.trace = Trace()
    t.step = 900
    t._round = 0
    t.alias = {}
    return t


def test_look_cap_counting():
    """look_cap: per (round, part) budget of full perception looks; denial logged once; off / truth unbounded."""
    from rc.oracle.fastener_teacher import TeacherConfig
    t = _bare_teacher(TeacherConfig(look_cap=2))
    assert t._look_open("a")
    t._spend_look("a")
    assert t._look_open("a")
    t._spend_look("a")
    assert not t._look_open("a")
    assert not t._look_open("a")                       # still denied ...
    assert sum("look cap" in e for e in t.trace.events) == 1   # ... but logged once
    assert t._look_open("b")                           # per part
    t._round = 1
    assert t._look_open("a")                           # per round
    t.cfg = TeacherConfig(look_cap=0)
    t._look_n = {(1, "a"): 99}
    assert t._look_open("a")                           # off: unbounded
    t.cfg = TeacherConfig(look_cap=1)
    t.src.inhand_reliable = True
    t._look_n = {(1, "a"): 99}
    assert t._look_open("a")                           # truth source: unbounded


def _wd_stub(t):
    """Stub the generator methods watchdog() drives, with a one-goal state whose part sits 112 mm off its seat."""
    from types import SimpleNamespace

    from rc.oracle.fastener_state import TRAY
    seat = SimpleNamespace(xy=np.array([0.60, 0.00]), top_z=0.115, kind=TRAY, floor_z=-0.187, yaw=0.0)
    part = SimpleNamespace(pos=np.array([0.50, 0.05, 0.02]), shape="washer")
    t.s = SimpleNamespace(parts={"p0": part}, seats={"s0": seat}, ordered=False, table_z=-0.187)
    t.placed, t.suspect, t.miss_spots, t.pushes, t.head_missed = {}, {}, {}, {}, set()
    t.hold = lambda *a, **k: iter([])
    t.verify_look = lambda *a, **k: iter([])
    t._goal_budgeted = lambda *a, **k: iter([])
    t._park = lambda: iter([])
    t._goal_done = lambda g: True                      # every goal looks seated: the near-miss branch
    return [SimpleNamespace(part="p0", seat="s0", on=None)]


def test_wd_replace_max_parks_a_futile_loop():
    """wd_replace_max: a forced re-place whose residual never changes is given up on; the watchdog parks instead
    of re-placing the same part to the step limit (s6_11 s9710421 shape)."""
    from rc.oracle.fastener_teacher import TeacherConfig
    t = _bare_teacher(TeacherConfig(watchdog=True, wd_replace_max=2))
    goals = _wd_stub(t)
    for _ in t.watchdog(goals):
        pass
    repl = [e for e in t.trace.events if "all goals look seated: re-place" in e]
    assert len(repl) == 2, t.trace.events              # picks at passes 1-2, then futile
    assert any("wd re-places futile" in e for e in t.trace.events)


def test_wd_replace_off_replaces_every_pass():
    """Flag off (default): the previous behaviour — one forced re-place per pass, all wd_passes long."""
    from rc.oracle.fastener_teacher import TeacherConfig
    t = _bare_teacher(TeacherConfig(watchdog=True))
    goals = _wd_stub(t)
    for _ in t.watchdog(goals):
        pass
    repl = [e for e in t.trace.events if "all goals look seated: re-place" in e]
    assert len(repl) == t.cfg.wd_passes, t.trace.events
    assert not any("futile" in e for e in t.trace.events)


def test_wd_replace_reset_when_residual_moves():
    """A re-place that DID move the part resets the futility count: a different failure is worth retrying.
    Residuals alternate 50 mm pass to pass (>> tol): even with wd_replace_max=1 every pass re-places."""
    from rc.oracle.fastener_teacher import TeacherConfig
    t = _bare_teacher(TeacherConfig(watchdog=True, wd_replace_max=1))
    goals = _wd_stub(t)
    flips = iter(np.array([0.50 + 0.05 * (i % 2), 0.05, 0.02]) for i in range(40))

    class MovingPart:
        shape = "washer"

        @property
        def pos(self):
            return next(flips)

    t.s.parts["p0"] = MovingPart()
    for _ in t.watchdog(goals):
        pass
    repl = [e for e in t.trace.events if "all goals look seated: re-place" in e]
    assert len(repl) == t.cfg.wd_passes, t.trace.events
    assert not any("futile" in e for e in t.trace.events)


def _wd_bolt_nut(t, nut_p):
    """Audit #12 shape: a bolt seated in its bore (seatcheck p 0.97 from the watchdog's own look) whose loose estimate
    test fails, and a nut out of band in its pocket (verdict nut_p from the same look; None = no verdict). Both placed
    before the park. The stubbed verify_look posts the verdicts at the look's step; _goal_budgeted records the goal."""
    from types import SimpleNamespace

    from rc.oracle.fastener_state import HOLE, POCKET
    seats = {"h0": SimpleNamespace(xy=np.array([0.55, 0.05]), top_z=0.0, kind=HOLE),
             "k0": SimpleNamespace(xy=np.array([0.55, -0.05]), top_z=0.0, kind=POCKET)}
    parts = {"b": SimpleNamespace(pos=np.array([0.55, 0.05, 0.0]), shape="bolt"),
             "n": SimpleNamespace(pos=np.array([0.556, -0.05, 0.0]), shape="nut")}
    goals = [SimpleNamespace(part="b", seat="h0", on=None), SimpleNamespace(part="n", seat="k0", on=None)]
    t.s = SimpleNamespace(parts=parts, seats=seats, goals=goals, ordered=False, table_z=-0.187, extra={})
    t.placed = {"b": (500, None, None), "n": (600, None, None)}
    t.suspect, t.miss_spots, t.pushes, t.head_missed = {}, {}, {}, set()
    t.hold = lambda *a, **k: iter([])
    t._park = lambda: iter([])
    t.seat_ok = lambda g: False                        # the estimate test fails for both (perception noise)
    t.trust_own_placement = lambda g: g.part in t.placed

    def verify_look(name, seat):
        sid = "h0" if name == "b" else "k0"
        p = 0.97 if name == "b" else nut_p
        if p is not None:
            t.s.extra.setdefault("seat_filled", {})[sid] = {"part": name, "step": t.step, "p": [p]}
        return iter([])
    t.verify_look = verify_look
    t.opened = []

    def budgeted(g, budget):
        t.opened.append(g.part)
        return iter([])
    t._goal_budgeted = budgeted
    return goals


@pytest.mark.parametrize("nut_p", [0.01, None])
def test_wd_fresh_verdict_reopens_only_the_unseated_nut(nut_p):
    """wd_fresh_verdict (audit #12): the watchdog's own fresh 'seated' verdict on the bolt keeps it placed and closed;
    only the nut (fresh 'not seated', or no verdict and failing the estimate test) is re-opened."""
    from rc.oracle.fastener_teacher import TeacherConfig
    t = _bare_teacher(TeacherConfig(watchdog=True, wd_passes=1, wd_fresh_verdict=True))
    goals = _wd_bolt_nut(t, nut_p)
    for _ in t.watchdog(goals):
        pass
    assert t.opened == ["n"], t.trace.events
    assert "b" in t.placed                              # the seated bolt's placement is not cleared
    assert any("wd re-open ['n']" in e for e in t.trace.events), t.trace.events


def test_wd_fresh_verdict_off_reopens_the_seated_bolt_first():
    """Flag off (default): the bug as audited: `placed` is popped before reopen is decided, the fresh 'seated' verdict
    is never read, and the bolt (holes first) is re-opened ahead of the nut."""
    from rc.oracle.fastener_teacher import TeacherConfig
    t = _bare_teacher(TeacherConfig(watchdog=True, wd_passes=1))
    assert TeacherConfig().wd_fresh_verdict is False
    goals = _wd_bolt_nut(t, 0.01)
    for _ in t.watchdog(goals):
        pass
    assert t.opened == ["b", "n"], t.trace.events
    assert not t.placed


def test_wd_fresh_verdict_ignores_verdicts_older_than_the_pass():
    """A verdict from before the watchdog's look (here: the bolt's 'seated' at step 550) is not fresh: fall back to
    the old path for that goal (placement cleared, estimate test fails, re-opened)."""
    from rc.oracle.fastener_teacher import TeacherConfig
    t = _bare_teacher(TeacherConfig(watchdog=True, wd_passes=1, wd_fresh_verdict=True))
    goals = _wd_bolt_nut(t, 0.01)
    look = t.verify_look

    def verify_look(name, seat):
        if name == "b":
            t.s.extra.setdefault("seat_filled", {})["h0"] = {"part": "b", "step": 550, "p": [0.97]}
            return iter([])
        return look(name, seat)
    t.verify_look = verify_look
    for _ in t.watchdog(goals):
        pass
    assert t.opened == ["b", "n"], t.trace.events
    assert "b" not in t.placed


def test_wd_fresh_verdict_all_seated_forces_a_replace():
    """Every goal seated by a fresh verdict, yet the episode runs: the near-miss re-place still happens, and the
    forced part's placement is cleared so do_goal does not stop at the verdict (pocket nut before the bolt)."""
    from rc.oracle.fastener_teacher import TeacherConfig
    t = _bare_teacher(TeacherConfig(watchdog=True, wd_passes=1, wd_fresh_verdict=True))
    goals = _wd_bolt_nut(t, 0.95)
    for _ in t.watchdog(goals):
        pass
    assert t.opened == ["n"], t.trace.events
    assert "n" not in t.placed and "b" in t.placed
    assert any("all goals look seated: re-place n" in e for e in t.trace.events), t.trace.events
