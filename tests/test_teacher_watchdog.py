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


def test_seat_supervise_runs_truth():
    """seat_supervise=True: washer-on-bolt and nut-in-pocket episodes run to completion on truth state (the
    supervisor's correction generators must not corrupt the held-part bookkeeping or crash the round loop)."""
    import sys
    from pathlib import Path
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT / "tools"))
    import pytest
    try:
        import eval_teacher_submission as E
        E._init("truth", "configs/fastener_tasks_v3", False, "official", cfg="seat_supervise=true")
    except SystemExit as e:                       # no engine on this box
        pytest.skip(f"engine unavailable: {e}")
    for task, seed in (("cov_washer_on_bolt", 100), ("cov_nut_m24_pocket", 100)):
        r = E.run_one((task, seed, True))
        assert isinstance(r, dict) and r.get("end_reason"), r
        assert not r.get("protective_stop") and not r.get("error"), r
