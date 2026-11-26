"""Scripted oracle success per task. Fast: 5 seeds, DR off. Slow (RC_SLOW=1): 20 seeds DR off and DR on."""
from __future__ import annotations

import os

import numpy as np
import pytest

from rc.common.types import TASK_IDS, DRConfig

SLOW = os.environ.get("RC_SLOW") == "1"


@pytest.fixture(scope="module")
def env():
    from rc.sim.mockcell import MockCell
    return MockCell(render=False)


def _rate(env, task, seeds, dr=None):
    from rc.oracle.oracle import ScriptedOracle, rollout
    return float(np.mean([rollout(env, task, s, dr=dr, oracle=ScriptedOracle())["success"] for s in seeds]))


@pytest.mark.parametrize("task", TASK_IDS)
def test_oracle_success_5_seeds(env, task):
    assert _rate(env, task, range(5)) >= 0.9


def test_ik_tracks_targets():
    from rc.common.types import HOME_Q
    from rc.oracle.ik import Kinematics, down_frame
    k = Kinematics()
    q = np.array(HOME_Q)
    for tgt in ([0.75, -0.25, -0.05], [0.95, 0.25, 0.10], [0.85, 0.0, -0.09]):
        for _ in range(60):
            p, _ = k.fk(q)
            d = np.asarray(tgt) - p
            step = p + d * min(1.0, 0.02 / max(np.linalg.norm(d), 1e-9))
            q = q + k.step_toward(q, step, down_frame(1.0))
        p, R = k.fk(q)
        assert np.linalg.norm(p - tgt) < 2e-3 and R[2, 2] < -0.999


def test_oracle_resumes_after_restore():
    """Closed loop: restore a mid-episode snapshot into a fresh oracle and it still finishes."""
    from rc.oracle.oracle import ScriptedOracle
    from rc.sim.mockcell import MockCell
    e = MockCell(render=False)
    e.reset("cup_place_v0", 4)
    o = ScriptedOracle()
    o.reset(e, e.ep.spec)
    for _ in range(40):
        e.step(o.act(e))
    blob = e.snapshot()
    e.reset("cup_lift_v0", 0)
    e.restore(blob)
    o2 = ScriptedOracle()
    o2.reset(e, e.privileged(masks=False).spec)
    res = None
    for _ in range(300 - 40):
        res = e.step(o2.act(e))
        if res.done:
            break
    assert res.success


@pytest.mark.slow
@pytest.mark.skipif(not SLOW, reason="set RC_SLOW=1 (about 1 min)")
@pytest.mark.parametrize("task", TASK_IDS)
def test_oracle_success_20_seeds_slow(env, task):
    assert _rate(env, task, range(20)) >= 0.9


@pytest.mark.slow
@pytest.mark.skipif(not SLOW, reason="set RC_SLOW=1 (about 1 min)")
@pytest.mark.parametrize("task", TASK_IDS)
def test_oracle_success_20_seeds_dr_on_slow(task):
    from rc.sim.mockcell import MockCell
    e = MockCell(render=False, slip_prob=0.5)
    dr = DRConfig(light=1, texture=1, camera_pose=1, object_pose=1)
    assert _rate(e, task, range(20), dr) >= 0.9
