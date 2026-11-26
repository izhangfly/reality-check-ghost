"""rc.sim.rc_engine_env against a fake `rc_engine` (tests/fake_rc_engine, backed by MockCell) with the API shape
seen in the organisers' rehearsal code. Checks OUR side of the adapter: generic sim truth (rc.sim.mj_introspect)
is enough for the scripted expert, the stage labels and GT masks. Re-verify the real engine's API at kick-off."""
from pathlib import Path

import pytest

FAKE = str(Path(__file__).parent / "fake_rc_engine")


@pytest.fixture(scope="module")
def engine_env():
    import os
    import sys
    os.environ["RC_ENGINE"] = FAKE
    from rc.sim.rc_engine_env import RcEngineEnv
    env = RcEngineEnv()
    yield env
    if FAKE in sys.path:
        sys.path.remove(FAKE)
    for k in [k for k in sys.modules if k == "rc_engine" or k.startswith("rc_engine.")]:
        del sys.modules[k]


@pytest.mark.parametrize("task", ["cup_place_v0", "cup_tip_v0", "bench_lift_bottle_v0"])
def test_oracle_succeeds_through_adapter(engine_env, task):
    from rc.oracle.oracle import ScriptedOracle
    env = engine_env
    for seed in range(2):
        env.reset(task, seed)
        pv = env.privileged(masks=False)
        o = ScriptedOracle()
        o.reset(env, pv.spec)
        res = None
        for _ in range(env.episode_length):
            res = env.step(o.act(env))
            if res.done:
                break
        assert res.success, (task, seed, o.notes[-5:])
        assert env.privileged(masks=False).stage == "done"


def test_privileged_masks_names_and_goal(engine_env):
    env = engine_env
    obs = env.reset("cup_stack_v0", 0)
    pv = env.privileged()
    assert set(pv.masks) == {"overhead", "left", "right", "wrist"}
    assert pv.masks["overhead"]["robot"].sum() > 500
    assert pv.spec.target in pv.objects and pv.spec.destination in pv.objects
    assert pv.objects[pv.spec.target].color is not None
    assert "overhead" in obs.goal_images
    assert pv.extra["robot"]["held"] is False and abs(pv.extra["table_z"] - (-0.125)) < 1e-3
