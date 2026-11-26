"""Regression: on MockCell scenes with distractors, no distractor may be painted bright (target, destination,
robot or ghost) in any third-person camera. Oracle-driven so mid-episode frames (grasp, carry) are covered."""
import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from rc.common.types import THIRD_PERSON, DRConfig  # noqa: E402
from rc.perception.api import GhostPerception, default_cfg  # noqa: E402
from rc.perception.masks import dilate  # noqa: E402

CASES = [("cup_lift_v0", 0), ("cup_pick_red_v0", 1), ("cup_place_v0", 2)]


def _env():
    try:
        from rc.oracle.oracle import ScriptedOracle
        from rc.sim.mockcell import MockCell
        return MockCell(320, 240), ScriptedOracle()
    except Exception as e:      # noqa: BLE001  (no GL context / sim not importable on this machine)
        pytest.skip(f"MockCell unavailable: {e}")


@pytest.mark.parametrize("task,seed", CASES)
def test_distractors_never_highlighted(task, seed):
    env, oracle = _env()
    obs = env.reset(task, seed, DRConfig(seed=seed, distractors=3))
    priv = env.privileged()
    oracle.reset(env, priv.spec)
    cfg = default_cfg()
    cfg["backend"] = "gt"
    perc = GhostPerception(cfg)
    perc.reset(f"{task}-{seed}")
    spec = priv.spec
    task_names = {spec.target, spec.destination}
    checked = 0
    for step in range(160):
        if step % 8 == 0:
            priv = env.privileged()
            g = perc.ground(obs.images, obs.instruction, obs.goal_images.get("overhead"), obs.proprio, obs.step,
                            privileged=priv)
            for c in THIRD_PERSON:
                masks = priv.masks.get(c, {})
                bright = g.target[c] | g.destination[c] | g.robot[c] | dilate(g.ghost_mask[c], 2)
                for name, m in masks.items():
                    if name in task_names or name == "robot" or m.sum() < 15:
                        continue
                    # pixels of this non-task object that are painted bright (allow the robot's own occlusion
                    # boundary and the ghost of the target to touch it a little)
                    leak = (m & bright & ~dilate(masks.get("robot", np.zeros_like(m)), 2)).sum() / m.sum()
                    assert leak < 0.15, (task, seed, obs.step, c, name, round(float(leak), 2), g.source)
                    checked += 1
        act = oracle.act(env)
        res = env.step(act)
        obs = res.obs
        if res.done:
            break
    assert checked > 10
