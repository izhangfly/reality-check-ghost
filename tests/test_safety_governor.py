"""Governor contract tests: no protective stops on adversarial motion in the real engine.

Needs RC_ENGINE (the participant pack engine) on sys.path; skipped otherwise.
"""
import os
import sys

import numpy as np
import pytest

pytest.importorskip("mujoco")

engine_path = os.environ.get("RC_ENGINE")
if engine_path and engine_path not in sys.path:
    sys.path.insert(0, engine_path)
tabletop = pytest.importorskip("rc_engine.tasks.tabletop")

from rc_engine.schema import JointDelta  # noqa: E402
from rc_engine.embodiment import HOME_Q  # noqa: E402

from tools.safety_governor.governor import Governor  # noqa: E402

TASKS = os.path.join(engine_path or "", "rc_engine", "assets", "tasks")
PATTERNS = [
    [0.05, 0, 0, 0, 0, 0],
    [-0.05, 0, 0, 0, 0, 0],
    [0, 0, 0.05, 0, 0, 0],
    [0, 0, -0.05, 0, 0, 0],
    [0.05] * 6,
    [0, -0.05, 0.03, 0, 0, 0.02],
]


@pytest.mark.skipif(not engine_path or not os.path.isdir(TASKS), reason="RC_ENGINE pack engine not available")
@pytest.mark.parametrize("dq", PATTERNS)
def test_adversarial_never_stops(dq):
    import json
    task = tabletop.TableTask.from_json(
        json.loads(open(os.path.join(TASKS, "bolt_to_tray.json")).read()), default_visibility="public")
    env = tabletop.TabletopEnv(task)
    env.render = False
    env.reset(seed=0)
    gov = Governor(speed_cap=0.45)
    q_cmd = np.array(HOME_Q)
    for _ in range(60):
        v = gov.filter(dq, q_cmd, q_cmd)
        q_cmd = q_cmd + v
        env.step(JointDelta(tuple(float(x) for x in v), 1.0))
        assert env.protective_stop is None, env.protective_stop


def test_filter_is_pure():
    gov = Governor()
    dq = np.array([0.01] * 6)
    q = np.array(HOME_Q)
    out = gov.filter(dq, q, q)
    assert out.shape == (6,)
    assert np.abs(out).max() <= 0.05
