"""Exercise the v3 goal envelope through the learned policy's ordinary act entry point."""
import numpy as np
import pytest

from rc.common.types import HOME_Q, encode_jpeg_b64
from rc.perception.masks import iou
from rc.policy.config import write_example_weights
from rc.policy.main import RCPolicy


@pytest.mark.parametrize("bad_left, expected", [(False, "left"), (True, "right")])
def test_v3_camera_goal_reaches_grounding(tmp_path, monkeypatch, bad_left, expected):
    write_example_weights(tmp_path, "hold", observation="painted", warmup=False,
                          perception={"backend": "color", "use_text_route": False})
    monkeypatch.setenv("RC_WEIGHTS_DIR", str(tmp_path))
    policy = RCPolicy()
    policy.load()
    def frame(x):
        rgb = np.full((180, 320, 3), 130, np.uint8)
        rgb[65:100, x:x + 38] = (225, 30, 30)
        return encode_jpeg_b64(rgb)

    images = {"left": frame(60), "right": frame(187), "wrist": frame(107)}
    goals = {"left": frame(148), "right": frame(102), "wrist": images["wrist"]}
    if bad_left:
        goals["left"] = "invalid JPEG"
    obs = {"episode_id": "change-pose", "step": 0, "images": images, "goal": goals,
           "proprio": {"joint_pos": list(HOME_Q)}, "instruction": "move the red object"}
    policy.act(obs)
    perc = policy._perception
    assert "goal_diff" in perc.episode.grounding.source
    assert perc.last_full_info["goal_camera"] == expected
    target = np.zeros((180, 320), bool)
    x = 60 if expected == "left" else 187
    target[65:100, x:x + 38] = True
    assert iou(perc.episode.grounding.target[expected], target) > 0.8
    ghost = np.zeros_like(target)
    x = 148 if expected == "left" else 102
    ghost[65:100, x:x + 38] = True
    assert iou(perc.episode.grounding.ghost_mask[expected], ghost) > 0.8
    same_request = dict(obs, goal=dict(reversed(goals.items())))
    assert policy.act(same_request) == policy.act(obs)
    assert len(perc.episode.log) == 1
    # An unpaired goal may arrive later; retain the raw wrist and discard the old comparison.
    obs.update(step=1, goal={"wrist": goals["wrist"]})
    policy.act(obs)
    assert "goal_diff" not in perc.episode.grounding.source
