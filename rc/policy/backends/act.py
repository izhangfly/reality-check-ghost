"""ACT checkpoint (LeRobot 0.7.0): deterministic, no language. Cameras map by key name first
(observation.images.overhead ...), else positionally overhead, left, right, wrist."""
from __future__ import annotations

from .lerobot_common import LeRobotBackend


class ACTBackend(LeRobotBackend):
    name = "act"
    policy_type = "act"
    default_view_order = ("overhead", "left", "right", "wrist")
    flow = False
    uses_text = False
