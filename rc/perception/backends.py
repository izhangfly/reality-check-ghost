"""Backend protocol + factory. A backend turns {image_key: RGB} and text prompts into instances.

image keys are camera names plus "goal" (the goal image, overhead camera). Output:
    {image_key: {prompt: [Instance, ...]}}   (instances sorted by descending score)
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from rc.common.types import Privileged

from .masks import Instance


class Backend(Protocol):
    name: str

    def segment(self, images: dict[str, np.ndarray], prompts: list[str],
                privileged: Privileged | None = None) -> dict[str, dict[str, list[Instance]]]: ...


def make_backend(cfg: dict) -> Backend:
    name = cfg.get("backend", "sam3")
    if name == "gt":
        from .gt_backend import GTBackend
        return GTBackend(cfg)
    if name == "color":
        from .color_backend import ColorBackend
        return ColorBackend(cfg)
    if name == "sam3":
        from .sam3_backend import Sam3Backend
        return Sam3Backend(cfg)
    raise ValueError(f"unknown perception backend {name!r}")


ROBOT_WORDS = ("robot", "gripper", "arm", "finger", "ur10e", "ur12e", "ur5e", "2f85", "2f140", "robotiq", "link",
               "wrist", "shoulder", "elbow", "forearm", "base_link", "pad", "knuckle")
NON_OBJECT_WORDS = ("table", "floor", "ground", "wall", "background", "world", "mount", "stand", "plane", "light")


def is_robot_prompt(prompt: str) -> bool:
    p = prompt.lower()
    return any(w in p for w in ("robot", "gripper", "arm"))
