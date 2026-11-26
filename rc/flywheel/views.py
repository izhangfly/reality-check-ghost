"""Painted training views for every recorded frame, made by the SAME perception code the judged
container runs (rc.perception.api). This is "segmenter-in-the-loop" training:

- backend "sam3": SAM 3 grounds the sim render exactly as it will ground real camera images.
  Highest fidelity; needs a GPU for factory throughput (Modal on the day).
- backend "gt": simulator masks + mask-noise augmentation calibrated from measured SAM 3 errors
  ($RC_STORE/cache/ghost_noise_calibration.json). Fast proxy for laptops and tests.

The goal image is used with probability p_goal; otherwise the ghost is synthesised from the instruction,
so the policy never depends on a goal image being present (it may be missing on the real arm).
"""
from __future__ import annotations

import numpy as np

from rc.common.types import THIRD_PERSON, SimObs


class GhostViewMaker:
    def __init__(self, backend: str = "gt", p_goal: float = 0.7, noise: bool = True, seed: int = 0):
        from rc.perception.api import GhostPerception, default_cfg
        cfg = default_cfg()
        cfg["backend"] = backend
        self.cfg = cfg
        self.perc = GhostPerception(cfg)
        self.backend = backend
        self.p_goal = p_goal
        self.noise = noise and backend == "gt"
        self.rng = np.random.default_rng(seed)
        self.use_goal = True
        self.step = 0

    def reset(self, episode_id: str) -> None:
        self.perc.reset(episode_id)
        self.use_goal = bool(self.rng.random() < self.p_goal)
        self.step = 0

    def __call__(self, obs: SimObs, env) -> dict[str, np.ndarray]:
        from rc.perception.api import paint
        priv = env.privileged() if self.backend == "gt" else None
        goal = obs.goal_images.get("overhead") if self.use_goal else None
        g = self.perc.ground(obs.images, obs.instruction, goal, obs.proprio, obs.step, privileged=priv)
        if self.noise:
            try:
                from rc.perception.augment import augment_grounding
                g = augment_grounding(g, seed=int(self.rng.integers(1 << 31)))
            except ImportError:
                pass
        painted = paint({c: obs.images[c] for c in THIRD_PERSON if c in obs.images}, g, self.cfg)
        self.step += 1
        return {f"{c}_ghost": painted[c] for c in THIRD_PERSON if c in painted}
