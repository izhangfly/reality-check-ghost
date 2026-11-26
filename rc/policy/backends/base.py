"""Backend interface.

A backend gets one prepared batch per /act request and returns ABSOLUTE joint targets plus the
gripper opening, one row per future 50 ms step: shape (T, 7), row 0 = this step. The chunker and
safety layer decide how many rows are sent and turn them into clipped joint deltas.

Batch keys (built by rc.policy.main.RCPolicy):
    episode_id, step (int), seed (int, blake2s of episode_id:step)
    instruction (str, raw), text (str, grounded or raw per config), task_id (str)
    images   dict cam -> HxWx3 uint8 RGB, decoded (aliases resolved: top -> overhead)
    views    dict cam -> HxWx3 uint8 the backend should look at (painted third-person + raw wrist,
             or raw when config.observation == "raw")
    goal     HxWx3 uint8 or None
    proprio  rc.common.types.Proprio (measured)
    q_cmd    (6,) current joint COMMAND estimate (what deltas are added to)
    gripper_cmd  float, last commanded opening
    grounding    rc.common.types.Grounding or None
    episode  dict, per-episode scratch space the backend may keep state in
    slip     bool, safety layer suspects the object slipped (regrasp wanted)
    cfg      rc.policy.config.PolicyConfig
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class Prediction:
    targets: np.ndarray                      # (T, 7) absolute joint targets (rad) + gripper [0,1]
    aux: dict[str, Any] = field(default_factory=dict)
    # recognised aux keys: phase (str), phase_logits (array) + phase_names (list[str]),
    # spread (float, rad: disagreement of two seeded samples), info (dict, debug only)


class Backend:
    name = "base"
    needs_grounding = False                  # True: RCPolicy runs perception even for raw views

    def load(self, weights_dir: Path, device: str, cfg: Any) -> None:
        """Load everything from weights_dir. Must not touch the network."""

    def reset(self, episode: dict) -> None:
        """New episode (episode dict is fresh)."""

    def predict(self, batch: dict[str, Any]) -> Prediction:
        raise NotImplementedError
