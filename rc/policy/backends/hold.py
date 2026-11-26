"""Hold backend: keep the current joint command and gripper. For smoke tests and as the fallback."""
from __future__ import annotations

from typing import Any

import numpy as np

from .base import Backend, Prediction


class HoldBackend(Backend):
    name = "hold"

    def predict(self, batch: dict[str, Any]) -> Prediction:
        q = np.asarray(batch["q_cmd"], dtype=np.float64)[:6]
        g = float(batch.get("gripper_cmd", 1.0))
        row = np.r_[q, g]
        return Prediction(np.tile(row, (16, 1)), {"phase": "done"})
