"""Numpy-only phase head inference (trained by rc/train/phase_head.py). Safe in the judged container."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class PhaseHead:
    """Numpy-only inference, safe inside the judged container."""

    def __init__(self, path: str | Path):
        z = np.load(Path(path) / "phase_head.npz")
        self.mu, self.sd = z["mu"], z["sd"]
        self.layers = []
        i = 0
        while f"p.{i}.weight" in z:
            self.layers.append((z[f"p.{i}.weight"], z[f"p.{i}.bias"]))
            i += 2
        self.stages = json.loads((Path(path) / "phase_head.json").read_text())["stages"]

    def probs(self, state20: np.ndarray) -> np.ndarray:
        h = (np.asarray(state20, dtype=np.float32) - self.mu) / self.sd
        for j, (wt, b) in enumerate(self.layers):
            h = h @ wt.T + b
            if j < len(self.layers) - 1:
                h = np.maximum(h, 0)
        e = np.exp(h - h.max())
        return e / e.sum()

    def phase(self, state20: np.ndarray) -> str:
        return self.stages[int(np.argmax(self.probs(state20)))]
