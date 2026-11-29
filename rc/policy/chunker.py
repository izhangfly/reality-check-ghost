"""Phase-aware adaptive chunking with soft inpainting (docs/GHOST.md 2.4).

Horizon by phase: transport 16, approach 12, pre-grasp / place / release 4, gripper event 2. The
phase comes from the backend (aux["phase"] or phase logits) or, without one, from proprio: gripper
command or measurement changing, TCP speed and height. A sample spread above `spread_ref` (two
seeded flow samples disagree) shortens the horizon further, a cheap GeoAAC stand-in.

Overlap: the unexecuted tail of the previous prediction is kept, aligned to absolute steps. The new
prediction's first `blend_steps` rows are blended toward it (weight blend_w0 decaying linearly to 0),
so consecutive chunks join without a jump. The gripper column always follows the new prediction.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..common.types import DT, EPISODE_STEPS, MAX_CHUNK

CHUNK_PHASES = ("transport", "approach", "pre_grasp", "place", "release", "gripper_event", "done")

# progress-graph stage reached -> what the arm is doing next
STAGE_TO_PHASE = {
    "start": "approach", "reached": "pre_grasp", "grasped": "gripper_event", "lifted": "transport",
    "transported": "place", "placed": "release", "released": "approach", "done": "done",
    "pregrasp": "pre_grasp", "grasp": "gripper_event", "lift": "transport", "carry": "transport",
    "lower": "place", "open": "release", "close": "gripper_event", "retreat": "approach", "hover": "approach",
}


def normalise_phase(name: Any) -> str | None:
    if not isinstance(name, str) or not name:
        return None
    n = name.strip().lower().replace("-", "_").replace(" ", "_")
    if n in CHUNK_PHASES:
        return n
    return STAGE_TO_PHASE.get(n)


def phase_from_aux(aux: dict[str, Any]) -> str | None:
    p = normalise_phase(aux.get("phase"))
    if p:
        return p
    logits, names = aux.get("phase_logits"), aux.get("phase_names")
    if logits is not None and names:
        arr = np.asarray(logits, dtype=np.float64).reshape(-1)
        if arr.size == len(names):
            return normalise_phase(names[int(np.argmax(arr))])
    return None


def gripper_switch_index(targets: np.ndarray, gripper_cmd: float) -> int | None:
    """First row whose gripper command is on the other side of 0.5 from the current command."""
    g = np.asarray(targets[:, 6], dtype=np.float64)
    closed_now = gripper_cmd < 0.5
    idx = np.nonzero((g < 0.5) != closed_now)[0]
    return int(idx[0]) if idx.size else None


class Chunker:
    def __init__(self, cfg: Any) -> None:
        self.cfg = cfg                      # ChunkConfig

    # ------------------------------------------------------------------ overlap
    def merge(self, ep: Any, step: int, targets: np.ndarray) -> np.ndarray:
        """Blend the kept tail (ep.tail_start, ep.tail) into the new prediction starting at `step`."""
        c = self.cfg
        new = np.array(targets, dtype=np.float64, copy=True)
        if c.overlap != "soft" or ep.tail is None or len(ep.tail) == 0:
            return new
        off = step - ep.tail_start
        if off < 0 or off >= len(ep.tail):
            return new
        old = ep.tail[off:]
        n = min(len(old), len(new), max(0, int(c.blend_steps)))
        if n == 0:
            return new
        w = c.blend_w0 * (1.0 - np.arange(n) / n)
        new[:n, :6] = w[:, None] * old[:n, :6] + (1.0 - w[:, None]) * new[:n, :6]
        return new

    # ------------------------------------------------------------------ phase + horizon
    def phase(self, ep: Any, proprio: Any, aux: dict[str, Any], targets: np.ndarray) -> tuple[str, str]:
        """(phase, source). Gripper events override everything; then backend aux; then heuristics."""
        c = self.cfg
        k = gripper_switch_index(targets[: c.horizons.get("gripper_event", 2) + 1], ep.gripper_cmd)
        if k is not None:
            return "gripper_event", "cmd"
        if ep.prev_gripper is not None and abs(float(proprio.gripper) - ep.prev_gripper) > c.gripper_moving_eps:
            return "gripper_event", "meas"
        p = phase_from_aux(aux)
        if p:
            return p, "aux"
        speed = ep.tcp_speed
        z = float(np.asarray(proprio.ee_pos, dtype=np.float64)[2]) if proprio.ee_pos is not None else 1.0
        holding = ep.gripper_cmd < 0.5
        slow = speed is not None and speed < c.slow_speed
        if holding:
            return ("place" if slow and z < c.low_z else "transport"), "heuristic"
        return ("pre_grasp" if slow and z < c.low_z else "approach"), "heuristic"

    def horizon(self, phase: str, aux: dict[str, Any], step: int, available: int,
                episode_steps: int = EPISODE_STEPS) -> int:
        c = self.cfg
        if c.mode == "fixed":
            h = int(c.fixed_len)
        elif c.mode == "geoaac" and aux.get("geoaac_k") is not None and phase != "gripper_event":
            h = int(aux["geoaac_k"])                 # GeoAAC boundary (gripper events still force short chunks)
        else:
            h = int(c.horizons.get(phase, c.horizons.get("approach", 8)))
            spread = aux.get("spread")
            if spread is not None and np.isfinite(spread) and spread > c.spread_ref > 0:
                h = int(max(1, round(h * c.spread_ref / float(spread))))
        requested = max(int(c.min_len), h)
        return max(1, min(requested, int(c.max_len), MAX_CHUNK, episode_steps - step, available))

    @staticmethod
    def tcp_speed(prev_ee: np.ndarray | None, prev_step: int | None, ee: np.ndarray, step: int) -> float | None:
        if prev_ee is None or prev_step is None or step <= prev_step:
            return None
        return float(np.linalg.norm(np.asarray(ee) - prev_ee) / ((step - prev_step) * DT))
