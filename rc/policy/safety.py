"""Safety layer: absolute targets -> clipped joint deltas, workspace box, grasp-confirm, slip flag.

- Deltas are taken against the integrated joint COMMAND estimate (what the runner adds deltas to),
  resynced to the measured joints when they drift apart by more than `resync_tol`.
- Each delta is clipped to +-max_delta (0.049: the contract allows 0.05, keep a float margin).
- Workspace: the predicted TCP (FK of the commanded joints) must stay inside a box. A step that
  would leave it (or move further out) is halved twice, then dropped.
- Grasp-confirm: after a close command the chunk ends; following requests hold the arm (gripper
  stays closed) until the measured opening stops changing, or `grasp_confirm_max_steps` pass.
- Slip: holding (closed command, grasp settled) but the measured opening is ~0 for
  `slip_consecutive` observations => episode.slip = True (backends regrasp, chunker goes short).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..common.types import EPISODE_STEPS, MAX_CHUNK, JointDelta


@dataclass
class Plan:
    actions: list[JointDelta]
    q_end: np.ndarray
    gripper_end: float
    info: dict[str, Any] = field(default_factory=dict)


class Safety:
    def __init__(self, cfg: Any, kin: Any = None) -> None:
        self.cfg = cfg                      # SafetyConfig
        self.kin = kin if cfg.workspace else None
        self.lo = np.asarray(cfg.workspace_lo, dtype=np.float64)
        self.hi = np.asarray(cfg.workspace_hi, dtype=np.float64)

    # ------------------------------------------------------------------ per observation
    def observe(self, ep: Any, step: int, proprio: Any) -> None:
        c = self.cfg
        q_meas = np.asarray(proprio.joint_pos, dtype=np.float64)[:6]
        if c.delta_base == "measured" or ep.q_cmd is None or float(np.max(np.abs(ep.q_cmd - q_meas))) > c.resync_tol:
            ep.q_cmd = q_meas.copy()
        g = float(proprio.gripper)
        if ep.gripper_cmd is None:
            ep.gripper_cmd = 0.0 if g < 0.5 else 1.0
        holding = ep.gripper_cmd < 0.5 and ep.grasp_wait_step is None
        if holding and g < c.slip_closed_below:
            ep.slip_count += 1
        else:
            ep.slip_count = 0
        ep.slip = ep.slip_count >= c.slip_consecutive

    def grasp_hold(self, ep: Any, step: int, proprio: Any, episode_steps: int = EPISODE_STEPS) -> int:
        """Steps to hold now for grasp-confirm (0 = no hold). Clears the wait when settled."""
        c = self.cfg
        if not c.grasp_confirm or ep.grasp_wait_step is None:
            return 0
        elapsed = step - ep.grasp_wait_step
        g = float(proprio.gripper)
        moved = g < 0.95
        stable = ep.prev_gripper is not None and abs(g - ep.prev_gripper) < c.grasp_stable_eps and moved
        if stable or elapsed >= c.grasp_confirm_max_steps:
            ep.grasp_wait_step = None
            return 0
        return int(max(1, min(c.grasp_hold_chunk, c.grasp_confirm_max_steps - elapsed, episode_steps - step, MAX_CHUNK)))

    # ------------------------------------------------------------------ workspace
    def _violation(self, q: np.ndarray) -> float:
        p = self.kin.fk_pos(q)
        return float(np.sum(np.maximum(self.lo - p, 0.0) + np.maximum(p - self.hi, 0.0)))

    def _workspace(self, q: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, bool]:
        if self.kin is None:
            return d, False
        v0 = self._violation(q)
        for s in (1.0, 0.5, 0.25):
            v1 = self._violation(q + s * d)
            if v1 <= 1e-9 or v1 < v0 - 1e-9:
                return s * d, s < 1.0
        return np.zeros_like(d), True

    # ------------------------------------------------------------------ targets -> deltas
    def plan(self, ep: Any, step: int, targets: np.ndarray) -> Plan:
        c = self.cfg
        q = np.array(ep.q_cmd, dtype=np.float64)
        g_prev = float(ep.gripper_cmd)
        out: list[JointDelta] = []
        clamped = 0
        close_at = None
        for i, row in enumerate(np.asarray(targets, dtype=np.float64)):
            d = np.clip(row[:6] - q, -c.max_delta, c.max_delta)
            d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
            d, hit = self._workspace(q, d)
            clamped += int(hit)
            g = float(np.clip(np.nan_to_num(row[6], nan=g_prev), 0.0, 1.0))
            q = q + d
            out.append(JointDelta(tuple(float(x) for x in d), g))
            if c.grasp_confirm and g_prev >= 0.5 and g < 0.5:
                close_at = step + i
                break
            g_prev = g
        info = {"clamped": clamped}
        if close_at is not None:
            info["close_at"] = close_at
        return Plan(out, q, out[-1].gripper if out else float(ep.gripper_cmd), info)

    def hold_plan(self, ep: Any, n: int) -> Plan:
        g = float(ep.gripper_cmd)
        acts = [JointDelta((0.0,) * 6, g) for _ in range(max(1, n))]
        return Plan(acts, np.array(ep.q_cmd, dtype=np.float64), g, {"hold": True})
