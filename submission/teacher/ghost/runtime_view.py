"""Engine-free half of the teacher's `EngineView` (judge time), fed only by the /act request's proprio.

What the skills may read here (the privileged half, part poses, goals and seats, is `FastenerState` from perception):

    target()            commanded joint target, tracked from HOME_Q plus every delta this policy emitted (the
                        engine adds deltas to the target, not to joint_pos; docs/api.md)
    live_q()            measured joint_pos
    site_pose()         palm (gripperframe) pose from proprio ee_pos / ee_quat (wxyz)
    gripper_obs()       proprio gripper reading (measured opening, 1 = open)
    pad_frame()         (pad inner gap, pad-centre reach along site z) from the reading
    grip_for_gap(gap)   command that opens the pads to `gap` (free motion)
    reach_for_gap(gap)  pad-centre reach along the site z at that gap
    pad_half            pad box half sizes (x width, z length, y thickness as in the engine)
    pad_corners(gap)    the 16 pad box corners in the site frame (for pad_low_z)
    holding(width)      gripper closed on something about `width` wide (replaces pad_contacts >= 2)
    robot_touching()    best proprio guess: holding something

All tables come from `calib.json` (`tools/calib_teacher_runtime.py`, measured on the engine).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .arm import JOINT_HI, JOINT_LO, STEP_LIMIT, calib
from .kin import HOME_Q, fk_pose, quat_to_mat

RESYNC_RAD = 0.25     # if measured joints drift this far from the tracked command, a step was lost: resync


class RuntimeView:
    def __init__(self) -> None:
        c = calib()
        self.pad_half = np.asarray(c["pad_half"], float)
        g = np.asarray(c["gap"], float)
        order = np.argsort(g, kind="stable")
        self._gap = g[order]
        self._cmd = np.asarray(c["cmd"], float)[order]
        self._reach = np.asarray(c["reach"], float)[order]
        self._corners = np.asarray(c["corners"], float)[order]
        # reading -> gap: monotone in the reading
        rd = np.asarray(c["reading"], float)
        o2 = np.argsort(rd, kind="stable")
        self._rd, self._rd_gap = rd[o2], g[o2]
        self.reset(None)

    # ------------------------------------------------------------ episode bookkeeping
    def reset(self, proprio: dict[str, Any] | None) -> None:
        self.q_cmd = HOME_Q.copy()
        self.proprio = {}
        self.grip_cmd = 1.0
        if proprio:
            self.update(proprio)
            jp = self.live_q()
            if float(np.max(np.abs(jp - HOME_Q))) > 0.25:   # not at HOME (synthetic tests, odd starts)
                self.q_cmd = jp.copy()

    def update(self, proprio: dict[str, Any]) -> None:
        self.proprio = proprio if isinstance(proprio, dict) else {}
        jp = self.live_q()
        if float(np.max(np.abs(jp - self.q_cmd))) > RESYNC_RAD:
            self.q_cmd = jp.copy()

    def commit(self, dq: np.ndarray, grip: float) -> tuple[np.ndarray, float]:
        """Clamp an action to the rules and advance the tracked command by what the engine will apply."""
        dq = np.clip(np.nan_to_num(np.asarray(dq, float)), -STEP_LIMIT * 0.999, STEP_LIMIT * 0.999)
        q_new = np.clip(self.q_cmd + dq, JOINT_LO, JOINT_HI)
        dq = q_new - self.q_cmd
        self.q_cmd = q_new
        self.grip_cmd = float(np.clip(grip if math.isfinite(grip) else 1.0, 0.0, 1.0))
        return dq, self.grip_cmd

    # ------------------------------------------------------------ arm
    def target(self) -> np.ndarray:
        return self.q_cmd.copy()

    def live_q(self) -> np.ndarray:
        jp = np.asarray(self.proprio.get("joint_pos", self.q_cmd), float).reshape(-1)
        return jp if jp.size == 6 and np.all(np.isfinite(jp)) else self.q_cmd.copy()

    def site_pose(self) -> tuple[np.ndarray, np.ndarray]:
        p, q = self.proprio.get("ee_pos"), self.proprio.get("ee_quat")
        try:
            p, q = np.asarray(p, float).reshape(3), np.asarray(q, float).reshape(4)
            if np.all(np.isfinite(p)) and np.all(np.isfinite(q)):
                return p, quat_to_mat(q)
        except (TypeError, ValueError):
            pass
        return fk_pose(self.live_q())

    # ------------------------------------------------------------ gripper
    def gripper_obs(self) -> float:
        try:
            g = float(self.proprio.get("gripper", self.grip_cmd))
            return g if math.isfinite(g) else self.grip_cmd
        except (TypeError, ValueError):
            return self.grip_cmd

    def gap_from_reading(self, reading: float) -> float:
        return float(np.interp(reading, self._rd, self._rd_gap))

    def pad_frame(self) -> tuple[float, float]:
        gap = self.gap_from_reading(self.gripper_obs())
        return gap, self.reach_for_gap(gap)

    def grip_for_gap(self, gap: float) -> float:
        return float(np.clip(np.interp(gap, self._gap, self._cmd), 0.0, 1.0))

    def reach_for_gap(self, gap: float) -> float:
        return float(np.interp(gap, self._gap, self._reach))

    def pad_corners(self, gap: float | None = None) -> np.ndarray:
        gap = self.pad_frame()[0] if gap is None else gap
        k = int(np.argmin(np.abs(self._gap - gap)))
        return self._corners[k]

    def holding(self, width: float | None = None, tol: float = 0.006) -> bool:
        """Closed (command < 0.3) yet the pads stopped open: something is between them."""
        gap = self.pad_frame()[0]
        if self.grip_cmd > 0.3 or gap < 0.003:
            return False
        return True if width is None else abs(gap - width) < tol + 0.25 * width

    def robot_touching(self) -> bool:
        """Proprio cannot see contact; holding something is the only reliable sign (command lag is not: the
        servo's 0.1 s lookahead lags the command by centimetres during fast moves)."""
        return self.holding()
