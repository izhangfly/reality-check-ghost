"""Standalone safety governor for the Reality Check UR12e cell — no rc_engine dependency.

Drop-in for the judged policy container (vendored UR12e model + inlined constants).
Kinematics identical to the simulator: same UR12e XML, same base frame, same tool0.

    from governor_standalone import Governor
    gov = Governor()                       # compiles the arm model once (~0.2 s)
    safe_dq = gov.filter(dq, q_pos, q_cmd) # per 50 ms step

Values match engine build 60b22ac exactly (rc_engine/arm_limits.py, embodiment.py).
"""
from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

UR12E_XML = Path(__file__).parent / "ur12e_kinematic.xml"

HOME_Q = (-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307)

# name -> (base-frame axis, bound m, +1 lower / -1 upper). No top plane.
SAFETY_PLANES = {"bottom": (2, -0.20, 1), "left": (1, 0.45, -1), "right": (1, -0.60, 1),
                 "back": (0, -0.50, 1), "front": (0, 0.95, -1)}
BOX_BODIES = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link",
              "wrist_3_link", "tool0")
J1_RANGE = (HOME_Q[0] - math.radians(90.0), HOME_Q[0] + math.radians(90.0))
J3_RANGE = (math.radians(-160.0), math.radians(-30.0))

NJ = 6
STEP_CLAMP = 0.05
DT = 0.05
ELBOW_LIM = math.radians(160.0)
JOINT_LIM = 2 * math.pi


class Governor:
    def __init__(self, speed_cap: float = 0.45, plane_margin: float = 0.012,
                 j1_margin_deg: float = 2.0, j3_margin_deg: float = 2.0) -> None:
        self.m = mujoco.MjModel.from_xml_path(str(UR12E_XML))
        self.d = mujoco.MjData(self.m)
        self.tool = self.m.body("tool0").id
        self.base = self.m.body("base_link").id
        self.box_bodies = np.array([self.m.body(b).id for b in BOX_BODIES])
        self.speed_cap = speed_cap
        self.plane_margin = plane_margin
        self.j1 = (J1_RANGE[0] + math.radians(j1_margin_deg), J1_RANGE[1] - math.radians(j1_margin_deg))
        self.j3 = (J3_RANGE[0] + math.radians(j3_margin_deg), J3_RANGE[1] - math.radians(j3_margin_deg))
        self.jacp = np.zeros((3, self.m.nv))

    def _fk(self, q: np.ndarray) -> None:
        self.d.qpos[:NJ] = q
        mujoco.mj_forward(self.m, self.d)

    def _origins_base(self) -> np.ndarray:
        base_xpos = self.d.xpos[self.base]
        base_xmat = self.d.xmat[self.base].reshape(3, 3)
        pts = self.d.xpos[self.box_bodies]
        return (base_xmat.T @ (pts - base_xpos).T).T

    def _plane_margin(self, pts: np.ndarray) -> float:
        return min(
            float((sign * (pts[:, axis] - bound)).min())
            for axis, bound, sign in SAFETY_PLANES.values()
        )

    def _flange_speed(self, q: np.ndarray, dq: np.ndarray) -> float:
        self._fk(q)
        mujoco.mj_jac(self.m, self.d, self.jacp, None, self.d.xpos[self.tool], self.tool)
        v = self.jacp[:, :NJ] @ dq / DT
        return float(np.linalg.norm(v))

    def filter(self, dq, q_pos, q_cmd) -> np.ndarray:
        dq = np.clip(np.asarray(dq, dtype=float), -STEP_CLAMP, STEP_CLAMP)
        q_cmd = np.asarray(q_cmd, dtype=float)

        lo = np.array([-JOINT_LIM, -JOINT_LIM, max(-ELBOW_LIM, self.j3[0]), -JOINT_LIM, -JOINT_LIM, -JOINT_LIM])
        hi = np.array([JOINT_LIM, JOINT_LIM, min(ELBOW_LIM, self.j3[1]), JOINT_LIM, JOINT_LIM, JOINT_LIM])
        lo[0], hi[0] = self.j1
        q_tgt = np.clip(q_cmd + dq, lo, hi)
        dq = q_tgt - q_cmd

        if not np.any(dq):
            return dq

        speed = self._flange_speed(q_pos, dq)
        if speed > self.speed_cap:
            dq = dq * (self.speed_cap / speed)

        scale = 1.0
        for _ in range(24):
            q_try = q_cmd + dq * scale
            self._fk(q_try)
            if self._plane_margin(self._origins_base()) >= self.plane_margin:
                break
            scale *= 0.5
        return dq * scale
