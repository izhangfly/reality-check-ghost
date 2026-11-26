"""Damped-least-squares IK on the arm's TCP site (6 joints, full 6-D pose with a top-down tool)."""
from __future__ import annotations

import mujoco
import numpy as np

MAX_STEP = 0.049                      # stay just inside the 0.05 rad contract clip


def down_frame(yaw: float) -> np.ndarray:
    """TCP rotation with z (approach) pointing down and y (finger closing axis) at `yaw` in the xy plane."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[-s, c, 0.0], [c, s, 0.0], [0.0, 0.0, -1.0]])


def tool_yaw(R: np.ndarray) -> float:
    """Yaw of the closing axis (TCP y) projected on the table plane."""
    return float(np.arctan2(R[1, 1], R[0, 1]))


def rot_error(R: np.ndarray, Rd: np.ndarray) -> np.ndarray:
    return 0.5 * sum(np.cross(R[:, i], Rd[:, i]) for i in range(3))


class Kinematics:
    """Geometry-free arm model. Default: the MockCell arm (UR12e DH + 2F-85 fingertip TCP).
    For rc_engine pass that engine's kinematics model and its TCP site name."""

    ARM = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")

    def __init__(self, model: mujoco.MjModel | None = None, site: str = "tcp", joints: list[str] | None = None):
        if model is None:
            from rc.sim.scene import build_kinematics_model
            model = build_kinematics_model()
        self.m = model
        self.d = mujoco.MjData(model)
        self.site = model.site(site).id
        jids = self._arm_joints(model, joints)
        self.qadr = np.array([model.jnt_qposadr[j] for j in jids])   # a full engine model may put free-joint
        self.dadr = np.array([model.jnt_dofadr[j] for j in jids])    # objects before the arm: never assume [:6]
        self.lo = model.jnt_range[jids, 0].copy()
        self.hi = model.jnt_range[jids, 1].copy()
        self._jp = np.zeros((3, model.nv))
        self._jr = np.zeros((3, model.nv))

    @classmethod
    def _arm_joints(cls, m: mujoco.MjModel, joints: list[str] | None) -> list[int]:
        if joints:
            return [m.joint(n).id for n in joints]
        hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        found = []
        for key in cls.ARM:                          # UR names, with or without a prefix / "_joint" suffix
            hit = [j for j in hinges if key in m.joint(j).name.split("/")[-1]]
            if len(hit) != 1:
                return hinges[:6]
            found.append(hit[0])
        return found

    def fk(self, q) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, q0, pos, R_des: np.ndarray | None = None, iters: int = 20, damping: float = 1e-2,
              rot_weight: float = 0.6, tol: float = 2e-4) -> np.ndarray:
        q = np.array(q0, dtype=float)
        m, d = self.m, self.d
        for _ in range(iters):
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            p = d.site_xpos[self.site]
            R = d.site_xmat[self.site].reshape(3, 3)
            ep = np.asarray(pos) - p
            er = rot_error(R, R_des) if R_des is not None else np.zeros(3)
            if np.linalg.norm(ep) < tol and np.linalg.norm(er) < 5 * tol:
                break
            mujoco.mj_jacSite(m, d, self._jp, self._jr, self.site)
            J = np.vstack([self._jp[:, self.dadr], rot_weight * self._jr[:, self.dadr]])
            e = np.r_[ep, rot_weight * er]
            dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e)
            q = np.clip(q + dq, self.lo, self.hi)
        return q

    def step_toward(self, q_cmd, pos, R_des, max_step: float = MAX_STEP) -> np.ndarray:
        """Joint delta (clipped) that moves the commanded TCP toward (pos, R_des)."""
        q = self.solve(q_cmd, pos, R_des)
        return np.clip(q - np.asarray(q_cmd), -max_step, max_step)
