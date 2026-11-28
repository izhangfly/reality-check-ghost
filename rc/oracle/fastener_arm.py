"""Arm kinematics and a resolved-rate Cartesian controller for the fastener teacher.

Kinematics run on a scratch `MjData` of the engine's own model, so they are exact for whatever engine is loaded
(no hand-copied DH tables). The controller works on the *commanded* joint target (the engine's `target`, which
an outside policy can also track exactly, docs/api.md "How actions move the arm"), one 20 Hz step at a time:
clamp the Cartesian error to a speed, take two damped least-squares steps, clamp the joint deltas to the rules'
per-step limits with one common scale.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from .fastener_engine import ARM_DOF, CONTROL_DT, STEP_SAFE, rot_err


def exp_rot(v: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


class Arm:
    def __init__(self, model, site: int, robot_body: np.ndarray):
        self.m = model
        self.d = mujoco.MjData(model)
        self.site = site
        self.robot_body = robot_body
        self.lo = model.jnt_range[:ARM_DOF, 0].copy()
        self.hi = model.jnt_range[:ARM_DOF, 1].copy()
        self._jp = np.zeros((3, model.nv))
        self._jr = np.zeros((3, model.nv))

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[:ARM_DOF] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def jac(self) -> np.ndarray:
        mujoco.mj_jacSite(self.m, self.d, self._jp, self._jr, self.site)
        return np.vstack([self._jp[:, :ARM_DOF], self._jr[:, :ARM_DOF]])

    def _dls(self, q, p_w, R_w, lam=0.02):
        p, R = self.fk(q)
        e = np.concatenate([p_w - p, rot_err(R_w, R)])
        J = self.jac()
        JJt = J @ J.T + (lam ** 2) * np.eye(6)
        return J.T @ np.linalg.solve(JJt, e), e

    def step_toward(self, q: np.ndarray, p_des: np.ndarray, R_des: np.ndarray, vmax: float, wmax: float,
                    iters: int = 2) -> tuple[np.ndarray, float, float]:
        """One control step from commanded q toward (p_des, R_des). Returns (dq, pos_err, rot_err) where the
        errors are of q (before the step)."""
        p0, R0 = self.fk(q)
        ep = p_des - p0
        er = rot_err(R_des, R0)
        dp, dr = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
        lp, lr = vmax * CONTROL_DT, wmax * CONTROL_DT
        # one common time scale so position and rotation arrive together
        s = min(1.0, lp / max(dp, 1e-9), lr / max(dr, 1e-9))
        p_w = p0 + s * ep
        R_w = exp_rot(s * er) @ R0
        q1 = q.copy()
        for _ in range(iters):
            dq, _ = self._dls(q1, p_w, R_w)
            q1 = q1 + dq
        dq = q1 - q
        k = float(np.max(np.abs(dq) / STEP_SAFE))
        if k > 1.0:
            dq = dq / k
        q_new = np.clip(q + dq, self.lo + 1e-3, self.hi - 1e-3)
        return q_new - q, dp, dr

    def solve(self, q0: np.ndarray, p: np.ndarray, R: np.ndarray, iters: int = 200,
              tol: float = 1e-4) -> tuple[np.ndarray, bool]:
        q = q0.copy()
        for _ in range(iters):
            dq, e = self._dls(q, p, R, lam=0.05)
            n = float(np.max(np.abs(dq)))
            if n > 0.2:
                dq *= 0.2 / n
            q = np.clip(q + dq, self.lo + 1e-3, self.hi - 1e-3)
            if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:]) < 10 * tol:
                return q, True
        p1, R1 = self.fk(q)
        return q, bool(np.linalg.norm(p1 - p) < 1e-3 and np.linalg.norm(rot_err(R, R1)) < 1e-2)

    def collisions(self, live_data, q: np.ndarray, ignore_bodies: set[int] = frozenset(),
                   margin: float = 0.0) -> list[tuple[str, str, float]]:
        """Robot geoms in contact (or within margin) with anything else at arm pose q, the rest of the scene
        as in `live_data`."""
        m, d = self.m, self.d
        mujoco.mj_copyData(d, m, live_data)
        d.qpos[:ARM_DOF] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        out = []
        for c in d.contact[:d.ncon]:
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            r1, r2 = self.robot_body[b1], self.robot_body[b2]
            if r1 == r2:
                continue
            other = b2 if r1 else b1
            if other in ignore_bodies:
                continue
            if c.dist < -margin:
                out.append((m.geom(int(c.geom1)).name, m.geom(int(c.geom2)).name, float(c.dist)))
        return out
