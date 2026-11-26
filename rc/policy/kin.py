"""UR kinematics for the policy: an MJCF generated from the public DH table, FK, Jacobian, DLS IK.

Our own model, not the organisers' file. Checked against their published numbers: with base_yaw=pi
(the ROS base_link frame) and a palm TCP 0.107 m along DH y6, FK(HOME_Q) gives
ee_pos (0.8951, -0.0087, 0.2514) and ee_quat (-0.0289, -0.6302, 0.7751, 0.0355) wxyz, matching
rc-ur12e-arm/docs/api.md to 1e-4. UR10e and UR12e share one DH table.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

# d, a, alpha per joint (Universal Robots DH parameters, metres / radians)
DH = {
    "ur12e": ((0.1807, 0.0, math.pi / 2), (0.0, -0.6127, 0.0), (0.0, -0.57155, 0.0),
              (0.17415, 0.0, math.pi / 2), (0.11985, 0.0, -math.pi / 2), (0.11655, 0.0, 0.0)),
}
DH["ur10e"] = DH["ur12e"]
JOINT_LIMIT = 2 * math.pi
ELBOW_LIMIT = math.pi


def _fmt(v: Iterable[float]) -> str:
    return " ".join(f"{float(x):.10g}" for x in v)


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).reshape(9))
    return q


def build_mjcf(kc: Any) -> str:
    """MJCF string for KinConfig `kc` (fields dh, base_yaw, tcp_pos, tcp_rot, site)."""
    dh = DH[getattr(kc, "dh", "ur12e")]
    yaw = float(getattr(kc, "base_yaw", math.pi))
    tcp_pos = getattr(kc, "tcp_pos", [0.0, 0.0, 0.0])
    tcp_rot = np.asarray(getattr(kc, "tcp_rot", np.eye(3)), dtype=np.float64)
    site = getattr(kc, "site", "tcp")
    parts = ['<mujoco model="ghost_ur_kin">', '<compiler angle="radian"/>', "<worldbody>",
             f'<body name="base" quat="{_fmt([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])}">']
    for i, (d, a, alpha) in enumerate(dh):
        lim = ELBOW_LIMIT if i == 2 else JOINT_LIMIT
        parts.append(f'<body name="link{i + 1}">')
        parts.append(f'<joint name="joint{i + 1}" axis="0 0 1" range="{-lim:.6f} {lim:.6f}"/>')
        parts.append('<geom type="sphere" size="0.01" contype="0" conaffinity="0" mass="0.1"/>')
        parts.append(f'<body name="frame{i + 1}" pos="{_fmt([a, 0.0, d])}" '
                     f'quat="{_fmt([math.cos(alpha / 2), math.sin(alpha / 2), 0, 0])}">')
    parts.append(f'<site name="{site}" pos="{_fmt(tcp_pos)}" quat="{_fmt(_mat_to_quat(tcp_rot))}" size="0.01"/>')
    parts.append("</body></body>" * len(dh))
    parts.append("</body></worldbody></mujoco>")
    return "\n".join(parts)


def write_mjcf(path: str | Path, kc: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(build_mjcf(kc) + "\n", encoding="utf-8")
    return p


class Kinematics:
    """FK / Jacobian / IK on the first six joints of an MJCF with a TCP site."""

    def __init__(self, xml_path: str | Path | None = None, kc: Any = None) -> None:
        import mujoco
        self._mj = mujoco
        if xml_path:
            self.m = mujoco.MjModel.from_xml_path(str(xml_path))
        else:
            self.m = mujoco.MjModel.from_xml_string(build_mjcf(kc))
        self.d = mujoco.MjData(self.m)
        site = getattr(kc, "site", "tcp") if kc is not None else "tcp"
        self.site = self.m.site(site).id
        self.lo = self.m.jnt_range[:6, 0].copy()
        self.hi = self.m.jnt_range[:6, 1].copy()
        ax = np.asarray(getattr(kc, "approach_axis", [0.0, 0.0, 1.0]) if kc is not None else [0, 0, 1], dtype=float)
        self.approach = ax / (np.linalg.norm(ax) or 1.0)

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[:6] = np.asarray(q, dtype=np.float64)[:6]
        self._mj.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def fk_pos(self, q: np.ndarray) -> np.ndarray:
        return self.fk(q)[0]

    def jac(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[:6] = np.asarray(q, dtype=np.float64)[:6]
        self._mj.mj_kinematics(self.m, self.d)
        self._mj.mj_comPos(self.m, self.d)
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        self._mj.mj_jacSite(self.m, self.d, jp, jr, self.site)
        return jp[:, :6], jr[:, :6]

    def ik(self, q0: np.ndarray, pos: np.ndarray, *, down: bool = True, iters: int = 60,
           orient_gain: float = 0.4, damping: float = 1e-3, tol: float = 1.5e-3) -> tuple[np.ndarray, float]:
        """Damped least squares to put the TCP at `pos` with the approach axis pointing down.
        Returns (q, final position error)."""
        q = np.array(q0, dtype=np.float64)[:6]
        target = np.asarray(pos, dtype=np.float64)
        err_n = float("inf")
        for _ in range(iters):
            p, R = self.fk(q)
            err = target - p
            err_n = float(np.linalg.norm(err))
            jp, jr = self.jac(q)
            if down:
                axis = R @ self.approach
                err_r = orient_gain * np.cross(axis, np.array([0.0, 0.0, -1.0]))
                J = np.vstack([jp, jr])
                e = np.r_[err, err_r]
            else:
                J, e = jp, err
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(J.shape[0]), e)
            q = np.clip(q + 0.8 * dq, self.lo, self.hi)
            if err_n < tol:
                break
        return q, err_n


def fit_tcp(qs: np.ndarray, ee_pos: np.ndarray, ee_quat: np.ndarray | None = None,
            dh: str = "ur12e") -> dict[str, Any]:
    """Fit base_yaw (0 or pi), the TCP offset in DH frame 6 and (with quats) the TCP rotation from
    samples of (joint_pos, ee_pos[, ee_quat wxyz]) taken from any env's proprio. Returns KinConfig
    fields plus the RMS residual in metres."""
    import mujoco
    from types import SimpleNamespace

    qs = np.asarray(qs, dtype=float)
    ee_pos = np.asarray(ee_pos, dtype=float)
    best: dict[str, Any] | None = None
    for yaw in (0.0, math.pi):
        k = Kinematics(kc=SimpleNamespace(dh=dh, base_yaw=yaw, tcp_pos=[0, 0, 0], tcp_rot=np.eye(3), site="tcp",
                                          approach_axis=[0, 0, 1]))
        A, b, Rs = [], [], []
        for q, e in zip(qs, ee_pos):
            p6, R6 = k.fk(q)
            A.append(R6)
            b.append(e - p6)
            Rs.append(R6)
        off, *_ = np.linalg.lstsq(np.vstack(A), np.concatenate(b), rcond=None)
        res = float(np.sqrt(np.mean((np.vstack(A) @ off - np.concatenate(b)) ** 2)))
        if best is None or res < best["residual"]:
            best = {"base_yaw": yaw, "tcp_pos": off.tolist(), "residual": res, "_Rs": Rs}
    assert best is not None
    rot = np.eye(3)
    if ee_quat is not None:
        Ms = []
        for R6, qt in zip(best.pop("_Rs"), np.asarray(ee_quat, dtype=float)):
            Re = np.zeros(9)
            mujoco.mju_quat2Mat(Re, qt)
            Ms.append(R6.T @ Re.reshape(3, 3))
        U, _, Vt = np.linalg.svd(np.mean(Ms, axis=0))
        rot = U @ Vt
    else:
        best.pop("_Rs")
    best["tcp_rot"] = np.round(rot, 6).tolist()
    best["dh"] = dh
    return best
