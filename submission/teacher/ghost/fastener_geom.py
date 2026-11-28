# Vendored from rc/oracle/fastener_geom.py by tools/build_teacher_submission.py --sync. Do not edit here.
"""Pure-NumPy constants and rotation helpers shared by the teacher's runtime modules (judge-safe).

Re-check on a new engine: TABLE_Z (v3-cell engine: the table is at z = -0.187 in the base frame) and the
per-step joint limits (RULES "action boundary").
"""
from __future__ import annotations

import math

import numpy as np

TABLE_Z = 0.0                    # table top in the observation frame (pack engine 742e99b)
ARM_DOF = 6
STEP_LIMIT = np.array([0.10472, 0.10472, 0.15708, 0.15708, 0.15708, 0.15708])  # rad per 20 Hz step
STEP_SAFE = 0.92 * STEP_LIMIT    # stay clear of the clamp (float32 margin)
CONTROL_DT = 0.05
JOINT_LO = np.array([-6.28319, -6.28319, -2.792526803190927, -6.28319, -6.28319, -6.28319])
JOINT_HI = -JOINT_LO
HOME_Q = np.array([-0.2055, -1.1091, 1.6007, -1.9708, -1.5708, 1.5708])


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def exp_rot(v: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(v, float) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    """wxyz quaternion of a rotation matrix (Shepperd)."""
    m = np.asarray(R, float)
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot_err(R_des: np.ndarray, R: np.ndarray) -> np.ndarray:
    """World-frame axis-angle vector taking R to R_des."""
    q = mat_to_quat(R_des @ R.T)
    if q[0] < 0:
        q = -q
    v = q[1:]
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        return np.zeros(3)
    return v / s * 2.0 * math.atan2(s, q[0])


def frame(x: np.ndarray | None = None, y: np.ndarray | None = None, z: np.ndarray | None = None) -> np.ndarray:
    """Right-handed rotation from two of its column axes (the first given of z, x is kept exactly)."""
    if z is not None and y is not None:
        z = z / np.linalg.norm(z)
        y = y - (y @ z) * z
        y /= np.linalg.norm(y)
        return np.column_stack([np.cross(y, z), y, z])
    if z is not None and x is not None:
        z = z / np.linalg.norm(z)
        x = x - (x @ z) * z
        x /= np.linalg.norm(x)
        return np.column_stack([x, np.cross(z, x), z])
    if x is not None and y is not None:
        x = x / np.linalg.norm(x)
        y = y - (y @ x) * x
        y /= np.linalg.norm(y)
        return np.column_stack([x, y, np.cross(x, y)])
    raise ValueError("need two axes")


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi
