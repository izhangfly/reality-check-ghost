# Vendored from rc/oracle/fastener_servo.py by tools/build_teacher_submission.py --sync. Do not edit here.
"""Predictive model of the engine's arm servo, as the policy sees it (pure NumPy, judge-safe).

System identification (tools/sysid_servo.py, notes/PREDICTIVE_CONTROL.md). Per joint, decoupled:
  * setpoint filter: every 5 ms physics substep the servo setpoint q_c moves 5 % of the way to the step's target T
    (rc_engine `_drive`, SERVOJ_LOOKAHEAD 0.1 s; 10 substeps per 50 ms step: q_c keeps 0.599 of its error per step);
  * PD with velocity feed-forward: tau = kp (q_c - q) + kv (dq / 0.05 - qd), dq the step's target change, clamped to
    the actuator force range (embodiment ARM_KP / ARM_KV, ur12e.xml forcerange);
  * inertia J: fitted per joint on open-loop steps / ramps / trapezoids from HOME, equal to the mass-matrix diagonal
    at HOME within 2 % (armature 0.1 included). Integrated as MuJoCo implicitfast does (implicit in the damping).
Gravity is compensated by the engine on every arm and gripper body; a held part (0.5-30 g) sags the hand <= 0.1 mm.
Open-loop fit error over 15-24 steps, per joint: RMS 0.04 / 0.30 / 0.39 / 0.16 / 0.02 / 0.001 mrad (max 2.1 mrad,
J3, from the coupling the decoupled model leaves out).

State (q_c, q, qd): q_c is the teacher's own replica of the engine setpoint (`fastener_safety.servo_filter_step` over
every target it sent), q / qd the measured joints.
"""
from __future__ import annotations

import numpy as np

from .fastener_safety import _LINKS, _R_BASE, _rz

ARMATURE = np.full(6, 0.1)
# (tools/sysid_servo.py inertia: engine ur12e + 2F-140; wrist 3 carries the flange, camera and the open gripper)
LINKS = (
    {"mass": 7.369, "com": [0.021, -0.027, 0], "inertia": [[0.03408, 2.00008e-05, -0.00424999], [2.00008e-05, 0.03529, 7.99983e-05], [-0.00424999, 7.99983e-05, 0.02156]]},   # shoulder_link
    {"mass": 13.051, "com": [-0.2327, -2.14512e-17, 0.158], "inertia": [[0.02814, 4.95275e-05, -0.0156103], [4.95275e-05, 0.77068, 1.99864e-05], [-0.0156103, 1.99864e-05, 0.76943]]},   # upper_arm_link
    {"mass": 3.989, "com": [-0.33155, -1.33914e-17, 0.068], "inertia": [[0.01014, 7.99912e-05, 0.00916004], [7.99912e-05, 0.30928, -2.64107e-09], [0.00916004, -2.64107e-09, 0.30646]]},   # forearm_link
    {"mass": 2.1, "com": [-1.90168e-17, -0.018, 0.007], "inertia": [[0.00296, -1.00007e-05, -2.89322e-10], [-1.00007e-05, 0.00222, -0.000239997], [-2.89322e-10, -0.000239997, 0.00258]]},   # wrist_1_link
    {"mass": 1.98, "com": [-3.25611e-18, 0.018, -0.007], "inertia": [[0.00296, -1.00007e-05, -2.89322e-10], [-1.00007e-05, 0.00222, -0.000239997], [-2.89322e-10, -0.000239997, 0.00258]]},   # wrist_2_link
    {"mass": 1.75727, "com": [1.94225e-05, -1.58857e-05, 0.0423596], "inertia": [[0.00696886, 0.000355335, 3.4613e-06], [0.000355335, 0.00769436, -1.59123e-06], [3.4613e-06, -1.59123e-06, 0.00158941]]},   # wrist_3_link
)
KP = np.array([2000.0, 2000.0, 2000.0, 500.0, 500.0, 500.0])
KV = np.array([237.0, 232.0, 105.0, 13.0, 11.0, 10.0])
J_EFF = np.array([2.50, 5.35, 3.42, 0.200, 0.160, 0.102])
FRC = np.array([330.0, 330.0, 150.0, 54.0, 54.0, 54.0])
SUBSTEPS = 10
PHYSICS_DT = 0.005
ALPHA = 0.05
CONTROL_DT = SUBSTEPS * PHYSICS_DT


def mass_matrix(q: np.ndarray, links=None) -> np.ndarray:
    """6x6 joint-space inertia of the arm at q (composite rigid body over `LINKS`, the safety chain's link frames,
    plus the joint armature); matches MuJoCo's mj_fullM arm block (tools/sysid_servo.py inertia)."""
    links = LINKS if links is None else links
    p, R = np.zeros(3), _R_BASE.copy()
    M = np.diag(ARMATURE).astype(float)
    origins, axes = np.empty((6, 3)), np.empty((6, 3))
    for i, (off, Rs) in enumerate(_LINKS):
        p = p + R @ off
        R = R @ Rs @ _rz(float(q[i]))
        origins[i], axes[i] = p, R[:, 2]
        lk = links[i]
        c = p + R @ np.asarray(lk["com"], float)
        Iw = R @ np.asarray(lk["inertia"], float) @ R.T
        Jv = np.zeros((3, 6))
        Jw = np.zeros((3, 6))
        for j in range(i + 1):
            Jv[:, j] = np.cross(axes[j], c - origins[j])
            Jw[:, j] = axes[j]
        M += float(lk["mass"]) * Jv.T @ Jv + Jw.T @ Iw @ Jw
    return M


def step(qc: np.ndarray, q: np.ndarray, qd: np.ndarray, target: np.ndarray, dq: np.ndarray,
         M: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The servo state after one 50 ms control step toward `target` (`dq`: that step's target change). Works on
    arrays of shape (..., 6). `M`: the 6x6 joint inertia (`mass_matrix` at the live pose, held over the step);
    None = the decoupled per-joint inertia J_EFF."""
    target = np.asarray(target, float)
    qc, q, qd = (np.array(np.broadcast_to(np.asarray(a, float), target.shape)) for a in (qc, q, qd))
    ff = np.asarray(dq, float) / CONTROL_DT
    for _ in range(SUBSTEPS):
        qc += ALPHA * (target - qc)
        tau = KP * (qc - q) + KV * (ff - qd)
        sat = np.abs(tau) > FRC
        tau = np.clip(tau, -FRC, FRC)
        if M is None:
            dv = PHYSICS_DT * tau / (J_EFF + PHYSICS_DT * KV * ~sat)
        else:      # implicit in the actuator damping, as MuJoCo implicitfast (none on a clamped actuator)
            A = M + PHYSICS_DT * np.einsum("...i,ij->...ij", KV * ~sat, np.eye(6))
            dv = np.linalg.solve(A, (PHYSICS_DT * tau)[..., None])[..., 0]
        qd = qd + dv
        q = q + qd * PHYSICS_DT
    return qc, q, qd


def rollout(qc: np.ndarray, q: np.ndarray, qd: np.ndarray, t_now: np.ndarray, targets: np.ndarray,
            M: np.ndarray | None = None) -> np.ndarray:
    """Live joints after each of the steps toward `targets` (shape (..., H, 6)) from the commanded target `t_now`:
    returns (..., H, 6)."""
    targets = np.asarray(targets, float)
    out = np.empty(targets.shape)
    prev = np.broadcast_to(np.asarray(t_now, float), targets[..., 0, :].shape)
    for k in range(targets.shape[-2]):
        tk = targets[..., k, :]
        qc, q, qd = step(qc, q, qd, tk, tk - prev, M)
        out[..., k, :] = q
        prev = tk
    return out


def settle_in(qc: np.ndarray, q: np.ndarray, qd: np.ndarray, t_now: np.ndarray, goal: np.ndarray, tol: float,
              horizon: int = 20, M: np.ndarray | None = None) -> int:
    """Steps until the live joints are within `tol` (rad, every joint) of `goal` for good, with the target sent to
    `goal` now and held: 0 = already there, horizon + 1 = not within the horizon."""
    goal = np.asarray(goal, float)
    qs = rollout(qc, q, qd, t_now, np.broadcast_to(goal, (horizon, 6)), M)
    ok = np.max(np.abs(qs - goal), axis=1) < tol
    if float(np.max(np.abs(np.asarray(q, float) - goal))) < tol and ok.all():
        return 0
    bad = np.nonzero(~ok)[0]
    return int(bad[-1]) + 2 if bad.size else 1


def _bounded_lsq(A: np.ndarray, b: np.ndarray, lo: np.ndarray, hi: np.ndarray, iters: int = 8) -> np.ndarray:
    """min |A x - b|^2 subject to lo <= x <= hi (active set by clipping; small dense problems)."""
    n = A.shape[1]
    free = np.ones(n, bool)
    x = np.zeros(n)
    for _ in range(iters):
        x_fix = np.where(free, 0.0, x)
        if free.any():
            Af = A[:, free]
            xf, *_ = np.linalg.lstsq(Af, b - A @ x_fix, rcond=None)
            x = x_fix.copy()
            x[free] = xf
        out = (x < lo - 1e-12) | (x > hi + 1e-12)
        if not out.any():
            return x
        x = np.clip(x, lo, hi)
        free &= ~out
    return np.clip(x, lo, hi)


def stop_plan(qc: np.ndarray, q: np.ndarray, qd: np.ndarray, t_now: np.ndarray, goal: np.ndarray,
              omax: np.ndarray, horizon: int = 8, hold_end: int = 2, reg: float = 0.02,
              smooth: float = 0.05, M: np.ndarray | None = None, ramp: float = 1.0
              ) -> tuple[np.ndarray, np.ndarray]:
    """Target offsets x (horizon, 6) from `goal` that bring the live joints onto `goal` fastest: the least-squares
    tracking error over the horizon (plus `reg` |x|^2 and `smooth` |x_k - x_k-1|^2, in units of the error), with
    |x_j| <= omax_j and the last `hold_end` targets exactly on the goal. Returns (x, predicted live joints) for the
    plan; the caller sends goal + x[0] and plans again next step (receding horizon).

    The servo is linear away from its force clamp, so the response to each offset (step k, joint j) is measured by
    one rollout each, batched."""
    goal = np.asarray(goal, float)
    omax = np.broadcast_to(np.asarray(omax, float), (6,))
    base_t = np.broadcast_to(goal, (horizon, 6)).copy()
    nfree = horizon - hold_end
    nv = nfree * 6
    eps = 1e-4
    trial = np.repeat(base_t[None], nv + 1, axis=0)
    for v in range(nv):
        trial[v + 1, v // 6, v % 6] += eps
    qs = rollout(qc, q, qd, t_now, trial, M)            # (nv + 1, H, 6)
    w = np.repeat((1.0 + np.arange(horizon)) ** ramp, 6)   # later steps weigh more: settled sooner, not smaller early
    e0 = w * (qs[0] - goal).reshape(-1)                  # (H * 6,)
    B = w[:, None] * ((qs[1:] - qs[0][None]) / eps).reshape(nv, -1).T  # (H * 6, nv): d q / d x
    D = np.eye(nfree) - np.eye(nfree, k=-1)
    Ds = np.kron(D, np.eye(6))
    A = np.vstack([B, np.sqrt(reg) * np.eye(nv), np.sqrt(smooth) * Ds])
    b = np.concatenate([-e0, np.zeros(nv), np.zeros(nv)])
    lim = np.tile(omax, nfree)
    x = np.zeros((horizon, 6))
    x[:nfree] = _bounded_lsq(A, b, -lim, lim).reshape(nfree, 6)
    pred = rollout(qc, q, qd, t_now, base_t + x, M)
    return x, pred
