"""Safety governor (rc/oracle/fastener_safety.py) against the a4979fc safety box: pure NumPy, no engine."""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission" / "teacher"))

from ghost.kin import HOME_Q, forward_kinematics  # noqa: E402
from rc.oracle import fastener_safety as fs  # noqa: E402


def test_chain_matches_kin():
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = HOME_Q + rng.normal(0, 0.7, 6)
        fk = forward_kinematics(q)
        pts, _ = fs.chain(q)
        assert np.abs(pts - np.vstack([fk.joint_pos_world, fk.tool0_pos[None]])).max() < 5e-6


def test_home_is_safe_and_speed_capped():
    assert fs.violation(HOME_Q, 0.01, math.radians(2)) is None
    dq = np.full(6, 0.046)
    assert fs.flange_speed(HOME_Q, dq) > 0.6
    out = fs.govern(HOME_Q, dq, vmax=0.5)
    assert fs.flange_speed(HOME_Q, out) <= 0.5 + 1e-9
    assert np.allclose(out / np.linalg.norm(out), dq / np.linalg.norm(dq))   # direction kept when only speed binds


def test_barrier_keeps_box_while_driving_out():
    rng = np.random.default_rng(1)
    for d0 in (np.array([1.0, 0, 0, 0, 0, 0]), np.array([-1.0, 0, 0, 0, 0, 0]), np.array([0, 1.0, -0.5, 0, 0, 0]),
               np.array([0, -1.0, 0.8, 0, 0, 0])):
        q = HOME_Q.copy()
        for _ in range(400):
            dq = fs.govern(q, 0.046 * d0 + rng.normal(0, 0.004, 6), vmax=0.5, step_max=0.046)
            q = q + dq
            assert fs.violation(q) is None, (d0, fs.violation(q))
            assert fs.flange_speed(q - dq, dq) <= 0.5 + 1e-3


def test_path_safe():
    q1 = HOME_Q.copy()
    q1[0] += math.radians(100)        # J1 past HOME + 90 deg
    assert not fs.path_safe(HOME_Q, q1)
    assert fs.path_safe(HOME_Q, HOME_Q + 0.01)


def test_servo_filter_matches_engine_substeps():
    # rc_engine/tasks/tabletop.py _drive: q_cmd += PHYSICS_DT / SERVOJ_LOOKAHEAD * (target - q_cmd), 10 substeps
    rng = np.random.default_rng(2)
    qf, target = rng.normal(0, 1, 6), rng.normal(0, 1, 6)
    ref = qf.copy()
    for _ in range(10):
        ref += 0.05 * (target - ref)
    assert np.abs(fs.servo_filter_step(qf, target) - ref).max() < 1e-12


def test_servo_guard_off_is_unchanged_and_on_caps_the_servo_speed():
    rng = np.random.default_rng(3)
    for _ in range(50):
        q0 = HOME_Q + rng.normal(0, 0.3, 6)
        dq = rng.normal(0, 0.03, 6)
        q_live = q0 - rng.normal(0, 0.03, 6)
        prev = np.abs(rng.normal(0, 0.02, 6))
        base = fs.govern(q0, dq, 0.5, q_live=q_live, dq_prev=prev)
        assert np.array_equal(base, fs.govern(q0, dq, 0.5, q_live=q_live, dq_prev=prev, q_filt=None))
        q_filt = q_live + rng.normal(0, 0.01, 6)
        out = fs.govern(q0, dq, 0.5, q_live=q_live, dq_prev=prev, q_filt=q_filt, servo_vmax=0.7)
        if fs.servo_speed(q_live, q_filt, np.zeros(6)) > 0.7:
            continue                                   # backed off toward the live pose instead
        assert np.linalg.norm(out) <= np.linalg.norm(base) + 1e-12
        assert fs.servo_speed(q_live, q_filt, out) <= 0.7 + 1e-6 or np.array_equal(out, base)


def test_servo_guard_backs_off_a_contact_held_error():
    # s1_053_yaw s6200 (#137) one step before the 0.607 m/s stop: J1 / J5 held ~0.04-0.09 rad off the servo setpoint
    q_live = HOME_Q.copy()
    q_filt = q_live + np.array([0.035, -0.048, -0.013, 0.0, 0.088, 0.002])
    q0 = q_filt + np.array([0.03, 0.012, 0.001, -0.019, -0.046, 0.033])
    dq = np.array([0.029, 0.012, 0.001, -0.019, -0.046, 0.033])
    assert fs.servo_speed(q_live, q_filt, np.zeros(6)) > 0.7
    out = fs.govern(q0, dq, 0.5, q_live=q_live, dq_prev=np.abs(dq), q_filt=q_filt, servo_vmax=0.7)
    assert np.allclose(out, 0.5 * (q_live - q0)) or fs.flange_speed(q0, out) <= 0.5 + 1e-9
    assert float(out @ (q_live - q0)) > 0                # toward the live pose
