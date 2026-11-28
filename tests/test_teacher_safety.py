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
