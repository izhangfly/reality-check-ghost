"""Servo model (rc/oracle/fastener_servo.py) and the predictive-control flags (pure NumPy, no engine)."""
from __future__ import annotations

import numpy as np

from rc.oracle import fastener_servo as fs
from rc.oracle.fastener_teacher import TeacherConfig

HOME = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])


def test_defaults_off():
    cfg = TeacherConfig()
    assert not cfg.pc_stop and not cfg.pc_probe and not cfg.pc_contact and cfg.pc_settle_lead == 0
    assert cfg.pc_probe_onset == 0.0 and not cfg.pc_probe_settle


def test_mass_matrix_home():
    M = fs.mass_matrix(HOME)
    assert np.allclose(M, M.T)
    assert np.all(np.linalg.eigvalsh(M) > 0)
    # MuJoCo mj_fullM arm block at HOME (engine 60b22ac), diagonal
    assert np.allclose(np.diag(M), [2.457, 5.323, 3.462, 0.209, 0.155, 0.102], atol=2e-3)


def test_step_holds_and_converges():
    q = HOME.copy()
    qc, ql, qd = fs.step(q, q, np.zeros(6), q, np.zeros(6), fs.mass_matrix(q))
    assert np.allclose(ql, q) and np.allclose(qd, 0.0)
    goal = q + 0.01
    qs = fs.rollout(q, q, np.zeros(6), q, np.broadcast_to(goal, (30, 6)), fs.mass_matrix(q))
    assert np.max(np.abs(qs[-1] - goal)) < 1e-4
    assert fs.settle_in(q, q, np.zeros(6), q, goal, 0.002, 30, fs.mass_matrix(q)) <= 15


def test_stop_plan_bounded_and_ends_on_goal():
    goal = HOME.copy()
    q = goal - np.array([0.0, 0.012, 0.01, -0.03, 0.0, 0.0])          # the live arm lags a stopped command
    qd = np.array([0.0, 0.15, 0.12, -0.4, 0.0, 0.0])
    M = fs.mass_matrix(q)
    omax = np.full(6, 0.008)
    x, pred = fs.stop_plan(goal, q, qd, goal, goal, omax, M=M)
    assert x.shape == (8, 6) and np.all(np.abs(x) <= omax + 1e-12)
    assert np.allclose(x[-2:], 0.0)
    hold = fs.rollout(goal, q, qd, goal, np.broadcast_to(goal, (8, 6)), M)
    err = lambda qs: float(np.sum((qs - goal) ** 2))  # noqa: E731
    assert err(pred) < err(hold)
