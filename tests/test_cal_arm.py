"""Unit tests for RC_CAL_ARM (robot-arm/pedestal Kabsch-locked tripod calibration + confidence gate)."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission" / "fastener_v3"))

from vlm_local.classical import vision as V


def test_vendored_copies_identical():
    a = (ROOT / "submission" / "fastener_v3" / "vlm_local" / "classical" / "vision.py").read_bytes()
    b = (ROOT / "submission" / "teacher" / "ghost" / "perception" / "vlm_local" / "classical" / "vision.py").read_bytes()
    assert a == b, "vendored vision.py out of sync; run tools/build_teacher_submission.py --sync"


def test_default_off():
    os.environ.pop("RC_CAL_ARM", None)
    assert V._cal_arm() is False
    assert V.arm_cal_observe({"episode_id": "e1", "step": 0}) is False


def test_kabsch_recovers_exact_rotation():
    rng = np.random.default_rng(42)
    rv = np.array([0.04, -0.05, 0.03], dtype=np.float64)
    R_true = V._rodrigues_batch(rv[None])[0]
    cam_rays = rng.normal(size=(6, 3))
    cam_rays /= np.linalg.norm(cam_rays, axis=-1, keepdims=True)
    world_rays = cam_rays @ R_true.T
    R_est = V._kabsch_rot(world_rays, cam_rays)
    assert np.allclose(R_est, R_true, atol=1e-10)
    rv_est = V._mat_to_rotvec(R_est)
    assert np.allclose(rv_est, rv, atol=1e-9)


def test_orbit_dr_keeps_pivot_ray_locked():
    nom_pos, nom_mat = V.side_camera_pose("left")
    pivot = np.array([0.594, 0.009, 0.06], float)
    dp0 = np.array([0.01, -0.01, 0.005])
    dr0 = np.array([0.01, -0.02, 0.005])
    dp1 = dp0 + np.array([0.02, 0.015, -0.01])
    dr1 = V._orbit_dr(nom_pos, nom_mat, dp0, dr0, dp1, pivot)

    cam0 = V.Camera("left", nom_pos + dp0, nom_mat @ V._rodrigues_batch(dr0[None])[0], V.SIDE_CAMERA_FOVY, 640, 360)
    cam1 = V.Camera("left", nom_pos + dp1, nom_mat @ V._rodrigues_batch(dr1[None])[0], V.SIDE_CAMERA_FOVY, 640, 360)
    u0, v0, _ = cam0.project(pivot[None])
    u1, v1, _ = cam1.project(pivot[None])
    assert math.hypot(float(u1[0] - u0[0]), float(v1[0] - v0[0])) < 1e-4


def test_confidence_gate_thresholds():
    good_info = {
        "left": {"fix_score": 2.4, "arm_score": 1.8, "kpt_reproj_px": 1.5},
        "right": {"fix_score": 2.1, "arm_score": 1.2, "kpt_reproj_px": 2.0},
    }
    conf, low = V._eval_cal_confidence(good_info, [1.2, 2.5, 1.8])
    assert conf >= 0.9 and low is False

    bad_skew_conf, bad_skew_low = V._eval_cal_confidence(good_info, [18.0, 22.0, 30.0])
    assert bad_skew_low is True and bad_skew_conf < 0.55

    bad_fit_info = {
        "left": {"fix_score": 0.8, "arm_score": 0.4, "kpt_reproj_px": 7.5},
        "right": {"fix_score": 2.0, "arm_score": 1.2, "kpt_reproj_px": 2.0},
    }
    conf_f, low_f = V._eval_cal_confidence(bad_fit_info, [2.0])
    assert low_f is True and conf_f < 0.55
