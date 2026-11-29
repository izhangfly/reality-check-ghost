"""Unit and integration tests for flag-gated hybrid tripod self-calibration (RC_CAL_HYBRID_PNP)."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FASTENER_V3 = ROOT / "submission" / "fastener_v3"
TEACHER_PERC = ROOT / "submission" / "teacher" / "ghost" / "perception"
if str(FASTENER_V3) not in sys.path:
    sys.path.insert(0, str(FASTENER_V3))


def test_classical_vision_copies_in_sync():
    a = (FASTENER_V3 / "vlm_local" / "classical" / "vision.py").read_bytes()
    b = (TEACHER_PERC / "vlm_local" / "classical" / "vision.py").read_bytes()
    assert a == b, "fastener_v3 and teacher/ghost/perception vision.py must remain byte-identical"


def test_flag_default_off(monkeypatch):
    from vlm_local.classical import vision as V

    monkeypatch.delenv("RC_CAL_HYBRID_PNP", raising=False)
    assert V._flag("RC_CAL_HYBRID_PNP", "0") is False
    monkeypatch.setenv("RC_CAL_HYBRID_PNP", "0")
    assert V._flag("RC_CAL_HYBRID_PNP", "0") is False
    monkeypatch.setenv("RC_CAL_HYBRID_PNP", "1")
    assert V._flag("RC_CAL_HYBRID_PNP", "0") is True


def test_orbit_math_and_rotvec_roundtrip():
    from vlm_local.classical import vision as V

    # SO(3) exp/log roundtrip across representative 3D rotation vectors
    for deg_vec in ([0.0, 0.0, 0.0], [3.2, -2.8, 3.0], [-5.5, 4.1, -6.2], [0.001, -0.002, 0.003]):
        r = np.radians(deg_vec)
        R = V._rodrigues_single(r)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-10)
        r_back = V._mat_to_rotvec(R)
        assert np.allclose(r_back, r, atol=1e-9)

    # Orbiting a camera across (+48, -45, +35) mm must keep the 3D fixture pivot locked on the exact same pixel
    nom_pos, nom_mat = V.side_camera_pose("left")
    W, H = 640, 360
    nom_cam = V.Camera("left", nom_pos, nom_mat, V.SIDE_CAMERA_FOVY, W, H)
    pivot = np.array([V.FIXTURE_ORIGIN[0], V.FIXTURE_ORIGIN[1], 0.055], dtype=float)
    u_tgt, v_tgt = 310.0, 225.0
    d_tgt = np.array([(u_tgt - nom_cam.cx) / nom_cam.f, -(v_tgt - nom_cam.cy) / nom_cam.f, -1.0], dtype=float)
    d_tgt /= np.linalg.norm(d_tgt)

    dp = np.array([0.048, -0.045, 0.035], dtype=float)
    for roll_deg in (-2.5, 0.0, 2.5):
        dr = V._orbit_dr_for_dp(nom_pos, nom_mat, dp, pivot, d_tgt, roll_rad=math.radians(roll_deg))
        cam = V.Camera("left", nom_pos + dp, nom_mat @ V._rodrigues_single(dr), V.SIDE_CAMERA_FOVY, W, H)
        u, v, d = cam.project(pivot)
        assert d > 0.2
        assert abs(float(u) - u_tgt) < 1e-4 and abs(float(v) - v_tgt) < 1e-4


def test_pnp_seed_and_bounds_rejection(monkeypatch):
    from vlm_local.classical import vision as V

    nom_pos, nom_mat = V.side_camera_pose("right")
    W, H = 640, 360
    dp_true = np.array([0.048, -0.045, 0.035], dtype=float)
    dr_true = np.radians([3.2, -2.8, 3.0])
    true_cam = V.Camera("right", nom_pos + dp_true, nom_mat @ V._rodrigues_single(dr_true), V.SIDE_CAMERA_FOVY, W, H)

    # 6 non-collinear 3D seat points on the fixture block top (z = 0.115)
    seats, _ = V._seats_from_fixture_pose(V.FIXTURE_ORIGIN[0], V.FIXTURE_ORIGIN[1], V.FIXTURE_NOMINAL_YAW)
    seat_ids = ["bore_m16", "bore_m24", "bore_m30", "hex_m24", "hex_m30", "hex_m36"]
    obj_pts = np.array([[seats[s][0], seats[s][1], V.FIXTURE_BLOCK_TOP_Z] for s in seat_ids], dtype=float)
    u, v, _ = true_cam.project(obj_pts)
    img_pts = np.column_stack([u, v])

    seed = V._solve_pnp_seed(nom_pos, nom_mat, true_cam.f, true_cam.cx, true_cam.cy, obj_pts, img_pts)
    assert seed is not None
    dp_est, dr_est = seed
    assert float(np.linalg.norm(dp_est - dp_true)) < 1e-3
    assert float(np.degrees(np.linalg.norm(dr_est - dr_true))) < 0.05

    # Corrupted outlier keypoints must never push _calibrate_side_camera past |dp| <= 65 mm, |dr| <= 7 deg
    monkeypatch.setenv("RC_CAL_HYBRID_PNP", "1")
    blank = np.full((H, W, 3), 60, dtype=np.uint8)
    maps = V._edge_maps(blank)
    bad_img_pts = img_pts + np.array([220.0, -140.0])
    fx_pose = np.array([V.FIXTURE_ORIGIN[0], V.FIXTURE_ORIGIN[1], V.FIXTURE_NOMINAL_YAW], dtype=float)
    cam_out, info = V._calibrate_side_camera(blank, "right", maps, None, fx_pose, seat_kpts=(obj_pts, bad_img_pts))
    dp_out = np.asarray(info["dpos"], dtype=float)
    dr_out_deg = np.asarray(info["drot_deg"], dtype=float)
    assert float(np.max(np.abs(dp_out))) <= 0.065 + 1e-9
    assert float(np.max(np.abs(dr_out_deg))) <= 7.0 + 1e-6
    assert np.allclose(cam_out.pos, nom_pos + dp_out)


ENGINE = os.environ.get("RC_ENGINE", "")
HAS_ENGINE = bool(ENGINE) and Path(ENGINE).is_dir()


@pytest.mark.skipif(not HAS_ENGINE, reason="needs RC_ENGINE")
def test_flag_off_is_bit_identical(monkeypatch):
    from rc.common.types import obs_to_envelope
    from rc.sim.tabletop_env import TabletopCell
    from vlm_local.classical import detector as D
    from vlm_local.classical import vision as V

    cell = TabletopCell(render=True)
    obs = cell.reset("bolt_and_nut_to_fixture", 7)
    req = obs_to_envelope(obs, "bit-ident-7", cameras=("wrist", "left", "right"), goal_camera="goal")
    req["step"] = 0

    monkeypatch.delenv("RC_CAL_HYBRID_PNP", raising=False)
    V._HINT_CACHE.clear()
    V._TRIPOD_CACHE.clear()
    D._PRED_MEMO = None
    ref = V.estimate_scene(req)

    monkeypatch.setenv("RC_CAL_HYBRID_PNP", "0")
    V._HINT_CACHE.clear()
    V._TRIPOD_CACHE.clear()
    D._PRED_MEMO = None
    off = V.estimate_scene(req)

    assert ref["camera_calibration"] == off["camera_calibration"]
    for name in ("left", "right"):
        assert np.array_equal(ref["cameras"][name].pos, off["cameras"][name].pos)
        assert np.array_equal(ref["cameras"][name].mat, off["cameras"][name].mat)
    assert [p["kind"] for p in ref["parts"]] == [p["kind"] for p in off["parts"]]
    for a, b in zip(ref["parts"], off["parts"]):
        assert a["position"] == b["position"]


@pytest.mark.skipif(not HAS_ENGINE, reason="needs RC_ENGINE")
def test_extreme_perturbation_recovery(monkeypatch):
    """Proves RC_CAL_HYBRID_PNP=1 recovers (+48, -45, +35) mm + (3.2, -2.8, 3.0) deg tripod jitter
    without z=0.115 coplanar table-ray drift, and keeps step-0 part error tight."""
    import mujoco
    from rc.common.types import obs_to_envelope
    from rc.sim.tabletop_env import TabletopCell
    from vlm_local.classical import detector as D
    from vlm_local.classical import vision as V

    if not (D.detector_enabled() and D.detector_weights_path().is_file()):
        pytest.skip("needs RC_WEIGHTS_DIR detector weights")

    cell = TabletopCell(render=True)
    cell.reset("bolt_and_nut_to_fixture", 42)
    env = cell.env
    m = env.model
    pos0, quat0, fovy0 = env._camera_base
    m.cam_pos[:], m.cam_quat[:], m.cam_fovy[:] = pos0, quat0, fovy0

    dp_ext = np.array([0.048, -0.045, 0.035], dtype=float)
    dr_ext = np.radians([3.2, -2.8, 3.0])
    for name in ("left", "right"):
        idx = m.camera(name).id
        m.cam_pos[idx] = pos0[idx] + dp_ext
        q = quat0[idx].copy()
        mujoco.mju_quatIntegrate(q, dr_ext, 1.0)
        m.cam_quat[idx] = q
    mujoco.mj_forward(m, env.data)
    obs = cell._to_obs(env._obs(), 0)
    req = obs_to_envelope(obs, "extreme-42", cameras=("wrist", "left", "right"), goal_camera="goal")
    req["step"] = 0

    # Baseline (flag off) fails severely on this eval-profile corner
    monkeypatch.setenv("RC_CAL_HYBRID_PNP", "0")
    V._HINT_CACHE.clear()
    V._TRIPOD_CACHE.clear()
    D._PRED_MEMO = None
    res_base = V.estimate_scene(req)

    # Hybrid (flag on) recovers both tripods and table-plane rays accurately
    monkeypatch.setenv("RC_CAL_HYBRID_PNP", "1")
    V._HINT_CACHE.clear()
    V._TRIPOD_CACHE.clear()
    D._PRED_MEMO = None
    res_hyb = V.estimate_scene(req)

    pt_tbl = np.array([0.65, -0.15, 0.0], dtype=float)
    for name in ("left", "right"):
        idx = m.camera(name).id
        tp = np.asarray(env.data.cam_xpos[idx], dtype=float)
        tR = np.asarray(env.data.cam_xmat[idx], dtype=float).reshape(3, 3)
        c_base = res_base["cameras"][name]
        c_hyb = res_hyb["cameras"][name]
        true_cam = V.Camera(name, tp, tR, V.SIDE_CAMERA_FOVY, c_hyb.width, c_hyb.height)

        base_pos_mm = float(np.linalg.norm(c_base.pos - tp)) * 1000.0
        hyb_pos_mm = float(np.linalg.norm(c_hyb.pos - tp)) * 1000.0
        hyb_rot_deg = math.degrees(math.acos(np.clip(0.5 * (np.trace(tR.T @ c_hyb.mat) - 1.0), -1.0, 1.0)))

        # Table-plane (z=0.0) ray accuracy check (guards against coplanar z=0.115 pitch/depth drift)
        ut, vt, _ = true_cam.project(pt_tbl)
        hit = c_hyb.intersect_z(float(ut), float(vt), 0.0)
        assert hit is not None
        tbl_ray_mm = float(np.linalg.norm(hit[:2] - pt_tbl[:2])) * 1000.0

        assert base_pos_mm > 50.0, f"expected baseline to fail on extreme shift, got {base_pos_mm:.1f} mm"
        assert hyb_pos_mm < 15.0, f"{name} hybrid pos error too high: {hyb_pos_mm:.1f} mm"
        assert hyb_rot_deg < 1.5, f"{name} hybrid rot error too high: {hyb_rot_deg:.2f} deg"
        assert tbl_ray_mm < 10.0, f"{name} table-plane ray error too high: {tbl_ray_mm:.1f} mm"
        assert res_hyb["camera_calibration"][name]["mode"] == "hybrid_pnp"

    # Step-0 part positions must be accurate (< 12 mm xy error)
    truth = {}
    for n, tp in env._parts.items():
        p, _ = env.part_pose(n)
        if p[2] > -0.1:
            truth[n] = (tp.part.shape, np.asarray(p, dtype=float))
    matched = 0
    used: set[str] = set()
    for p in res_hyb["parts"]:
        p3 = np.asarray(p["position"], dtype=float)
        cands = [(float(np.linalg.norm(p3[:2] - t[1][:2])), tn)
                 for tn, t in truth.items() if t[0] == p["shape"] and tn not in used]
        if cands:
            dxy, tn = min(cands)
            used.add(tn)
            matched += 1
            assert dxy * 1000.0 < 12.0, f"part {tn} xy error too high: {dxy * 1000.0:.1f} mm"
    assert matched >= 2
