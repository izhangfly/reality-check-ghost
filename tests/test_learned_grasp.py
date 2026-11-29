"""learned_grasp (#195): judge-safe scorer module and the teacher hook, without the engine."""
import math

import numpy as np

from rc.oracle import grasp_model as GM
from rc.oracle.fastener_teacher import Teacher, TeacherConfig


def test_flag_default_off():
    assert TeacherConfig().learned_grasp is False


def test_candidate_grid_nominal_first():
    g = GM.candidate_grid("washer_m20", 0.008)
    assert tuple(g[0]) == (0.0, 0.0, 0.0, 0.0, 0.008)
    assert len({tuple(r) for r in g}) == len(g)
    n = GM.candidate_grid("nut_m16", 0.0)
    assert tuple(n[0]) == (0.0, 0.0, 0.0, 0.0, 0.0) and (n[:, 4] == 0).all()
    assert np.isclose(np.abs(n[:, 3]).max(), math.radians(15))


def test_cand_vec_full_close_flag():
    assert GM.cand_vec((0, 0, 0, 0, 0.0))[5] == 1.0
    assert GM.cand_vec((0, 0, 0, 0, 0.008))[5] == 0.0


def test_missing_weights_is_none(tmp_path, monkeypatch):
    assert GM.GraspScorer.load(tmp_path) is None
    monkeypatch.setenv("RC_GRASP_WEIGHTS", str(tmp_path / "nope.ts"))
    GM._SCORER.clear()
    assert GM.scorer() is None
    GM._SCORER.clear()


def test_lg_apply_offsets_in_site_frame():
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])     # site x = world y
    p, Rn = Teacher._lg_apply((np.zeros(3), R), (0.003, 0.0, 0.001, 0.0, 0.0))
    assert np.allclose(p, [0.0, 0.003, 0.001])
    p, Rn = Teacher._lg_apply((np.zeros(3), R), (0.0, 0.0, 0.0, math.pi / 2, 0.0))
    assert np.allclose(p, 0) and np.allclose(Rn[:, 0], R[:, 1])


def test_crop_centre_projects_to_middle():
    cam = {"T": np.eye(4), "fovy": 60.0, "w": 640, "h": 360}
    cam["T"][:3, 3] = [0, 0, 0.3]                       # looking down -z from 0.3 m
    img = np.zeros((360, 640, 3), np.uint8)
    img[170:190, 310:330] = 255
    c = GM.wrist_crop(img, cam, np.array([0.0, 0.0, 0.0]))
    assert c.shape == (GM.INPUT_PX, GM.INPUT_PX, 3)
    ys, xs = np.nonzero(c[..., 0] > 128)
    assert abs(ys.mean() - GM.INPUT_PX / 2) < 3 and abs(xs.mean() - GM.INPUT_PX / 2) < 3
