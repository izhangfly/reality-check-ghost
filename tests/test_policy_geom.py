"""geom backend pieces: pixel -> table plane, task kinds, waypoint arrival on FakeCell."""
from __future__ import annotations

import numpy as np
import pytest

from rc.policy.backends.geom import mask_centroid, pixel_to_plane, task_kind
from rc.runner.fakes import CUP_Z, FakeCell, calibration, project


@pytest.mark.parametrize("xy", [(0.5, 0.1), (0.62, -0.12), (0.4, 0.0)])
def test_pixel_to_plane_inverts_projection(xy):
    p = np.array([xy[0], xy[1], CUP_Z])
    uv = project(p)
    back = pixel_to_plane(uv, (480, 640), calibration()["overhead"], CUP_Z)
    np.testing.assert_allclose(back, p, atol=1e-9)
    # masks at half resolution map to the same point (within half a pixel)
    back2 = pixel_to_plane((uv + 0.5) / 2 - 0.5, (240, 320), calibration()["overhead"], CUP_Z)
    np.testing.assert_allclose(back2[:2], p[:2], atol=2e-3)


def test_opengl_convention():
    cal = dict(calibration()["overhead"])
    T = np.array(cal["T_world_cam"])
    T[:3, 1] *= -1   # opencv -> opengl: flip y and z camera axes
    T[:3, 2] *= -1
    cal.update(T_world_cam=T.tolist(), convention="opengl")
    p = np.array([0.55, 0.07, CUP_Z])
    np.testing.assert_allclose(pixel_to_plane(project(p), (480, 640), cal, CUP_Z), p, atol=1e-9)


def test_mask_centroid_threshold():
    m = np.zeros((10, 10), bool)
    m[2:4, 2:4] = True
    assert mask_centroid(m, 5) is None
    c, n = mask_centroid(m, 4)
    assert n == 4 and np.allclose(c, [2.5, 2.5])


@pytest.mark.parametrize("task,instr,kind", [
    ("cup_stack_v0", "", "stack"), ("cup_tip_v0", "", "tip"), ("cup_place_v0", "", "place"),
    ("hidden", "put the red cup on the green plate", "place"), ("cup_lift_v0", "lift the cup", "lift"),
    ("hidden", "move a cube into the green bin", "place"), ("hidden", "", "auto"),
])
def test_task_kind(task, instr, kind):
    assert task_kind(task, instr) == kind


def test_fakecell_localisation_matches_truth(tmp_path, monkeypatch):
    from rc.common.types import obs_to_envelope
    from rc.policy.config import write_example_weights
    from rc.policy.main import RCPolicy
    monkeypatch.setenv("RC_WEIGHTS_DIR", str(write_example_weights(tmp_path / "g", "geom", calibration=calibration(),
                                                                   debug=True)))
    env = FakeCell()
    p = RCPolicy()
    p.load()
    p.grounding_override = lambda obs, images: env.gt_grounding()
    obs = env.reset("cup_lift_v0", 7)
    a = p.act(obs_to_envelope(obs, "loc"))
    wp = a["_ghost"]["info"]["tgt"]
    np.testing.assert_allclose(wp[:2], env.cup[:2], atol=0.005)
