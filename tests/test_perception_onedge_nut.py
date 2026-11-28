"""On-edge nut silhouette fit (issue #74, rc/perception/fastener_source.Estimator._nut_fit): the wrist view's
foreground is matched against the kit model on edge (yaw search) and lying flat; the on-edge axis comes from the
best on-edge fit."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission" / "teacher" / "ghost" / "perception"))
from vlm_local.classical import vision as V  # noqa: E402

from rc.perception.fastener_source import Estimator  # noqa: E402


def _est():
    e = Estimator.__new__(Estimator)          # no detector / planner needed for the fit itself
    e.V = V
    return e


def _cam(x0=0.6, y0=-0.05, z=0.25, tilt_deg=20.0):
    """Wrist-like camera above the part, pitched tilt_deg off straight down (looking toward +y)."""
    t = math.radians(tilt_deg)
    fwd = np.array([0.0, math.sin(t), -math.cos(t)])
    right = np.array([1.0, 0.0, 0.0])
    up = np.cross(-fwd, right)
    return V.Camera("wrist", np.array([x0, y0, z]), np.column_stack([right, up, -fwd]), 55.0, 640, 360)


def _render(cam, kit, ptype, x, y, yaw):
    part = V.KIT_PARTS[kit]
    p, R, _ = V._part_pose_world(part, ptype, x, y, yaw)
    rast = V._rasterize_part_in_crop(part, np.asarray(p, float), R, cam, None, pad=0)
    assert rast is not None
    (x0, y0, x1, y1), solid, _hole = rast
    img = np.full((cam.height, cam.width, 3), (70, 60, 50), np.uint8)
    img[y0:y1, x0:x1][solid] = (190, 190, 195)
    return img, SimpleNamespace(xyxy=(float(x0), float(y0), float(x1), float(y1)))


@pytest.mark.parametrize("axis_deg", [10.0, 47.0, 95.0, 160.0])
def test_on_edge_axis_from_wrist_fit(axis_deg):
    cam = _cam()
    img, det = _render(cam, "nut_m24", "on_edge", 0.6, 0.02, math.radians(axis_deg))
    fit = _est()._nut_fit(img, det, cam, (0.602, 0.018), "nut_m24", 0.0)
    assert fit is not None
    a = np.array([math.cos(math.radians(axis_deg)), math.sin(math.radians(axis_deg)), 0.0])
    err = math.degrees(math.acos(min(1.0, abs(float(fit["axis"] @ a)))))
    assert err < 5.0
    assert fit["edge_iou"] > fit["flat_iou"] + 0.15


def test_flat_nut_prefers_flat_fit():
    cam = _cam()
    img, det = _render(cam, "nut_m24", "lying", 0.6, 0.02, math.radians(17.0))
    fit = _est()._nut_fit(img, det, cam, (0.6, 0.02), "nut_m24", 0.0)
    assert fit is not None and fit["flat_iou"] > fit["edge_iou"] + 0.15


def test_cut_by_image_edge_is_none():
    cam = _cam()
    img = np.zeros((cam.height, cam.width, 3), np.uint8)
    assert _est()._nut_fit(img, SimpleNamespace(xyxy=(0.0, 10.0, 40.0, 60.0)), cam, (0.6, 0.0), "nut_m24", 0.0) is None
