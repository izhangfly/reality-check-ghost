"""Template-lookup pose state (issue #144, vlm_local/classical/template_state.py): synthetic renders of a kit part on
a dark table are classified back to their rest state; the flag is off by default."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission" / "teacher" / "ghost" / "perception"))
from vlm_local.classical import template_state as TS  # noqa: E402
from vlm_local.classical import vision as V  # noqa: E402


def _cam(x0=0.75, y0=-0.30, z=0.55, look=(0.75, 0.0, 0.0)):
    eye, tgt = np.array([x0, y0, z]), np.array(look)
    fwd = (tgt - eye) / np.linalg.norm(tgt - eye)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return V.Camera("left", eye, np.column_stack([right, up, -fwd]), 55.0, 640, 360)


def _image(cam, part, pos, R):
    img = np.full((cam.height, cam.width, 3), (60, 45, 35), np.uint8)       # dark table
    (x0, y0, x1, y1), solid, _ = V._rasterize_part_in_crop(part, pos, R, cam, None, pad=0)
    img[y0:y1, x0:x1][solid] = (170, 170, 165)                              # light grey PLA
    ys, xs = np.nonzero(solid)
    return img, (x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1)


@pytest.mark.parametrize("ptype,yaw", [("on_edge", 0.4), ("on_edge", 1.9), ("lying", 0.3)])
def test_nut_state_recovered(ptype, yaw):
    cam = _cam()
    part = V.KIT_PARTS["nut_m30"]
    pos, R = TS.nut_pose(part, ptype, 0.76, 0.01, yaw)
    img, box = _image(cam, part, pos, R)
    v = TS._View(V, img, box, cam, "left")
    res = TS.classify_nut(V, part, [v], pos[:2] + np.array([0.004, -0.003]))
    cls, _m = TS._decide_nut(res)
    assert cls == ptype
    if ptype == "on_edge":
        ax = res["on_edge"]["R"][:, 2]
        err = math.degrees(math.acos(min(1.0, abs(float(ax @ R[:, 2])))))
        assert err < 10.0


def test_bolt_lean_vs_standing():
    cam = _cam()
    part = V.KIT_PARTS["bolt_m24x70"]
    fixture = (0.70, 0.12, 0.0)
    face = TS.lean_face_world(fixture, 0.0)
    pos, R = TS.lean_pose(part, face, 0.03, math.radians(TS.TIP_OVER_DEG["bolt_m24x70"] + 5.0))
    img, box = _image(cam, part, pos, R)
    v = TS._View(V, img, box, cam, "left")
    res = TS.classify_bolt(V, part, [v], pos[:2], fixture, 0.0)
    assert res["leaning"]["iou"] > res["standing"]["iou"] + 0.05


def test_flag_off_by_default(monkeypatch):
    monkeypatch.delenv("RC_TEMPLATE_STATE", raising=False)
    assert not TS.enabled() and not TS.acting()
    monkeypatch.setenv("RC_TEMPLATE_STATE", "shadow")
    assert TS.enabled() and not TS.acting()
