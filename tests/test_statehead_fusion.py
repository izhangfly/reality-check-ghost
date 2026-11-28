"""Fusion maths of the statehead hook (no weights needed): synthetic cameras, perfect 2D points."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission" / "fastener_v3"))
from vlm_local.classical import detector as D  # noqa: E402
from vlm_local.classical import statehead as SH  # noqa: E402


class Cam:
    def __init__(self, eye, target, f=420.0, w=640, h=360):
        self.eye = np.asarray(eye, float)
        z = self.eye - np.asarray(target, float)
        z /= np.linalg.norm(z)
        x = np.cross([0, 0, 1.0], z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        self.R = np.column_stack([x, y, z])      # camera looks along -z (mujoco convention)
        self.f, self.width, self.height = f, w, h

    def project(self, p):
        pc = (np.asarray(p, float) - self.eye) @ self.R
        return np.array([self.width / 2 + self.f * pc[0] / -pc[2], self.height / 2 - self.f * pc[1] / -pc[2]])

    def unproject_ray(self, u, v):
        d = self.R @ np.array([(u - self.width / 2) / self.f, -(v - self.height / 2) / self.f, -1.0])
        return self.eye.copy(), d / np.linalg.norm(d)


CAMS = {"left": Cam([0.3, 0.6, 0.6], [0.7, 0.0, 0.0]), "right": Cam([0.3, -0.6, 0.6], [0.7, 0.0, 0.0]),
        "wrist": Cam([0.6, 0.0, 0.5], [0.7, 0.0, 0.0])}


def _det(view, cls_p, head, tip, ctr=None, ax=None, kind="bolt", name="bolt_m24x70"):
    d = D.Detection2D(view, 1, name, kind, 0.9, (0, 0, 10, 10), np.zeros((6, 2)), np.zeros(6))
    cam = CAMS[view]
    d.sh = {"bolt_p": np.asarray(cls_p, float), "flat_p": np.asarray(cls_p, float)[:3],
            "head": cam.project(head), "tip": cam.project(tip),
            "ctr": cam.project(ctr if ctr is not None else head), "ax": cam.project(ax if ax is not None else tip),
            "kconf": np.ones(4), "kit_p": np.ones(13) / 13}
    return d


def test_leaning_bolt_fused_and_classified():
    dims = D._part_dims("bolt_m24x70", "bolt")
    a = np.array([math.cos(math.radians(60)), 0.0, -math.sin(math.radians(60))])   # head down, 30 deg off vertical
    origin = np.array([0.7, 0.05, 0.05])
    head, tip = origin + dims["head_local_x"] * a, origin + dims["tip_x"] * a
    cmap = {v: _det(v, [0.05, 0.1, 0.8, 0.05], head, tip) for v in CAMS}
    pos, axis, hint, info = D._statehead_bolt("bolt_m24x70", dims, cmap, CAMS, origin + 0.05, np.array([0, 0, -1.0]),
                                              "standing")
    assert hint == "leaning" and info["axis_ok"]
    assert np.linalg.norm(pos - origin) < 1e-6 and np.linalg.norm(axis - a) < 1e-6


def test_standing_bolt_snapped_vertical():
    dims = D._part_dims("bolt_m16x50", "bolt")
    origin = np.array([0.75, -0.1, dims["head_local_x"] + 0.5 * dims["head_height"]])
    a = np.array([0.0, 0.0, -1.0])
    head, tip = origin + dims["head_local_x"] * a, origin + dims["tip_x"] * a
    cmap = {v: _det(v, [0.02, 0.95, 0.02, 0.01], head, tip, name="bolt_m16x50") for v in CAMS}
    pos, axis, hint, _ = D._statehead_bolt("bolt_m16x50", dims, cmap, CAMS, origin + [0.1, 0, 0], a, "lying")
    assert hint == "standing" and np.allclose(axis, a) and np.linalg.norm(pos - origin) < 1e-6


def test_unsure_head_keeps_classical():
    dims = D._part_dims("bolt_m16x50", "bolt")
    cmap = {"left": _det("left", [0.3, 0.3, 0.3, 0.1], np.array([0.7, 0, 0.012]), np.array([0.75, 0, 0.012]))}
    assert D._statehead_bolt("bolt_m16x50", dims, cmap, CAMS, np.zeros(3), np.array([1.0, 0, 0]), "lying") is None


def test_onedge_nut_axis_from_lines():
    dims = D._part_dims("nut_m30", "nut")
    c = np.array([0.7, 0.0, 0.5 * dims["across_flats"]])
    ax = np.array([math.cos(0.7), math.sin(0.7), 0.0])
    cmap = {v: _det(v, [0.02, 0.96, 0.02, 0.0], c, c, ctr=c, ax=c + 0.023 * ax, kind="nut", name="nut_m30") for v in CAMS}
    pos, axis, yaw, hint, info = D._statehead_nut("nut_m30", dims, cmap, CAMS, c + [0, 0, -0.01],
                                                  np.array([0, 0, 1.0]), 0.0, "lying")
    assert hint == "on_edge" and info.get("axis") == "lines"
    assert abs(abs(float(axis @ ax)) - 1.0) < 1e-6


def test_fuse_point_drops_outlier_view():
    p = np.array([0.7, 0.0, 0.03])
    rays = [CAMS[v].unproject_ray(*CAMS[v].project(p)) + (1.0,) for v in CAMS]
    o, d = CAMS["wrist"].unproject_ray(*(CAMS["wrist"].project(p) + [25.0, 0]))
    rays[2] = (o, d, 1.0)
    q, n = SH.fuse_point(rays, 0.006)
    assert n == 2 and np.linalg.norm(q - p) < 1e-6


def test_axis_ghost_dropped():
    strong = {"kind": "bolt", "class_name": "bolt_m30x100", "confidence": 0.9, "sh_axis_ok": True,
              "position": [0.7, 0.0, 0.0225], "axis_head_to_tip": [-1.0, 0.0, 0.0]}
    ghost = {"kind": "bolt", "class_name": "bolt_m16x50", "confidence": 0.5, "position": [0.74, 0.003, 0.02],
             "axis_head_to_tip": [0.0, 1.0, 0.0]}
    other = {"kind": "bolt", "class_name": "bolt_m16x50", "confidence": 0.5, "position": [0.7, 0.1, 0.012],
             "axis_head_to_tip": [0.0, 1.0, 0.0]}
    out = D._statehead_drop_axis_ghosts([strong, ghost, other])
    assert strong in out and other in out and ghost not in out


def test_standing_bolt_single_views_use_tip_plane():
    dims = D._part_dims("bolt_m30x100", "bolt")
    origin = np.array([0.85, -0.3, dims["head_local_x"] + 0.5 * dims["head_height"]])
    a = np.array([0.0, 0.0, -1.0])
    head, tip = origin + dims["head_local_x"] * a, origin + dims["tip_x"] * a
    d = _det("left", [0.02, 0.95, 0.02, 0.01], head, tip, name="bolt_m30x100")
    pos, axis, hint, info = D._statehead_bolt("bolt_m30x100", dims, {"left": d}, CAMS, origin + [0.12, 0, 0.05], a,
                                              "lying")
    assert hint == "standing" and info["plane"] and np.linalg.norm(pos - origin) < 1e-6


def test_v2_lying_bolt_tripods_only_keeps_classical_xy(monkeypatch):
    dims = D._part_dims("bolt_m24x70", "bolt")
    a = np.array([1.0, 0.0, 0.0])
    origin = np.array([0.7, 0.05, 0.5 * dims["across_flats"]])
    head, tip = origin + dims["head_local_x"] * a, origin + dims["tip_x"] * a
    cmap = {v: _det(v, [0.97, 0.01, 0.01, 0.01], head, tip) for v in ("left", "right")}
    classical = origin + [0.004, -0.003, 0.0]
    monkeypatch.setenv("RC_STATEHEAD_V2", "0")
    pos1, *_ = D._statehead_bolt("bolt_m24x70", dims, cmap, CAMS, classical, a, "lying")
    assert np.linalg.norm(pos1[:2] - origin[:2]) < 1e-6
    monkeypatch.setenv("RC_STATEHEAD_V2", "1")
    pos2, axis2, hint2, info2 = D._statehead_bolt("bolt_m24x70", dims, cmap, CAMS, classical, a, "lying")
    assert hint2 == "lying" and info2.get("v2_kept_classical_xy") and np.allclose(pos2[:2], classical[:2])
    cmap["wrist"] = _det("wrist", [0.97, 0.01, 0.01, 0.01], head, tip)
    pos3, *_ = D._statehead_bolt("bolt_m24x70", dims, cmap, CAMS, classical, a, "lying")
    assert np.linalg.norm(pos3[:2] - origin[:2]) < 1e-6
