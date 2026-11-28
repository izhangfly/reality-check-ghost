"""KitNet v1 (rc/perception/kitnet.py): metric rectification, the model contract, and the estimator's decision rules."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pytest

from rc.perception import kitnet as KN


def _look_down_camera(cam_xyz, yaw=0.3, f=305.0, w=640, h=360):
    """OpenCV camera at cam_xyz looking straight down, image x rotated by `yaw` about the vertical."""
    c, s = math.cos(yaw), math.sin(yaw)
    # camera axes in the world: x (right), y (down in image), z (forward = world -z)
    xw, yw, zw = np.array([c, s, 0.0]), np.array([s, -c, 0.0]), np.array([0.0, 0.0, -1.0])
    R = np.stack([xw, yw, zw])                     # world -> camera rotation (rows)
    t = -R @ np.asarray(cam_xyz, float)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    return K, T


def _disc_image(K, T, centre, radius, w=640, h=360):
    """Render a white disc of `radius` (m) on the plane z=0 into a black image (per-pixel ray cast)."""
    R, t = T[:3, :3], T[:3, 3]
    o = -R.T @ t
    uu, vv = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    d = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], -1) @ R
    s = -o[2] / d[..., 2]
    p = o + s[..., None] * d
    inside = np.hypot(p[..., 0] - centre[0], p[..., 1] - centre[1]) < radius
    img = np.zeros((h, w, 3), np.uint8)
    img[inside] = 255
    return img


@pytest.mark.parametrize("height,yaw", [(0.15, 0.0), (0.30, 1.1), (0.22, -2.5)])
def test_rectify_is_metric_and_rotation_free(height, yaw):
    centre, r = np.array([0.60, -0.10, 0.0]), 0.015          # a 30 mm disc
    K, T = _look_down_camera([0.62, -0.08, height], yaw=yaw)
    img = _disc_image(K, T, centre, r)
    project, cpos = KN.pinhole(K, T)
    assert np.allclose(cpos, [0.62, -0.08, height])
    crop, sc, ok = KN.rectify(img, project, cpos, centre, 0.0)
    assert crop.shape == (KN.OUT, KN.OUT, 3) and ok > 0.99
    mask = crop[..., 0] > 127
    diam_px = 2 * math.sqrt(mask.sum() / math.pi)
    assert abs(diam_px * KN.RES - 2 * r) < 0.0015            # 30 mm within 1.5 mm, whatever the height or yaw
    ys, xs = np.nonzero(mask)
    assert abs(xs.mean() - (KN.OUT - 1) / 2) < 1.5 and abs(ys.mean() - (KN.OUT - 1) / 2) < 1.5   # centred
    assert abs(sc[0] * KN.H_NORM - height) < 1e-6


def test_plane_centre_follows_the_ray():
    c = KN.plane_centre([0.0, 0.0, 1.0], [0.5, 0.0, 0.5], 0.0)
    assert np.allclose(c, [1.0, 0.0, 0.0])


def test_pose_labels():
    eye = np.eye(3)
    assert KN.pose_label("nut", eye) == "flat"
    on_edge = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])
    assert KN.pose_label("nut", on_edge) == "on_edge"
    assert KN.pose_label("bolt", eye) == "lying"                               # body x horizontal
    standing = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0.0]])                # body x straight down
    assert KN.pose_label("bolt", standing) == "standing"


def test_model_forward_and_wrapper(tmp_path):
    torch = pytest.importorskip("torch")
    m = KN.build_model()
    kl, pl = m(torch.rand(2, 3, KN.OUT, KN.OUT) * 255, torch.rand(2, 2))
    assert kl.shape == (2, len(KN.CLASSES)) and pl.shape == (2, len(KN.POSES))
    torch.save({"state_dict": m.state_dict()}, tmp_path / "kitnet.pt")
    net = KN.KitNet(tmp_path / "kitnet.pt")
    pr = net.kit_probs(np.zeros((KN.OUT, KN.OUT, 3), np.uint8), np.array([0.6, 0.3], np.float32))
    assert set(pr["kits"]) == set(KN.KITS) and abs(sum(pr["kits"].values()) + pr["none"] - 1) < 1e-4
    k, p = KN.best_of_shape(pr, "nut")
    assert KN.SHAPE[k] == "nut" and 0 <= p <= 1


# ------------------------------------------------------------------------------------- estimator decision rules
@dataclass
class _P:
    name: str
    kit_id: str
    pos: np.ndarray = field(default_factory=lambda: np.array([0.6, 0.0, 0.01]))

    @property
    def shape(self):
        return self.kit_id.split("_")[0]


@dataclass
class _S:
    parts: dict
    table_z: float = 0.0
    seats: dict = field(default_factory=dict)


class _Net:
    def __init__(self, kits, none=0.0):
        self.kits, self.none = kits, none

    def kit_probs(self, crop, sc):
        return {"kits": {k: self.kits.get(k, 0.0) for k in KN.KITS}, "none": self.none, "pose": {}}


class _Cam:
    pos = np.array([0.6, 0.0, 0.25])

    def project(self, pts):
        pts = np.asarray(pts, float)
        return 320 + (pts[:, 0] - 0.6) * 1500, 180 + pts[:, 1] * 1500, np.full(len(pts), 0.25)


def _estimator(monkeypatch, parts, net):
    from rc.perception import fastener_source as FSRC
    est = FSRC.Estimator.__new__(FSRC.Estimator)
    est.state = _S(parts)
    est.held, est.log = None, []
    est._geo_best, est._kn_votes, est.kit_revised, est._size_votes = None, {}, {}, {}
    est._kn_touched, est._kn_xy0, est._kn_confirmed = set(), {}, set()
    monkeypatch.setattr(KN, "load", lambda: net)
    return est


def test_kitnet_needs_two_confident_looks_or_geometry(monkeypatch):
    parts = {"p0": _P("p0", "nut_m24"), "p1": _P("p1", "nut_m30")}
    img = np.zeros((360, 640, 3), np.uint8)
    est = _estimator(monkeypatch, parts, _Net({"nut_m30": 0.95, "nut_m24": 0.05}))
    cur = parts["p0"]
    assert est._kitnet_kit(img, _Cam(), cur, cur.pos, 10) == "nut_m24"        # first confident look: no resize yet
    assert est._kitnet_kit(img, _Cam(), cur, cur.pos, 18) == "nut_m30"        # second look agrees: resize
    assert est.kit_revised == {"p0": "nut_m30"}
    # unconfident KitNet resizes only with the outline measurement's agreement
    est2 = _estimator(monkeypatch, {"p0": _P("p0", "nut_m24")}, _Net({"nut_m30": 0.7, "nut_m24": 0.3}))
    c2 = est2.state.parts["p0"]
    assert est2._kitnet_kit(img, _Cam(), c2, c2.pos, 10) == "nut_m24"
    est2._geo_best = "nut_m30"
    assert est2._kitnet_kit(img, _Cam(), c2, c2.pos, 18) == "nut_m30"


def test_kitnet_vetoes_and_abstains(monkeypatch):
    from rc.perception import fastener_source as FSRC
    img = np.zeros((360, 640, 3), np.uint8)
    est = _estimator(monkeypatch, {"p0": _P("p0", "nut_m24")}, _Net({"nut_m24": 0.97}))
    cur = est.state.parts["p0"]
    est._geo_best = "nut_m30"                                                 # outline says M30, KitNet says M24
    assert est._kitnet_kit(img, _Cam(), cur, cur.pos, 10) == "nut_m24"
    est_none = _estimator(monkeypatch, {"p0": _P("p0", "nut_m24")}, _Net({"nut_m24": 0.1}, none=0.9))
    assert est_none._kitnet_kit(img, _Cam(), cur, cur.pos, 10) == FSRC.NO_OPINION   # nothing centred: abstain
    est_off = _estimator(monkeypatch, {"p0": _P("p0", "nut_m24")}, None)
    assert est_off._kitnet_kit(img, _Cam(), cur, cur.pos, 10) is None         # no weights: old path


def test_swap_partner(monkeypatch):
    parts = {"p0": _P("p0", "nut_m24"), "p1": _P("p1", "nut_m30"), "w": _P("w", "washer_m16")}
    est = _estimator(monkeypatch, parts, None)
    assert est._swap_partner("p0", parts["p0"], "nut_m30") == "p1"
    # another part still carries the old size: not a swap (two M24 + one M30 read correctly elsewhere)
    parts["p2"] = _P("p2", "nut_m24")
    assert est._swap_partner("p0", parts["p0"], "nut_m30") is None


def test_no_resize_after_grasp_or_track_jump(monkeypatch):
    img = np.zeros((360, 640, 3), np.uint8)
    parts = {"p0": _P("p0", "nut_m24")}
    est = _estimator(monkeypatch, parts, _Net({"nut_m30": 0.95}))
    cur = parts["p0"]
    est._kn_touched.add("p0")                                                # the hand has had it
    assert est._kitnet_kit(img, _Cam(), cur, cur.pos, 10) == "nut_m24"
    assert est._kitnet_kit(img, _Cam(), cur, cur.pos, 18) == "nut_m24"
    est2 = _estimator(monkeypatch, {"p0": _P("p0", "nut_m24")}, _Net({"nut_m30": 0.95}))
    c2 = est2.state.parts["p0"]
    est2._kn_xy0["p0"] = np.array([0.30, 0.20])                              # first seen 30+ cm away
    assert est2._kitnet_kit(img, _Cam(), c2, c2.pos, 10) == "nut_m24"
    assert est2._kitnet_kit(img, _Cam(), c2, c2.pos, 18) == "nut_m24"


def test_swap_partner_skips_confirmed_and_touched(monkeypatch):
    parts = {"p0": _P("p0", "nut_m24"), "p1": _P("p1", "nut_m30")}
    est = _estimator(monkeypatch, parts, None)
    est._kn_confirmed.add("p1")
    assert est._swap_partner("p0", parts["p0"], "nut_m30") is None
    est._kn_confirmed.clear()
    est._kn_touched.add("p1")
    assert est._swap_partner("p0", parts["p0"], "nut_m30") is None
