# Vendored from rc/perception/kitnet.py by tools/build_teacher_submission.py --sync. Do not edit here.
"""KitNet v1: kit size + pose + "no part centred" from a METRIC-RECTIFIED wrist crop (learned component, CPU).

Why rectify: in a raw wrist image the apparent size of a part depends on how high the camera is, so the detector's
class in a close-up is not a size measurement (an M30 nut seen from 0.14 m looks like an M36 seen from 0.17 m). Here
every crop is resampled through the exact homography of the support plane (table top, or the block top for a seated
part) onto a fixed metric grid (RES m per pixel, north-up in the world frame), using the wrist camera pose from
forward kinematics. A part's footprint then has a fixed size in pixels per kit, and the camera height above the plane
is passed as a scalar so the net can undo the parallax of tall parts (a nut's top face sits 11-31 mm above the plane).
In-plane rotation is a pure image rotation on this grid, so training uses 360 deg rotation augmentation (and no
scale augmentation): the unclocked (8eda78f) and clocked (a4979fc, Rz 7pi/8 tool mount) wrists look the same.

    from rc.perception import kitnet
    net = kitnet.load()                                   # None when the weights are missing or torch is absent
    crop, sc, ok = kitnet.rectify(img, cam.project, cam.pos, part_xyz, z_plane=table_z)
    p = net.kit_probs(crop, sc)                           # {"kits": {kit: p}, "none": p, "pose": {cls: p}}

Weights: $RC_KITNET_WEIGHTS, else $RC_WEIGHTS_DIR/perception/kitnet.pt (judged: /weights/perception/kitnet.pt).
Only numpy, opencv and torch (all in the judged image); no network, no torchvision needed at inference.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Callable

import numpy as np

KITS = ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30",
        "nut_m36", "washer_m12", "washer_m16", "washer_m20", "washer_m33")
NONE = "none"                       # class 13: no part centred in the crop
CLASSES = KITS + (NONE,)
POSES = ("flat", "on_edge", "standing", "lying", "leaning")
SHAPE = {k: k.split("_")[0] for k in KITS}

RES = 0.0006        # m per rectified pixel (128 px = 76.8 mm: an M36 nut, an M33 washer and a bolt head all fit)
OUT = 128           # network input size
STORE = 208         # stored training crop size (rotation + translation augmentation, then a centre 128 crop)
BLOCK_TOP_Z = 0.115
H_NORM = 0.30       # scalar normalisation (m)


# ----------------------------------------------------------------------------------------------- geometry
def plane_centre(cam_pos, p, z_plane: float) -> np.ndarray:
    """Where the ray from the camera through the 3D point p meets the plane z = z_plane (the crop centre). Parts
    stand up to 12 cm above their support plane; centring on the ray keeps them centred whatever the view angle."""
    o = np.asarray(cam_pos, float)
    p = np.asarray(p, float)
    d = p - o
    if abs(d[2]) < 1e-6:
        return np.array([p[0], p[1], z_plane])
    t = (z_plane - o[2]) / d[2]
    if t <= 0:
        return np.array([p[0], p[1], z_plane])
    return o + t * d


def scalars(cam_pos, centre, z_plane: float) -> np.ndarray:
    """(camera height above the plane, horizontal camera offset from the crop centre), both / H_NORM."""
    o = np.asarray(cam_pos, float)
    c = np.asarray(centre, float)
    return np.array([(o[2] - z_plane) / H_NORM, float(np.hypot(o[0] - c[0], o[1] - c[1])) / H_NORM], np.float32)


def rectify(img: np.ndarray, project: Callable, cam_pos, part_xyz, z_plane: float, size: int = OUT,
            res: float = RES, yaw: float = 0.0) -> tuple[np.ndarray, np.ndarray, float]:
    """Metric top-down crop of the plane z = z_plane around the ray through `part_xyz`.

    project: world (N, 3) -> (u, v, depth) in pixels (the team's vision.Camera.project convention: principal point
    W/2, H/2, continuous). Returns (size x size x 3 uint8 crop, scalars, fraction of the grid inside the image)."""
    import cv2
    c = plane_centre(cam_pos, part_xyz, z_plane)
    g = (np.arange(size, dtype=np.float64) - 0.5 * (size - 1)) * res
    X, Y = np.meshgrid(g, -g)                              # column -> +x, row -> -y (north up)
    if yaw:
        cy, sy = math.cos(yaw), math.sin(yaw)
        X, Y = cy * X - sy * Y, sy * X + cy * Y
    pts = np.stack([c[0] + X, c[1] + Y, np.full_like(X, z_plane)], -1).reshape(-1, 3)
    u, v, depth = project(pts)
    u, v, depth = (np.asarray(a, np.float64).reshape(size, size) for a in (u, v, depth))
    h, w = img.shape[:2]
    ok = (depth > 1e-3) & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    # pixel (u, v) in the continuous convention covers [u, u+1): sample the centre of the pixel grid
    mu = np.where(ok, u - 0.5, -10).astype(np.float32)
    mv = np.where(ok, v - 0.5, -10).astype(np.float32)
    crop = cv2.remap(np.ascontiguousarray(img), mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                     borderValue=(0, 0, 0))
    return crop, scalars(cam_pos, c, z_plane), float(ok.mean())


def pinhole(K, T_cam_world_opencv) -> tuple[Callable, np.ndarray]:
    """(project, camera position) for an OpenCV camera (x right, y down, z forward), e.g. Alex's labels.jsonl."""
    K = np.asarray(K, float)
    T = np.asarray(T_cam_world_opencv, float)
    R, t = T[:3, :3], T[:3, 3]

    def project(pts):
        pc = np.asarray(pts, float) @ R.T + t
        z = pc[:, 2]
        zs = np.where(z > 1e-4, z, 1e-4)
        return K[0, 0] * pc[:, 0] / zs + K[0, 2], K[1, 1] * pc[:, 1] / zs + K[1, 2], z

    return project, -R.T @ t


def support_plane(table_z: float, part_low_z: float) -> float:
    """Support plane of a part from the height of its lowest point: the table, or the block top when seated."""
    return BLOCK_TOP_Z + table_z if part_low_z - table_z > 0.08 else table_z


# ----------------------------------------------------------------------------------------------- model
def _resnet18(n_scalar: int = 2):
    """ResNet18 trunk with torchvision's parameter names (so ImageNet weights load by name at train time), plus a
    scalar branch and three heads. Pure torch: the judged image does not need torchvision for inference."""
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, cin, cout, stride):
            super().__init__()
            self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(cout)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
            self.bn2 = nn.BatchNorm2d(cout)
            self.downsample = (nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
                               if stride != 1 or cin != cout else None)

        def forward(self, x):
            idt = x if self.downsample is None else self.downsample(x)
            y = self.relu(self.bn1(self.conv1(x)))
            return self.relu(self.bn2(self.conv2(y)) + idt)

    class KitNetModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool2d(3, 2, 1)
            self.layer1 = nn.Sequential(Block(64, 64, 1), Block(64, 64, 1))
            self.layer2 = nn.Sequential(Block(64, 128, 2), Block(128, 128, 1))
            self.layer3 = nn.Sequential(Block(128, 256, 2), Block(256, 256, 1))
            self.layer4 = nn.Sequential(Block(256, 512, 2), Block(512, 512, 1))
            self.sc = nn.Sequential(nn.Linear(n_scalar, 64), nn.ReLU(inplace=True))
            self.mix = nn.Sequential(nn.Linear(512 + 64, 256), nn.ReLU(inplace=True))
            self.kit = nn.Linear(256, len(CLASSES))
            self.pose = nn.Linear(256, len(POSES))
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)

        def forward(self, x, s):
            """x: (B, 3, H, W) float in 0..255 (RGB); s: (B, n_scalar). Returns (kit logits, pose logits)."""
            x = (x - self.mean) / self.std
            x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
            x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
            f = torch.flatten(nn.functional.adaptive_avg_pool2d(x, 1), 1)
            h = self.mix(torch.cat([f, self.sc(s)], 1))
            return self.kit(h), self.pose(h)

    return KitNetModel()


def build_model():
    return _resnet18()


class KitNet:
    """CPU inference wrapper. kit_probs() takes one rectified crop (uint8 OUT x OUT x 3) and its scalars."""

    def __init__(self, path: str | Path, threads: int = 2):
        import torch
        self.torch = torch
        blob = torch.load(str(path), map_location="cpu", weights_only=True)
        self.model = build_model()
        self.model.load_state_dict(blob["state_dict"] if "state_dict" in blob else blob)
        self.model.eval()
        self.threads = threads
        self.path = str(path)

    def kit_probs(self, crop: np.ndarray, sc: np.ndarray) -> dict:
        torch = self.torch
        prev = torch.get_num_threads()
        try:
            if self.threads:
                torch.set_num_threads(self.threads)
            with torch.inference_mode():
                x = torch.from_numpy(np.ascontiguousarray(crop)).permute(2, 0, 1)[None].float()
                s = torch.from_numpy(np.asarray(sc, np.float32))[None]
                kl, pl = self.model(x, s)
                pk = torch.softmax(kl, 1)[0].numpy()
                pp = torch.softmax(pl, 1)[0].numpy()
        finally:
            torch.set_num_threads(prev)
        return {"kits": {k: float(pk[i]) for i, k in enumerate(KITS)}, "none": float(pk[len(KITS)]),
                "pose": {c: float(pp[i]) for i, c in enumerate(POSES)}}


def weights_path() -> Path | None:
    for p in (os.environ.get("RC_KITNET_WEIGHTS", "").strip(),
              str(Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights") / "perception" / "kitnet.pt")):
        if p and Path(p).is_file():
            return Path(p)
    return None


_CACHE: dict = {}


def load() -> KitNet | None:
    """The KitNet singleton, or None when weights are missing or torch fails (callers then keep the old path)."""
    if "net" not in _CACHE:
        p = weights_path()
        try:
            _CACHE["net"] = KitNet(p) if p is not None else None
        except Exception:  # noqa: BLE001  never break perception over the optional model
            _CACHE["net"] = None
    return _CACHE["net"]


def best_of_shape(probs: dict, shape: str) -> tuple[str, float]:
    """Most likely kit among one shape and its probability renormalised within that shape (and overall)."""
    ks = {k: v for k, v in probs["kits"].items() if SHAPE[k] == shape}
    k = max(ks, key=ks.get)
    return k, ks[k]


# ----------------------------------------------------------------------------------------------- labels
def pose_label(shape: str, R: np.ndarray) -> str:
    """Pose class from a body rotation (bolt body +x = tip -> head; nut / washer body +z = axis)."""
    R = np.asarray(R, float).reshape(3, 3)
    if shape == "bolt":
        az = float(R[2, 0])
        if abs(az) < math.sin(math.radians(20)):
            return "lying"
        if abs(az) > math.cos(math.radians(12)):
            return "standing"        # on its head, or head up in a bore
        return "leaning"
    z = abs(float(R[2, 2]))
    if z > math.cos(math.radians(25)):
        return "flat"
    if z < math.sin(math.radians(25)):
        return "on_edge"
    return "leaning"


def quat_wxyz_to_mat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
