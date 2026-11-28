"""Wrist-camera re-look for the grasp skills (owned by skills, not perception).

The side cameras place a lying M16 bolt to only ~2.5 cm along its axis, which is enough to close the fingers past
the end of it. Before descending, the skills move the palm to a "look pose" from which the target sits in the clean
upper half of the wrist image (the finger pads fill the bottom ~40%), segment the part against the dark table, and
back-project its pixels onto the table-parallel plane through the part. The wrist camera is rigid in the palm frame,
so its pose comes straight from proprio `ee_pos`/`ee_quat` (measured in the pack engine: constant to 1e-5).

Pure NumPy + OpenCV; no learned weights. Every function returns None when it is not confident, and the caller then
keeps the side-camera estimate.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

# Wrist camera in the palm (ee) frame: columns are camera axes (MuJoCo: x right, y up, looks along -z).
CAM_R_EE = np.array([[0.0, -0.92388, -0.38268],
                     [-1.0, 0.0, 0.0],
                     [0.0, 0.38268, -0.92388]], dtype=np.float64)
CAM_T_EE = np.array([-0.1103, 0.0140, -0.0665], dtype=np.float64)
FOCAL = 345.777          # 640x360, fovy 55 deg
CX, CY = 320.0, 180.0
IMG_W, IMG_H = 640, 360
PAD_FREE_V = 192         # rows below this can contain the finger pads (any opening)
LOOK_PIXEL = (320.0, 118.0)


def cam_pose(ee_pos: np.ndarray, ee_rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    R = np.asarray(ee_rot, float) @ CAM_R_EE
    t = np.asarray(ee_pos, float) + np.asarray(ee_rot, float) @ CAM_T_EE
    return R, t


def project(pts: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    pc = (np.atleast_2d(pts) - t) @ R
    z = np.maximum(-pc[:, 2], 1e-6)
    return np.stack([CX + FOCAL * pc[:, 0] / z, CY - FOCAL * pc[:, 1] / z], 1)


def backproject(uv: np.ndarray, R: np.ndarray, t: np.ndarray, z_plane: float) -> np.ndarray:
    uv = np.atleast_2d(np.asarray(uv, float))
    d_cam = np.stack([(uv[:, 0] - CX) / FOCAL, -(uv[:, 1] - CY) / FOCAL, -np.ones(len(uv))], 1)
    d = d_cam @ R.T
    s = (z_plane - t[2]) / np.where(np.abs(d[:, 2]) < 1e-9, -1e-9, d[:, 2])
    return t + s[:, None] * d


def look_palm_xy(target_xy: np.ndarray, palm_z: float, palm_rot: np.ndarray, z_plane: float,
                 pixel: tuple[float, float] = LOOK_PIXEL) -> np.ndarray:
    """Palm xy (at height palm_z, orientation palm_rot) from which world point (target_xy, z_plane) images at `pixel`."""
    R, t = cam_pose(np.array([0.0, 0.0, palm_z]), palm_rot)
    hit = backproject(np.array([pixel]), R, t, z_plane)[0]
    return np.asarray(target_xy, float)[:2] - hit[:2]


def foreground_mask(img: np.ndarray) -> np.ndarray:
    """Parts (white/grey/gold/silver) against the dark blue table; robot shadow and table excluded."""
    f = img.astype(np.int16)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    v = np.maximum(np.maximum(r, g), b)
    warm = (r - b) > -14
    m = ((warm & (v > 72)) | (v > 185)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return m


def _blobs(img: np.ndarray, R: np.ndarray, t: np.ndarray, expect_xy: np.ndarray, z_plane: float,
           search_r: float, exclude_poly_xy: list[np.ndarray] | None = None) -> list[dict[str, Any]]:
    m = foreground_mask(img)
    m[PAD_FREE_V:, :] = 0
    # restrict to a disc of radius search_r around the expectation on the plane
    ring = np.array([[expect_xy[0] + search_r * math.cos(a), expect_xy[1] + search_r * math.sin(a), z_plane]
                     for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)])
    uv_ring = project(ring, R, t).astype(np.int32)
    roi = np.zeros_like(m)
    cv2.fillPoly(roi, [uv_ring.reshape(-1, 1, 2)], 1)
    for poly in exclude_poly_xy or []:
        uv = project(np.column_stack([poly, np.full(len(poly), z_plane)]), R, t).astype(np.int32)
        cv2.fillPoly(roi, [uv.reshape(-1, 1, 2)], 0)
    m &= roi
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 25:
            continue
        vs, us = np.nonzero(lab == i)
        touches = (vs.max() >= PAD_FREE_V - 1) or vs.min() <= 0 or us.min() <= 0 or us.max() >= IMG_W - 1
        w = backproject(np.column_stack([us, vs]).astype(float), R, t, z_plane)[:, :2]
        out.append({"world": w, "uv": np.column_stack([us, vs]), "area": int(stats[i, cv2.CC_STAT_AREA]),
                    "touches_edge": bool(touches), "centroid": w.mean(0)})
    out.sort(key=lambda b: float(np.linalg.norm(b["centroid"] - expect_xy)))
    return out


def _merge_near(blobs: list[dict[str, Any]], seed: dict[str, Any], gap: float) -> dict[str, Any]:
    """A bolt's head and shank can split under a specular highlight: merge blobs within `gap` of the seed blob."""
    pts = [seed["world"]]
    for b in blobs:
        if b is seed:
            continue
        d = np.min(np.linalg.norm(b["world"][::4, None, :] - seed["world"][None, ::4, :], axis=2))
        if d < gap:
            pts.append(b["world"])
    return {**seed, "world": np.concatenate(pts, 0)}


def locate_lying_bolt(img: np.ndarray, ee_pos: np.ndarray, ee_rot: np.ndarray, expect_xy: np.ndarray,
                      z_plane: float, length: float, head_af: float, shank_d: float,
                      search_r: float = 0.06, exclude_poly_xy=None) -> dict[str, Any] | None:
    """Return {"center_xy", "axis_xy" (unit, tip->head), "head_xy", "length"} for a lying bolt, or None."""
    R, t = cam_pose(ee_pos, ee_rot)
    blobs = _blobs(img, R, t, np.asarray(expect_xy, float)[:2], z_plane, search_r, exclude_poly_xy)
    for b in blobs[:3]:
        if b["touches_edge"]:
            continue
        b = _merge_near(blobs, b, 0.006)
        w = b["world"]
        c = w.mean(0)
        cov = np.cov((w - c).T)
        evals, evecs = np.linalg.eigh(cov)
        ax = evecs[:, 1]
        s = (w - c) @ ax
        n_perp = np.array([-ax[1], ax[0]])
        q = (w - c) @ n_perp
        s0, s1 = float(np.percentile(s, 1)), float(np.percentile(s, 99))
        L = s1 - s0
        if not (0.6 * length <= L <= 1.35 * length):
            continue
        # width at each end (12 mm band): the head end is wider
        band = min(0.012, 0.25 * L)
        def width(sel):
            if sel.sum() < 5:
                return 0.0
            return float(np.percentile(q[sel], 95) - np.percentile(q[sel], 5))
        w_lo, w_hi = width(s < s0 + band), width(s > s1 - band)
        w_mid = width(np.abs(s - 0.5 * (s0 + s1)) < band)
        if max(w_lo, w_hi) < 1e-3:
            continue
        if abs(w_hi - w_lo) < 0.15 * shank_d:
            head_conf = 0.3
        else:
            head_conf = 0.9
        if w_lo > w_hi:
            ax, s0, s1 = -ax, -s1, -s0
        head_xy = c + s1 * ax
        center_xy = head_xy - 0.5 * length * ax
        return {"center_xy": center_xy, "axis_xy": ax, "head_xy": head_xy, "length": L, "head_conf": head_conf,
                "w_mid": w_mid, "w_ends": (w_lo, w_hi), "n": int(len(w))}
    return None


def locate_round_part(img: np.ndarray, ee_pos: np.ndarray, ee_rot: np.ndarray, expect_xy: np.ndarray,
                      z_plane: float, outer_d: float, search_r: float = 0.06, hex_part: bool = False,
                      exclude_poly_xy=None) -> dict[str, Any] | None:
    """Flat nut / washer: {"center_xy", "diam", "yaw60" (hex corner direction mod 60 deg, nuts only)} or None."""
    R, t = cam_pose(ee_pos, ee_rot)
    blobs = _blobs(img, R, t, np.asarray(expect_xy, float)[:2], z_plane, search_r, exclude_poly_xy)
    for b in blobs[:3]:
        if b["touches_edge"]:
            continue
        b = _merge_near(blobs, b, 0.004)
        w = b["world"]
        # fill the hole: use the convex hull of the blob in world coordinates
        hull = cv2.convexHull((w * 1e4).astype(np.float32)).reshape(-1, 2) / 1e4
        if len(hull) < 5:
            continue
        mm = cv2.moments((hull * 1e4).astype(np.float32))
        if mm["m00"] <= 0:
            continue
        c = np.array([mm["m10"] / mm["m00"], mm["m01"] / mm["m00"]]) / 1e4
        area = mm["m00"] / 1e8
        diam = 2.0 * math.sqrt(area / math.pi)
        if not (0.6 * outer_d <= diam <= 1.4 * outer_d):
            continue
        out = {"center_xy": c, "diam": diam, "n": int(len(w))}
        if hex_part:
            # dense boundary resampling, then the 6th angular harmonic of the radius gives the corner direction
            pts = []
            for i in range(len(hull)):
                a, bb = hull[i], hull[(i + 1) % len(hull)]
                k = max(2, int(np.linalg.norm(bb - a) / 0.0005))
                pts.append(a + np.linspace(0, 1, k, endpoint=False)[:, None] * (bb - a))
            pts = np.concatenate(pts, 0) - c
            ang = np.arctan2(pts[:, 1], pts[:, 0])
            rad = np.linalg.norm(pts, axis=1)
            z6 = np.sum((rad - rad.mean()) * np.exp(6j * ang))
            out["yaw60"] = float(np.angle(z6) / 6.0)   # direction of a corner, defined mod 60 deg
            out["hex_strength"] = float(abs(z6) / max(1, len(pts)) / max(rad.mean(), 1e-6))
        return out
    return None
