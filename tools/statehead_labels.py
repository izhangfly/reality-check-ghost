"""Engine-truth labels for the part-state head (statehead): per part, per camera view, a context crop plus
projected 2D keypoints and the part's state class.

Shared by tools/gen_statehead_data.py (Modal renders) and tools/train_statehead.py (offline gate).

Label schema (one JSON row per crop):
  kit        engine part id (bolt_m16x50, nut_m30, washer_m33, ...)          -> kit class (KITS order)
  shape      bolt | nut | washer
  cls        bolt:   lying | standing | leaning | head_up
             nut / washer: flat | on_edge | tilted
  head_uv / tip_uv   bolt head centre (body x = head_local_x = +L/2) and shank tip (body x = tip_x = -(L+hh)/2),
                     crop pixels. Defined from engine geometry directly: NOT the det_real_v3 / team-label kp1 / kp2
                     convention (those sit 0.5 hh / 0.25 hh toward the tip), so never mix these with YOLO keypoints
  ctr_uv             part body origin (nut / washer centre; bolt mid-body), crop pixels
  ax_uv              nut / washer: body origin + 0.5 * across_flats (nut) / 0.5 * outer_diameter (washer) along the
                     part's axis (body z): the 2D direction of the axis (sign-free); bolt: unused (= ctr)
  *_vis              2 = on the part's (dilated) mask, 1 = in frame but hidden, 0 = outside the image / behind
  box                visible-mask bbox in image pixels (x0, y0, x1, y1)
  crop               (s, ox, oy): crop_uv = (image_uv - (ox, oy)) * s ; crop is CROP x CROP

Class thresholds (engine geometry; the teacher's fastener_state.classify uses the same 20 / 10 deg bolt bands):
  bolt az = z of body +x (tip -> head):  |az| < sin 20 -> lying; az < -cos 10 -> standing (head down, on its head);
                                         az > +sin 20 -> head_up (seated in a bore, or held); else leaning (head
                                         down, 20-80 deg off the table plane: leaning on the block / on a part)
  nut / washer |z of body z|: > cos 25 -> flat; < sin 25 -> on_edge; else tilted
"""
from __future__ import annotations

import math

import numpy as np

CROP = 192                     # stored context crop (train-time crops of ~1.3x the box are cut out of it)
CTX = 2.0                      # context crop side = CTX * max(box w, box h) + PAD
PAD = 16
MIN_SIDE = 40
KITS = ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30",
        "nut_m36", "washer_m12", "washer_m16", "washer_m20", "washer_m33")
BOLT_CLS = ("lying", "standing", "leaning", "head_up")
FLAT_CLS = ("flat", "on_edge", "tilted")


def bolt_class(R: np.ndarray) -> str:
    az = float(R[2, 0])
    if abs(az) < math.sin(math.radians(20)):
        return "lying"
    if az < -math.cos(math.radians(10)):
        return "standing"
    if az > math.sin(math.radians(20)):
        return "head_up"
    return "leaning"


def flat_class(R: np.ndarray) -> str:
    nz = abs(float(R[2, 2]))
    if nz > math.cos(math.radians(25)):
        return "flat"
    if nz < math.sin(math.radians(25)):
        return "on_edge"
    return "tilted"


def part_truth(e, name: str) -> dict | None:
    """World keypoints + class of one engine part (e = TabletopEnv)."""
    tp = e._parts.get(name)
    if tp is None:
        return None
    part = tp.part
    pos, R = e.part_pose(name)
    pos = np.asarray(pos, float)
    R = np.asarray(R, float).reshape(3, 3)
    if part.shape == "bolt":
        head = pos + float(part.head_local_x) * R[:, 0]
        tip = pos + float(part.tip_x) * R[:, 0]
        ax = pos.copy()
        cls = bolt_class(R)
    else:
        r = 0.5 * (part.across_flats if part.shape == "nut" else part.outer_diameter)
        head = tip = pos.copy()
        ax = pos + r * R[:, 2]
        cls = flat_class(R)
    return {"kit": part.part_id, "shape": part.shape, "pos": pos, "R": R, "head": head, "tip": tip, "ax": ax,
            "cls": cls}


def crop_affine(box: tuple[float, float, float, float]) -> tuple[float, float, float]:
    """(s, ox, oy) of the square context crop around a box."""
    x0, y0, x1, y1 = box
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    side = max(MIN_SIDE, CTX * max(x1 - x0, y1 - y0) + PAD)
    s = CROP / side
    return s, cx - 0.5 * side, cy - 0.5 * side


def cut(img: np.ndarray, aff: tuple[float, float, float], size: int = CROP) -> np.ndarray:
    import cv2
    s, ox, oy = aff
    M = np.array([[s, 0, -ox * s], [0, s, -oy * s]], np.float32)
    return cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(0, 0, 0))


def view_rows(cell, masks: dict, images: dict, cams=("left", "right", "wrist"), min_px: int = 25,
              held: set | None = None) -> list[tuple[dict, np.ndarray]]:
    """(label row, crop) for every visible part in every view of the current frame."""
    import cv2
    e = cell.env
    out = []
    for cam in cams:
        img = np.asarray(images[cam])
        h, w = img.shape[:2]
        cm = masks[cam]
        camd = cell._camera(cam)
        for name in e.part_body:
            mk = cm.get(name)
            if mk is None:
                continue
            ys, xs = np.nonzero(mk)
            if len(xs) < min_px:
                continue
            t = part_truth(e, name)
            if t is None:
                continue
            box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
            aff = crop_affine(box)
            pts = np.stack([t["head"], t["tip"], t["pos"], t["ax"]])
            uv, front = cell.project(cam, pts)
            dil = cv2.dilate(mk.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            vis = []
            for (u, v), f in zip(uv, front):
                if not f or not (0 <= u < w and 0 <= v < h):
                    vis.append(0)
                else:
                    vis.append(2 if dil[int(v), int(u)] else 1)
            s, ox, oy = aff
            cuv = (uv - np.array([ox, oy])) * s
            row = {"cam": cam, "part": name, "kit": t["kit"], "shape": t["shape"], "cls": t["cls"],
                   "held": bool(held and name in held), "px": int(len(xs)), "box": [round(b, 1) for b in box],
                   "crop": [round(s, 6), round(ox, 3), round(oy, 3)],
                   "head_uv": [round(float(x), 2) for x in cuv[0]], "tip_uv": [round(float(x), 2) for x in cuv[1]],
                   "ctr_uv": [round(float(x), 2) for x in cuv[2]], "ax_uv": [round(float(x), 2) for x in cuv[3]],
                   "head_vis": vis[0], "tip_vis": vis[1], "ctr_vis": vis[2], "ax_vis": vis[3],
                   "img_wh": [w, h]}
            out.append((row, cut(img, aff)))
    return out


def frame_truth(cell, cams=("left", "right", "wrist")) -> dict:
    """Cameras (K, T_world_cam) and every active part's world keypoints: for the offline multi-view gate."""
    e = cell.env
    cams_out = {}
    for cam in cams:
        c = cell._camera(cam)
        cams_out[cam] = {"K": np.asarray(c["K"]).round(5).tolist(), "T": np.asarray(c["T_world_cam"]).round(6).tolist(),
                         "w": c["w"], "h": c["h"]}
    parts = {}
    for name in e.part_body:
        t = part_truth(e, name)
        if t is None or t["pos"][2] < -0.1:
            continue
        parts[name] = {"kit": t["kit"], "shape": t["shape"], "cls": t["cls"],
                       "head": t["head"].round(5).tolist(), "tip": t["tip"].round(5).tolist(),
                       "pos": t["pos"].round(5).tolist(), "axis": (t["R"][:, 0] if t["shape"] == "bolt"
                                                                    else t["R"][:, 2]).round(5).tolist()}
    return {"cams": cams_out, "parts": parts}
