"""PAINT: the single function that turns raw views + a Grounding into GHOST views.

Used verbatim for training data and at inference. Layer order (bottom to top):
  dimmed + desaturated background -> destination (original) -> ghost (goal pixels, alpha) ->
  target (original) -> robot (original) -> outlines: destination yellow, ghost magenta, target cyan.
Wrist (cfg["paint_passthrough"]) is returned raw unless cfg["paint_wrist"]. Pure numpy/cv2, deterministic.
"""
from __future__ import annotations

import numpy as np

from rc.common.types import Grounding

from .config import merge_cfg
from .masks import outline, resize_img, resize_mask


def _get(d: dict, cam: str, hw) -> np.ndarray:
    m = d.get(cam) if d else None
    if m is None:
        return np.zeros(hw, bool)
    m = np.asarray(m, bool)
    return resize_mask(m, hw)


def paint_one(img: np.ndarray, g: Grounding, cam: str, cfg: dict) -> np.ndarray:
    img = np.asarray(img)
    hw = img.shape[:2]
    tgt = _get(g.target, cam, hw)
    dst = _get(g.destination, cam, hw)
    rob = _get(g.robot, cam, hw)
    gho = _get(g.ghost_mask, cam, hw)

    f = img.astype(np.float32)
    gray = f @ np.array([0.299, 0.587, 0.114], np.float32)
    k = float(cfg["bg_desaturate"])
    bg = (f * (1.0 - k) + gray[..., None] * k) * float(cfg["bg_brightness"])
    out = bg
    out[dst] = f[dst]
    if gho.any():
        grgb = g.ghost_rgb.get(cam) if g.ghost_rgb else None
        if grgb is None:
            grgb = np.zeros_like(img)
        grgb = resize_img(np.asarray(grgb, np.uint8), hw).astype(np.float32)
        a = float(cfg["ghost_alpha"])
        gm = gho & ~tgt & ~rob
        out[gm] = (1.0 - a) * out[gm] + a * grgb[gm]
    out[tgt] = f[tgt]
    out[rob] = f[rob]
    px = int(cfg["outline_px"])
    for m, col in ((dst, cfg["destination_color"]), (gho, cfg["ghost_color"]), (tgt, cfg["target_color"])):
        if m.any():
            ring = outline(m, px) & ~rob
            out[ring] = np.asarray(col, np.float32)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def paint(images: dict[str, np.ndarray], grounding: Grounding, cfg: dict | None = None) -> dict[str, np.ndarray]:
    """Return NEW painted images for every camera in `images` (passthrough cams copied raw)."""
    cfg = merge_cfg(cfg) if cfg is None or "bg_brightness" not in cfg else cfg
    passthrough = set(cfg.get("paint_passthrough", ("wrist",)))
    if cfg.get("paint_wrist"):
        passthrough.discard("wrist")
    out = {}
    for cam, img in images.items():
        if cam in passthrough:
            out[cam] = np.array(img, copy=True)
        else:
            out[cam] = paint_one(img, grounding, cam, cfg)
    return out
