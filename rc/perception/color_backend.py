"""Colour backend: HSV colour thresholds + connected components. CPU-cheap, no weights.

"object" = blobs that differ from the dominant table colour; "<colour> <noun>" = blobs of that hue
(the noun only orders candidates: plates/bins/boxes prefer large blobs, cups/cubes/cans small ones);
robot prompts = low-saturation non-table blobs. Fallback for when SAM 3 is unavailable.
"""
from __future__ import annotations

import cv2
import numpy as np

from rc.common.types import Privileged

from .backends import is_robot_prompt
from .masks import Instance, components, dilate, to_lab
from .parse import _scan_np

# OpenCV HSV: H in 0..180
HUE = {
    "red": [(0, 8), (170, 180)], "orange": [(8, 20)], "yellow": [(20, 35)], "green": [(35, 85)],
    "blue": [(95, 130)], "purple": [(130, 150)], "pink": [(150, 170)],
}
LARGE_NOUNS = {"plate", "bin", "cereal box", "bowl", "coaster", "bread"}


def table_lab(img: np.ndarray) -> np.ndarray:
    """Dominant colour (mode of a coarse Lab histogram over the central region)."""
    h, w = img.shape[:2]
    c = img[h // 6: 5 * h // 6, w // 6: 5 * w // 6]
    lab = to_lab(c).reshape(-1, 3)
    q = np.floor((lab + [0, 128, 128]) / [8, 8, 8]).astype(int)
    key = q[:, 0] * 10000 + q[:, 1] * 100 + q[:, 2]
    vals, counts = np.unique(key, return_counts=True)
    best = vals[np.argmax(counts)]
    return np.median(lab[key == best], axis=0)


class ColorBackend:
    name = "color"

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def _foreground(self, img: np.ndarray) -> np.ndarray:
        lab = to_lab(cv2.GaussianBlur(img, (3, 3), 0))
        t = table_lab(img)
        d = np.sqrt(((lab - t) * [0.5, 1, 1]) ** 2).sum(-1)
        table = d < 14
        # table region = big component of near-table colour; foreground = non-table inside its hull
        comps = components(table, min_px=int(0.02 * table.size))
        if comps:
            big = max(comps, key=lambda m: m.sum())
            cnts, _ = cv2.findContours(big.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hull = np.zeros(table.shape, np.uint8)
            cv2.fillPoly(hull, [cv2.convexHull(np.concatenate(cnts))], 1)
            region = dilate(hull.astype(bool), 25)
        else:
            region = np.ones(table.shape, bool)
        return ~table & region

    def _hsv_mask(self, hsv: np.ndarray, color: str) -> np.ndarray:
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        if color == "white":
            return (s < 45) & (v > 185)
        if color == "black":
            return v < 55
        m = np.zeros(h.shape, bool)
        for lo, hi in HUE.get(color, []):
            m |= (h >= lo) & (h < hi)
        smin = 60 if color in ("pink", "orange", "yellow") else 90
        return m & (s >= smin) & (v >= 50)

    def segment(self, images: dict[str, np.ndarray], prompts: list[str],
                privileged: Privileged | None = None) -> dict[str, dict[str, list[Instance]]]:
        out = {}
        min_px0 = float(self.cfg.get("min_instance_px", 30))
        max_frac = float(self.cfg.get("max_instance_frac", 0.3))
        obj_prompt = self.cfg.get("sam3_object_prompt", "object")
        for key, img in images.items():
            min_px = max(6, int(min_px0 * (img.shape[1] / 640.0) ** 2))
            fg = self._foreground(img)
            fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            res = {}
            for p in prompts:
                if is_robot_prompt(p):
                    cand = fg & (hsv[..., 1] < 60)
                    noun_large = True
                elif p.strip().lower() == obj_prompt:
                    cand = fg
                    noun_large = None
                else:
                    ph = _scan_np(p.lower().split())
                    cand = fg & self._hsv_mask(hsv, ph.color) if ph.color else fg
                    noun_large = ph.noun in LARGE_NOUNS if ph.noun else None
                cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
                comps = [c for c in components(cand, min_px) if c.sum() <= max_frac * c.size]
                if is_robot_prompt(p):
                    comps = [c for c in comps if c.sum() >= 4 * min_px]
                    if comps:
                        u = np.zeros(img.shape[:2], bool)
                        for c in comps:
                            u |= c
                        comps = [u]
                insts = []
                areas = np.array([c.sum() for c in comps], float)
                for c, a in zip(comps, areas):
                    rel = a / areas.max() if len(areas) else 1.0
                    if noun_large is None:
                        score = 0.6
                    else:
                        score = 0.4 + 0.5 * (rel if noun_large else 1.0 - 0.5 * rel)
                    insts.append(Instance(c, float(score), {p}))
                insts.sort(key=lambda i: -i.score)
                res[p] = insts
            out[key] = res
        return out
