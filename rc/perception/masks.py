"""Small mask / colour utilities shared by the backends, grounding, paint and bench."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Instance:
    """One segmented object instance in one image."""
    mask: np.ndarray                    # HxW bool
    score: float = 1.0
    labels: set[str] = field(default_factory=set)   # prompts that produced it
    name: str = ""                      # GT name when known
    _lab: np.ndarray | None = None

    @property
    def area(self) -> int:
        return int(self.mask.sum())

    def centroid(self) -> np.ndarray:
        return centroid(self.mask)

    def lab(self, image: np.ndarray) -> np.ndarray:
        if self._lab is None:
            self._lab = mean_lab(image, self.mask)
        return self._lab


# ----------------------------------------------------------------------------- geometry
REF_W = 640.0     # pixel-unit knobs in the cfg are given for 640x480 (the envelope size)


def px_scale(hw) -> float:
    """Linear scale of an image relative to 640 px width (areas scale with its square)."""
    return float(hw[1]) / REF_W

def empty_like(img: np.ndarray) -> np.ndarray:
    return np.zeros(img.shape[:2], dtype=bool)


def centroid(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.array([np.nan, np.nan])
    return np.array([xs.mean(), ys.mean()])


def bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def iou(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.0
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def overlap_frac(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of a covered by b."""
    s = a.sum()
    return float(np.logical_and(a, b).sum() / s) if s else 0.0


def _disk(r: int) -> np.ndarray:
    r = max(int(r), 0)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def dilate(mask: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return mask.copy()
    if r > 4:   # large radii: distance transform is O(N) instead of O(N r^2)
        if not mask.any():
            return np.zeros_like(mask, dtype=bool)
        return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3) <= r
    return cv2.dilate(mask.astype(np.uint8), _disk(r)).astype(bool)


def erode(mask: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return mask.copy()
    if r > 4:
        return cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3) > r
    return cv2.erode(mask.astype(np.uint8), _disk(r)).astype(bool)


def morph(mask: np.ndarray, r: int) -> np.ndarray:
    """r > 0 dilates, r < 0 erodes."""
    return dilate(mask, r) if r > 0 else erode(mask, -r) if r < 0 else mask.copy()


def outline(mask: np.ndarray, px: int) -> np.ndarray:
    """Ring of width px just outside the mask."""
    if not mask.any() or px <= 0:
        return np.zeros_like(mask, dtype=bool)
    return dilate(mask, px) & ~mask


def warp_affine(arr: np.ndarray, M: np.ndarray, nearest: bool) -> np.ndarray:
    h, w = arr.shape[:2]
    if arr.dtype == bool:
        out = cv2.warpAffine(arr.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        return out.astype(bool)
    return cv2.warpAffine(arr, M, (w, h), flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def shift(arr: np.ndarray, dx: float, dy: float) -> np.ndarray:
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return warp_affine(arr, M, nearest=True)


def bottom_center(mask: np.ndarray) -> np.ndarray:
    """(x, y) of the lowest part of a silhouette (image y grows downwards)."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.array([np.nan, np.nan])
    ymax = ys.max()
    band = ys >= ymax - max(2, int(0.1 * (ymax - ys.min() + 1)))
    return np.array([xs[band].mean(), float(ymax)])


def top_center(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.array([np.nan, np.nan])
    ymin = ys.min()
    band = ys <= ymin + max(2, int(0.1 * (ys.max() - ymin + 1)))
    return np.array([xs[band].mean(), float(ymin)])


def components(mask: np.ndarray, min_px: int = 1) -> list[np.ndarray]:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_px:
            out.append(lab == i)
    return out


def keep_components_touching(mask: np.ndarray, region: np.ndarray, min_px: int) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, dtype=bool)
    hit = np.unique(lab[region & mask])
    keep = np.zeros(n, dtype=bool)
    for i in hit:
        if i > 0 and stats[i, cv2.CC_STAT_AREA] >= min_px:
            keep[i] = True
    return keep[lab]


def resize_mask(mask: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    if mask.shape[:2] == tuple(hw):
        return mask
    return cv2.resize(mask.astype(np.uint8), (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


def resize_img(img: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    if img.shape[:2] == tuple(hw):
        return img
    return cv2.resize(img, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR)


# ----------------------------------------------------------------------------- colour
def to_lab(img: np.ndarray) -> np.ndarray:
    """RGB uint8 -> Lab float32 with L in 0..100, a/b roughly -128..127."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    return lab


def mean_lab(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = erode(mask, 2) if mask.sum() > 200 else mask
    if not m.any():
        m = mask
    if not m.any():
        return np.array([np.nan, np.nan, np.nan], dtype=np.float32)
    px = img[m].reshape(-1, 1, 3)
    lab = to_lab(px).reshape(-1, 3)
    return np.median(lab, axis=0)


def lab_distance(a: np.ndarray, b: np.ndarray, l_weight: float = 0.5) -> float:
    d = np.asarray(a, float) - np.asarray(b, float)
    return float(np.sqrt((l_weight * d[0]) ** 2 + d[1] ** 2 + d[2] ** 2))


# OpenCV hue (0..180) bins for colour words; pink = magenta-ish hues, light reds stay "red".
_HUE_BINS = ((0, 9, "red"), (9, 19, "orange"), (19, 34, "yellow"), (34, 85, "green"), (85, 131, "blue"),
             (131, 150, "purple"), (150, 168, "pink"), (168, 181, "red"))
_HUE_LUT = np.empty(181, dtype=object)
for _a, _b, _n in _HUE_BINS:
    _HUE_LUT[_a:_b] = _n
_NAMES = ("red", "orange", "yellow", "green", "blue", "purple", "pink")


def color_name_pixels(rgb_pixels: np.ndarray) -> str:
    """Colour word for a set of RGB pixels (N x 3 uint8) by hue voting over chromatic pixels."""
    px = np.asarray(rgb_pixels, np.uint8).reshape(-1, 1, 3)
    if len(px) == 0:
        return ""
    hsv = cv2.cvtColor(px, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.int32)
    chrom = (hsv[:, 1] >= 60) & (hsv[:, 2] >= 40)
    if chrom.mean() >= 0.25:
        votes = _HUE_LUT[np.clip(hsv[chrom, 0], 0, 180)]
        names, counts = np.unique(votes.astype(str), return_counts=True)
        return str(names[np.argmax(counts)])
    return "white" if np.median(hsv[:, 2]) > 100 else "black"


def color_name_mask(img: np.ndarray, mask: np.ndarray) -> str:
    m = erode(mask, 1) if mask.sum() > 60 else mask
    if not m.any():
        m = mask
    return color_name_pixels(img[m]) if m.any() else ""


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    l = np.array([[[lab[0] * 255.0 / 100.0, lab[1] + 128.0, lab[2] + 128.0]]], np.float32)
    return cv2.cvtColor(np.clip(l, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)[0, 0]


def color_name(lab: np.ndarray) -> str:
    """Colour word for a (median) Lab colour."""
    if lab is None or np.any(np.isnan(lab)):
        return ""
    return color_name_pixels(lab_to_rgb(np.asarray(lab, np.float32))[None])


def nms_instances(insts: list[Instance], iou_thr: float) -> list[Instance]:
    """Merge duplicate instances (mask IoU > thr): keep the highest score, union the labels."""
    order = sorted(insts, key=lambda i: -i.score)
    kept: list[Instance] = []
    for ins in order:
        dup = None
        for k in kept:
            if iou(ins.mask, k.mask) > iou_thr:
                dup = k
                break
        if dup is None:
            kept.append(Instance(ins.mask, ins.score, set(ins.labels), ins.name))
        else:
            dup.labels |= ins.labels
            if not dup.name:
                dup.name = ins.name
    return kept


def boundary_distance(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """Symmetric boundary distance (mean, 95th pct) in px between two masks."""
    if not pred.any() or not gt.any():
        return float("nan"), float("nan")

    def edge(m):
        return m & ~erode(m, 1)

    ep, eg = edge(pred), edge(gt)
    dt_g = cv2.distanceTransform((~eg).astype(np.uint8), cv2.DIST_L2, 3)
    dt_p = cv2.distanceTransform((~ep).astype(np.uint8), cv2.DIST_L2, 3)
    d = np.concatenate([dt_g[ep], dt_p[eg]])
    return float(d.mean()), float(np.percentile(d, 95))
