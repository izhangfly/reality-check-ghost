# Vendored from rc/perception/sam3_washer.py by tools/build_teacher_submission.py --sync. Do not edit here.
"""Optional, detector-conditioned SAM 3 centre measurement for a flat washer."""
from __future__ import annotations

import math
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

MAX_DISAGREEMENT_M = 0.012
MASK_WEIGHT = 0.5


class WasherSegmenter:
    def __init__(self, model, processor, device, dtype):
        self.model = model
        self.processor = processor
        self.device = device
        self.dtype = dtype
        self._warmed = False

    def warmup(self) -> None:
        """Exercise the boxed forward and post-processing before the first action."""
        if not self._warmed:
            self(np.full((64, 64, 3), 127, dtype=np.uint8), (16.0, 16.0, 48.0, 48.0))
            self._warmed = True

    def __call__(self, rgb, bbox_xyxy):
        """Return (mask, score) pairs in crop pixel coordinates for the positive box prompt."""
        import torch

        inputs = self.processor(images=rgb, input_boxes=[[list(bbox_xyxy)]],
                                input_boxes_labels=[[1]], return_tensors="pt")
        inputs.pop("original_sizes", None)
        inputs = {key: val.to(device=self.device, dtype=self.dtype) if val.is_floating_point()
                  else val.to(device=self.device) for key, val in inputs.items()}
        with torch.inference_mode():
            out = self.model(**inputs)
            result = self.processor.post_process_instance_segmentation(
                out, threshold=0.3, mask_threshold=0.5, target_sizes=[rgb.shape[:2]])[0]
            return list(zip(result["masks"].bool().cpu().numpy(), result["scores"].float().cpu().numpy()))


@lru_cache(maxsize=1)
def load_washer_segmenter(model_dir: Path, device: str = "auto") -> WasherSegmenter:
    """Load SAM 3 from an explicit local directory, once per process."""
    path = Path(model_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"SAM 3 directory missing: {path}")
    import torch
    from transformers import Sam3Model, Sam3Processor

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    processor = Sam3Processor.from_pretrained(str(path), local_files_only=True)
    model = Sam3Model.from_pretrained(str(path), dtype=dtype, local_files_only=True).to(device).eval()
    return WasherSegmenter(model, processor, device, dtype)


def _mask_measurement(mask, bbox, origin, camera, top_z):
    import cv2

    if not mask.any() or mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        return None
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    contour = contours[0]
    area = cv2.contourArea(contour)
    if len(contour) < 12 or (len(contours) > 1 and cv2.contourArea(contours[1]) > 0.18 * area):
        return None

    x0, y0, x1, y1 = bbox
    x, y, width, height = cv2.boundingRect(contour)
    inter = max(0.0, min(x1, x + width) - max(x0, x)) * max(0.0, min(y1, y + height) - max(y0, y))
    box_area = (x1 - x0) * (y1 - y0)
    overlap = inter / (box_area + width * height - inter)
    if overlap < 0.55 or not 0.32 <= area / (width * height) <= 0.90:
        return None

    # A circle in the washer plane is foreshortened by the wrist camera. Fit the
    # outer rim after unprojecting its contour, keeping the central hole out of the fit.
    uv = contour[:, 0, :] + origin
    uv = uv[::max(1, len(uv) // 96)]
    points = [camera.intersect_z(float(u), float(v), top_z) for u, v in uv]
    if any(p is None for p in points):
        return None
    xy = np.asarray(points)[:, :2]
    if not np.isfinite(xy).all():
        return None
    mean = xy.mean(axis=0)
    centered = xy - mean
    squared = np.einsum("ij,ij->i", centered, centered)
    coeff, _, rank, _ = np.linalg.lstsq(np.column_stack((2 * centered, np.ones(len(xy)))), squared, rcond=None)
    if rank < 3:
        return None
    center = mean + coeff[:2]
    radii = np.linalg.norm(xy - center, axis=1)
    radius = float(np.median(radii))
    if radius <= 0 or np.quantile(np.abs(radii - radius), 0.9) > 0.20 * radius:
        return None
    return center, float(overlap), radius


def refine_washer_xy(image_rgb, bbox_xyxy, camera, top_z, detector_xy, segmenter):
    """Return (XY in world metres, telemetry) for an already associated washer detection.

    The classical detector position includes its calibrated keypoint bias. The mask measures
    an independent XY on the washer top plane. Rejected measurements return the classical XY.
    """
    detector_xy = np.asarray(detector_xy, dtype=float)
    detail = {"detector_xy": detector_xy.tolist(), "reason": "invalid_box"}
    h, w = image_rgb.shape[:2]
    box = np.asarray(bbox_xyxy, dtype=float)
    if box.shape != (4,) or not np.isfinite(box).all():
        return detector_xy, detail
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    if min(bw, bh) < 12 or x0 < 2 or y0 < 2 or x1 > w - 2 or y1 > h - 2:
        return detector_xy, detail
    left, top = max(0, math.floor(x0 - 0.25 * bw)), max(0, math.floor(y0 - 0.25 * bh))
    right, bottom = min(w, math.ceil(x1 + 0.25 * bw)), min(h, math.ceil(y1 + 0.25 * bh))
    origin = np.array([left, top])
    local_box = box - np.tile(origin, 2)
    crop = image_rgb[top:bottom, left:right]
    detail.update(bbox_xyxy=box.tolist(), crop_xyxy=[left, top, right, bottom])

    start = time.perf_counter()
    try:
        predictions = segmenter(crop, local_box)
        detail.update(model_ms=round((time.perf_counter() - start) * 1000, 1), n_masks=len(predictions))
        candidates = []
        for mask, score in predictions:
            mask = np.asarray(mask, bool)
            if mask.shape != crop.shape[:2] or not np.isfinite(score) or float(score) < 0.3:
                continue
            measured = _mask_measurement(mask, local_box, origin, camera, top_z)
            if measured is None:
                continue
            center, overlap, radius = measured
            candidates.append((float(score) * overlap, center, float(score), overlap, radius))
    except Exception as exc:  # fail open if inference or its optional runtime is unavailable
        detail.update(reason="inference_error", error=f"{type(exc).__name__}: {exc}"[:240],
                      model_ms=round((time.perf_counter() - start) * 1000, 1))
        return detector_xy, detail

    detail["n_valid_masks"] = len(candidates)
    if not candidates:
        detail["reason"] = "no_usable_mask"
        return detector_xy, detail
    candidates.sort(key=lambda row: -row[0])
    rank, center, score, overlap, radius = candidates[0]
    delta = center - detector_xy
    distance = float(np.linalg.norm(delta))
    detail.update(mask_xy=center.tolist(), score=round(score, 3), bbox_iou=round(overlap, 3),
                  radius_mm=round(radius * 1000, 2), disagreement_mm=round(distance * 1000, 2))
    if any(other_rank >= 0.82 * rank and np.linalg.norm(other_center - center) > 0.004
           for other_rank, other_center, *_ in candidates[1:]):
        detail["reason"] = "ambiguous_masks"
        return detector_xy, detail
    if not np.isfinite(distance) or distance > MAX_DISAGREEMENT_M:
        detail["reason"] = "outside_gate"
        return detector_xy, detail
    applied = detector_xy + MASK_WEIGHT * delta
    detail.update(reason="accepted", applied_xy=applied.tolist(), applied_mm=round(MASK_WEIGHT * distance * 1000, 2))
    return applied, detail
