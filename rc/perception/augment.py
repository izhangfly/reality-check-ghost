"""Training-only mask-noise augmentation of a Grounding (never used at inference).

Per mask, per camera: drop the whole mask with p=drop_p, else erode/dilate by an integer in
[-morph_px, morph_px] and shift by up to +-shift_px. The ghost RGB moves with its mask. Magnitudes come
from the calibration JSON written by bench.py (SAM 3 vs GT error in sim) when present, else the spec
defaults (+-3 px morph, 5% drop, +-4 px shift). Deterministic given the seed.
"""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np

from rc.common.types import Grounding

from .config import default_cfg
from .masks import morph, shift

CALIB_NAME = "ghost_noise_calibration.json"


def calibration_path():
    from rc.common.paths import cache_dir
    return cache_dir() / CALIB_NAME


def load_calibration(path=None) -> dict | None:
    try:
        p = path or calibration_path()
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def aug_params(calib: dict | None = None) -> dict:
    """Spec defaults overridden by calib["augment"] (or top-level aug_* keys)."""
    d = default_cfg()
    out = {"morph_px": int(d["aug_morph_px"]), "drop_p": float(d["aug_drop_p"]),
           "shift_px": int(d["aug_shift_px"]), "keys": tuple(d["aug_keys"])}
    if calib:
        src = calib.get("augment", calib)
        for k in ("morph_px", "drop_p", "shift_px"):
            if k in src:
                out[k] = type(out[k])(src[k])
            elif f"aug_{k}" in src:
                out[k] = type(out[k])(src[f"aug_{k}"])
        if "keys" in src:
            out["keys"] = tuple(src["keys"])
    if calib and "per_kind" in calib:      # measured by bench.py: cap it (explicit overrides are honoured)
        out["drop_p"] = min(out["drop_p"], float(d.get("aug_drop_p_max", 1.0)))
    return out


def augment_grounding(g: Grounding, seed: int, calib: dict | None = None) -> Grounding:
    """Return a new, noised Grounding. calib=None loads $RC_STORE/cache/ghost_noise_calibration.json if
    present (spec defaults otherwise); pass {} to force the spec defaults."""
    if calib is None:
        calib = load_calibration()
    p = aug_params(calib)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    keys = set(p["keys"])
    out = replace(g, target=dict(g.target), destination=dict(g.destination), robot=dict(g.robot),
                  ghost_mask=dict(g.ghost_mask), ghost_rgb=dict(g.ghost_rgb))

    def noise(m: np.ndarray, rgb: np.ndarray | None = None):
        if m is None:
            return m, rgb
        if rng.random() < p["drop_p"]:
            return np.zeros_like(m, bool), (np.zeros_like(rgb) if rgb is not None else None)
        r = int(rng.integers(-p["morph_px"], p["morph_px"] + 1)) if p["morph_px"] > 0 else 0
        dx = int(rng.integers(-p["shift_px"], p["shift_px"] + 1)) if p["shift_px"] > 0 else 0
        dy = int(rng.integers(-p["shift_px"], p["shift_px"] + 1)) if p["shift_px"] > 0 else 0
        m2 = morph(np.asarray(m, bool), r)
        if dx or dy:
            m2 = shift(m2, dx, dy)
            if rgb is not None:
                rgb = shift(rgb, dx, dy)
        return m2, rgb

    for cam in sorted(set(g.target) | set(g.destination) | set(g.robot) | set(g.ghost_mask)):
        if "target" in keys and cam in g.target:
            out.target[cam], _ = noise(g.target[cam])
        if "destination" in keys and cam in g.destination:
            out.destination[cam], _ = noise(g.destination[cam])
        if "robot" in keys and cam in g.robot:
            out.robot[cam], _ = noise(g.robot[cam])
        if "ghost" in keys and cam in g.ghost_mask:
            out.ghost_mask[cam], rgb = noise(g.ghost_mask[cam], g.ghost_rgb.get(cam))
            if rgb is not None:
                out.ghost_rgb[cam] = rgb
    out.source = (g.source + "+aug") if g.source else "aug"
    return out
