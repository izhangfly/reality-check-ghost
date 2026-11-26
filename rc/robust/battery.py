"""Perturbation battery: the axes on which the real cell may differ from the simulator.

Each axis maps a magnitude in [0, 1] onto DRConfig fields. The "reality prior" says how far we
expect the real UR12e cell to sit along each axis. It is a belief, set before the final and written
into the forecast so it can be checked afterwards. Change it in one place: REALITY_PRIOR.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from rc.common.types import DRConfig


@dataclass(frozen=True)
class Axis:
    name: str
    describe: str
    fields: dict            # DRConfig field -> value at magnitude 1.0 (numeric fields scale linearly)


AXES: dict[str, Axis] = {
    "camera_pose": Axis("camera_pose", "camera extrinsics +-2 cm / +-3 deg", {"camera_pose": 1.0}),
    "camera_fov": Axis("camera_fov", "intrinsics +-5 %", {"camera_fov": 1.0}),
    "lighting": Axis("lighting", "light intensity, direction, colour temperature", {"light": 1.0}),
    "texture": Axis("texture", "table and object colour/texture shift", {"texture": 1.0}),
    "jpeg": Axis("jpeg", "JPEG quality down to 60", {"jpeg_quality": 60}),
    "noise": Axis("noise", "sensor noise", {"image_noise": 1.0}),
    "latency": Axis("latency", "command latency up to 2 steps (100 ms)", {"action_latency_steps": 2}),
    "gripper": Axis("gripper", "gripper twice as slow", {"gripper_speed": 0.5}),
    "friction": Axis("friction", "friction +-30 %", {"friction": 1.0}),
    "table": Axis("table", "table height +-1 cm", {"table_height": 1.0}),
    "distractors": Axis("distractors", "two extra objects", {"distractors": 2}),
}

# Expected magnitude of each axis on the real cell (0 = identical to sim, 1 = the axis' full range).
# Pre-registered before the final; adjusted only from the organisers' published cell details.
REALITY_PRIOR: dict[str, float] = {
    "camera_pose": 0.6, "camera_fov": 0.4, "lighting": 0.8, "texture": 0.7, "jpeg": 0.3, "noise": 0.5,
    "latency": 0.5, "gripper": 0.8, "friction": 0.6, "table": 0.5, "distractors": 0.0,
}


def _apply(cfg: DRConfig, axis: Axis, magnitude: float) -> DRConfig:
    upd = {}
    defaults = DRConfig()
    for f, v_full in axis.fields.items():
        base = getattr(defaults, f)
        if isinstance(v_full, bool):
            upd[f] = v_full if magnitude > 0 else base
        elif isinstance(v_full, int) and not isinstance(base, float):
            upd[f] = int(round(base + (v_full - base) * magnitude))
        else:
            upd[f] = float(base + (v_full - base) * magnitude)
    return dataclasses.replace(cfg, **upd)


def clean(seed: int = 0) -> DRConfig:
    return DRConfig(seed=seed, object_pose=1.0)


def one_axis(axis: str, magnitude: float = 1.0, seed: int = 0) -> DRConfig:
    return _apply(clean(seed), AXES[axis], magnitude)


def reality_sample(seed: int, prior: dict[str, float] | None = None) -> DRConfig:
    """One draw of a plausible real cell: every axis on, each magnitude ~ U(0.5, 1.5) x prior."""
    prior = prior or REALITY_PRIOR
    rng = np.random.default_rng(10_000 + seed)
    cfg = clean(seed)
    for name, p in prior.items():
        if p <= 0:
            continue
        cfg = _apply(cfg, AXES[name], float(np.clip(p * rng.uniform(0.5, 1.5), 0.0, 1.0)))
    return cfg


def training_dr(seed: int, strength: float = 1.0) -> DRConfig:
    """Domain randomisation used for training data: wider than the prior so the forecast stays honest."""
    rng = np.random.default_rng(20_000 + seed)
    cfg = clean(seed)
    for name in ("camera_pose", "camera_fov", "lighting", "texture", "noise", "friction", "table"):
        cfg = _apply(cfg, AXES[name], float(rng.uniform(0.0, 1.0) * strength))
    cfg = dataclasses.replace(cfg, jpeg_quality=int(rng.integers(60, 96)),
                              action_latency_steps=int(rng.integers(0, 3) if strength > 0 else 0),
                              gripper_speed=float(rng.uniform(0.5, 1.0)) if strength > 0 else 1.0,
                              distractors=int(rng.integers(0, 3)))
    return cfg
