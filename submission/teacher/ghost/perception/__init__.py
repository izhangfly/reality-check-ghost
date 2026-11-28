"""Perception slot. Ian's Claude delivers the real module here (vendored): `estimate(obs, prev_state) -> FastenerState`.

This stub returns `prev_state` unchanged (None at step 0), so the wrapper and selftest run before it lands.
`obs["goal"]` may be one image (schema v2) or a dict of images per camera (schema v3, real cell): pass it through.
"""
from __future__ import annotations

from typing import Any

STUB = True


def load(weights_dir: str | None = None) -> None:
    """Load detector weights from the mounted model snapshot (no-op in the stub)."""


def estimate(obs: dict[str, Any], prev_state: Any = None) -> Any:
    return prev_state
