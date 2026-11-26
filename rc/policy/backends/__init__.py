"""Backends turn one prepared batch into absolute joint targets (T, 7). Imported lazily so the
judged container only pays for torch/lerobot when a learned backend is configured."""
from __future__ import annotations

from .base import Backend, Prediction


def make_backend(name: str) -> Backend:
    if name == "hold":
        from .hold import HoldBackend
        return HoldBackend()
    if name == "geom":
        from .geom import GeomBackend
        return GeomBackend()
    if name == "act":
        from .act import ACTBackend
        return ACTBackend()
    if name == "smolvla":
        from .smolvla import SmolVLABackend
        return SmolVLABackend()
    if name == "pi05":
        from .pi05 import Pi05Backend
        return Pi05Backend()
    raise ValueError(f"unknown backend {name!r}")


__all__ = ["Backend", "Prediction", "make_backend"]
