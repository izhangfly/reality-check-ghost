"""Small helpers shared by the policy package (stdlib + numpy only)."""
from __future__ import annotations

import hashlib
import sys
import time
from typing import Any

_last_log: dict[str, float] = {}


def log(msg: str, *, key: str | None = None, every: float = 0.0) -> None:
    """Print one line to stdout (the runner captures it). `key`+`every` rate-limit repeats."""
    if key is not None and every > 0:
        now = time.monotonic()
        if now - _last_log.get(key, -1e9) < every:
            return
        _last_log[key] = now
    print(f"[ghost] {msg}", file=sys.stdout, flush=True)


def stable_seed(episode_id: Any, step: Any, salt: str = "") -> int:
    """32-bit seed from blake2s('episode_id:step[:salt]'), identical across processes and machines."""
    payload = f"{episode_id!s}:{step!s}{':' + salt if salt else ''}".encode("utf-8")
    return int.from_bytes(hashlib.blake2s(payload, digest_size=4).digest(), "big")


def as_int_step(step: Any) -> int | None:
    if isinstance(step, bool):
        return None
    if isinstance(step, int):
        return step
    if isinstance(step, float) and step.is_integer():
        return int(step)
    if isinstance(step, str) and step.strip().lstrip("-").isdigit():
        return int(step)
    return None
