"""Where heavy files live. Never inside the git repo.

RC_STORE defaults to the SD card on Ian's Mac (/Volumes/YES/rc) and falls back to ~/.rc-store.
Layout:  $RC_STORE/hf (HF_HOME)  data/ (datasets)  runs/ (checkpoints, logs)  cache/ (scratch)
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def store() -> Path:
    env = os.environ.get("RC_STORE")
    if env:
        p = Path(env)
    elif Path("/Volumes/YES").is_dir():
        p = Path("/Volumes/YES/rc")
    else:
        p = Path.home() / ".rc-store"
    p.mkdir(parents=True, exist_ok=True)
    return p


def data_dir(*parts: str) -> Path:
    p = store().joinpath("data", *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def runs_dir(*parts: str) -> Path:
    p = store().joinpath("runs", *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def cache_dir(*parts: str) -> Path:
    p = store().joinpath("cache", *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def hf_home() -> Path:
    p = store() / "hf"
    p.mkdir(parents=True, exist_ok=True)
    return p


def setup_env() -> None:
    """Point HF and torch caches at the store. Call at the top of any entry point that may download."""
    os.environ.setdefault("HF_HOME", str(hf_home()))
    os.environ.setdefault("HF_LEROBOT_HOME", str(store() / "lerobot"))
    os.environ.setdefault("TORCH_HOME", str(store() / "torch"))
