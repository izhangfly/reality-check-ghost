"""PI0.5 checkpoint (LeRobot 0.7.0), following the organisers' adapter
(reality-check-organizer-pi05-test): base_0_rgb <- left, left_wrist_0_rgb <- wrist,
right_wrist_0_rgb <- right by default (override with model.camera_map). The PaliGemma tokenizer is
gated upstream, so ship it in the snapshot and point model.tokenizer at it."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .lerobot_common import LeRobotBackend

PI05_DEFAULT_MAP = {
    "observation.images.base_0_rgb": "left",
    "observation.images.left_wrist_0_rgb": "wrist",
    "observation.images.right_wrist_0_rgb": "right",
}


class Pi05Backend(LeRobotBackend):
    name = "pi05"
    policy_type = "pi05"
    default_view_order = ("overhead", "wrist", "left", "right")
    flow = True
    uses_text = True

    def configure(self, pcfg: Any, root: Path, cfg: Any) -> None:
        import torch
        for k, v in PI05_DEFAULT_MAP.items():
            cfg.model.camera_map.setdefault(k, v)
        if cfg.model.dtype in ("float32", "bfloat16"):
            pcfg.dtype = getattr(torch, cfg.model.dtype)

    def preprocessor_overrides(self, pcfg: Any, root: Path, cfg: Any, device: str) -> dict[str, Any]:
        over: dict[str, Any] = {"device_processor": {"device": device}}
        if cfg.model.tokenizer:
            tok = Path(cfg.weights_dir) / cfg.model.tokenizer
            if not tok.is_dir():
                raise RuntimeError(f"pi05: tokenizer dir {tok} missing")
            over["tokenizer_processor"] = {"tokenizer_name": str(tok)}
        return over
