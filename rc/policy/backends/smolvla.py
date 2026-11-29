"""SmolVLA checkpoint (LeRobot 0.7.0), following the organisers' adapters (rc-smolvla-example,
policy-c): camera1/2/3 <- wrist, left, right by default (override with model.camera_map), language
from the grounded text, backbone weights from model.safetensors (load_vlm_weights=False) and the VLM
config/tokenizer from /weights/<model.vlm> or the offline /hf-base cache."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .lerobot_common import LeRobotBackend


class SmolVLABackend(LeRobotBackend):
    name = "smolvla"
    policy_type = "smolvla"
    default_view_order = ("wrist", "left", "right", "overhead")
    flow = True
    uses_text = True

    def configure(self, pcfg: Any, root: Path, cfg: Any) -> None:
        vlm = (Path(cfg.weights_dir) / cfg.model.vlm) if cfg.model.vlm else root / "vlm"
        if (vlm / "config.json").is_file():
            pcfg.vlm_model_name = str(vlm)
        pcfg.load_vlm_weights = False

    def preprocessor_overrides(self, pcfg: Any, root: Path, cfg: Any, device: str) -> dict[str, Any]:
        overrides = {"device_processor": {"device": device}}
        # LeRobot resolves the saved tokenizer artifact relative to the checkpoint.
        if not (root / "tokenizer" / "tokenizer_config.json").is_file():
            overrides["tokenizer_processor"] = {"tokenizer_name": pcfg.vlm_model_name}
        return overrides
