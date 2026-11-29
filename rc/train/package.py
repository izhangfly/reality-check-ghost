"""Turn a training checkpoint into a judged weights directory (what gets pushed to the HF model repo).

    /weights/config.json   backend, camera map, perception config, chunking
    /weights/policy/       the LeRobot checkpoint (config.json, model.safetensors, processors)
    /weights/phase_head/   optional (rc/train/phase_head.py)
    /weights/residual/     optional (rc/train/residual.py)
    /weights/sam3/         optional local SAM 3 snapshot when perception.backend == "sam3"

    python -m rc.train.package --checkpoint <run>/checkpoints/last/pretrained_model --backbone act --views ghost --out <dir>

    # B2 was evaluated with raw two-clause instructions and Pillow bilinear image resizing.
    python -m rc.train.package --checkpoint <B2>/pretrained_model --out <dir> --backbone smolvla \
        --views raw --text raw --image-resize pillow_bilinear --smolvla-vlm <local-SmolVLM2-snapshot>
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

VIEW_MAPS = {
    "ghost": {"observation.images.overhead_ghost": "overhead", "observation.images.left_ghost": "left",
              "observation.images.right_ghost": "right", "observation.images.wrist": "wrist",
              "observation.images.wrist_ghost": "wrist_ghost"},
    "raw": {"observation.images.overhead": "overhead", "observation.images.left": "left",
            "observation.images.right": "right", "observation.images.wrist": "wrist"},
}


def make_weights_dir(checkpoint: str, out: str, backbone: str = "act", views: str = "ghost",
                     perception_backend: str = "color", phase_head: str | None = None,
                     residual: str | None = None, sam3_dir: str | None = None, action_mode: str = "absolute",
                     extra: dict | None = None, *, text: str | None = None,
                     image_resize: str = "torch_bilinear", smolvla_vlm: str | None = None) -> str:
    out_p = Path(out)
    sources = [Path(checkpoint)]
    if smolvla_vlm:
        vlm = Path(smolvla_vlm)
        if backbone != "smolvla" or not (vlm / "config.json").is_file():
            raise ValueError("--smolvla-vlm requires a SmolVLA checkpoint and a local VLM config.json")
        sources.append(vlm)
    for src in sources:
        if src.resolve().is_relative_to(out_p.resolve()) or out_p.resolve().is_relative_to(src.resolve()):
            raise ValueError(f"output and source directories must be separate: {out_p}, {src}")
    if out_p.exists():
        shutil.rmtree(out_p)
    out_p.mkdir(parents=True)
    shutil.copytree(checkpoint, out_p / "policy")
    cfg = {
        "backend": backbone,
        "checkpoint": "policy",
        "observation": "painted" if views == "ghost" else "raw",
        "perception": {"backend": perception_backend},
        "model": {"camera_map": VIEW_MAPS[views], "action_mode": action_mode},
    }
    try:                                            # a policy trained on the painted wrist needs it painted
        feats = json.loads((Path(checkpoint) / "config.json").read_text()).get("input_features", {})
    except (OSError, ValueError):
        feats = {}
    if "observation.images.wrist_ghost" in feats:
        cfg["perception"]["paint_wrist"] = True
    if text is not None:
        cfg["text"] = text
    cfg["model"]["image_resize"] = image_resize
    if smolvla_vlm:
        dest = out_p / "vlm"
        dest.mkdir()
        # The backbone weights already live in the learned checkpoint.
        for src in vlm.iterdir():
            if src.is_file() and (src.suffix in {".json", ".txt", ".model", ".jinja"} or src.name.startswith("LICENSE")):
                shutil.copy2(src, dest / src.name)
        cfg["model"]["vlm"] = "vlm"
    if phase_head:
        shutil.copytree(phase_head, out_p / "phase_head")
        cfg["phase_head"] = "phase_head"
    if residual:
        shutil.copytree(residual, out_p / "residual")
        cfg["residual"] = "residual"
    if sam3_dir:
        shutil.copytree(sam3_dir, out_p / "sam3")
        cfg["perception"]["model_dir"] = "sam3"
    cfg.update(extra or {})
    (out_p / "config.json").write_text(json.dumps(cfg, indent=2))
    return str(out_p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backbone", default="act")
    ap.add_argument("--views", default="ghost", choices=list(VIEW_MAPS))
    ap.add_argument("--perception", default="color")
    ap.add_argument("--phase-head", default=None)
    ap.add_argument("--residual", default=None)
    ap.add_argument("--sam3-dir", default=None)
    ap.add_argument("--text", choices=("raw", "grounded"), help="instruction format used for training")
    ap.add_argument("--image-resize", choices=("torch_bilinear", "pillow_bilinear"), default="torch_bilinear")
    ap.add_argument("--smolvla-vlm", help="local SmolVLM snapshot providing config and processor files")
    a = ap.parse_args()
    print(make_weights_dir(a.checkpoint, a.out, a.backbone, a.views, a.perception, a.phase_head, a.residual, a.sam3_dir,
                           text=a.text, image_resize=a.image_resize, smolvla_vlm=a.smolvla_vlm))


if __name__ == "__main__":
    main()
