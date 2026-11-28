"""Assemble a complete pi0.5 judged-weights directory.

The output is the folder to upload to the team's public, ungated Hugging Face model repo:

    config.json                  rc/policy backend config
    policy/                      fine-tuned LeRobot pi05 checkpoint
    tokenizer/                   PaliGemma tokenizer files only (no backbone weights)
    licenses/gemma/              Gemma Terms of Use
    NOTICE                       required Gemma redistribution notice
    README.md                    attribution and redistribution note

Example:
    python tools/build_pi05_weights.py \
      --checkpoint $RC_STORE/runs/pi05_x/checkpoints/last/pretrained_model \
      --tokenizer $RC_STORE/hf/paligemma-tokenizer \
      --out $RC_STORE/weights/pi05_candidate

`--tokenizer` may be a full local PaliGemma snapshot; only tokenizer/processor files are copied.
The Gemma Terms are downloaded at packaging time unless --gemma-license points at a saved copy.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

GEMMA_TERMS_URL = "https://gemma.ai/resources/terms/"
NOTICE_TEXT = "Gemma is provided under and subject to the Gemma Terms of Use found at gemma.ai/resources/terms\n"
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "preprocessor_config.json",
    "generation_config.json",
    "config.json",
)
REJECTED_SUFFIXES = {
    ".zip", ".tar", ".gz", ".7z", ".so", ".dll", ".dylib", ".exe", ".o", ".a",
    ".whl", ".ptx", ".cubin", ".fatbin", ".engine", ".plan", ".trt",
}


class _TextHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:  # noqa: ANN001
        if tag in {"p", "div", "section", "article", "br", "li", "ol", "ul", "h1", "h2", "h3", "h4"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"p", "div", "section", "article", "li", "ol", "ul", "h1", "h2", "h3", "h4"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextHTMLParser()
    parser.feed(html)
    text = "".join(parser.parts)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    lines = [line for line in lines if line and line != "¶"]
    try:
        lines = lines[lines.index("Gemma Terms of Use"):]
    except ValueError:
        pass
    if "Back to top" in lines:
        lines = lines[:lines.index("Back to top")]
    return "\n\n".join(lines) + "\n"


def fetch_gemma_terms(url: str = GEMMA_TERMS_URL) -> str:
    with urllib.request.urlopen(url, timeout=30) as response:  # nosec: fixed public documentation URL
        html = response.read().decode("utf-8", "replace")
    text = html_to_text(html)
    if "Distribution and Redistribution" not in text or "PaliGemma" not in text:
        raise RuntimeError(f"could not extract complete Gemma terms from {url}; pass --gemma-license")
    return text


def replace_strings(value: Any, old: str, new: str) -> Any:
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, list):
        return [replace_strings(v, old, new) for v in value]
    if isinstance(value, dict):
        return {k: replace_strings(v, old, new) for k, v in value.items()}
    return value


def copy_checkpoint(checkpoint: Path, out: Path, horizon: int) -> None:
    required = ("config.json", "policy_preprocessor.json", "policy_postprocessor.json")
    missing = [name for name in required if not (checkpoint / name).is_file()]
    if not (checkpoint / "model.safetensors").is_file():
        missing.append("model.safetensors (LeRobot loads a single unsharded safetensors file)")
    if missing:
        raise RuntimeError(f"checkpoint {checkpoint} is missing: {', '.join(missing)}")
    shutil.copytree(checkpoint, out / "policy")

    # The judged snapshot must not contain unresolved hub ids. Point every PaliGemma tokenizer
    # reference at the mounted local tokenizer; rc/policy also passes the concrete local path as a
    # preprocessor override, so local self-tests outside /weights still work.
    for name in ("config.json", "policy_preprocessor.json"):
        path = out / "policy" / name
        data = json.loads(path.read_text())
        data = replace_strings(data, "google/paligemma-3b-pt-224", "/weights/tokenizer")
        if horizon and name == "config.json" and isinstance(data, dict):
            # The judged API can consume at most 16 newly returned actions per HTTP call. Generating only
            # that horizon avoids paying for the base checkpoint's unused 50-action tail; pi05 has no
            # fixed-length action positional table, so horizon is a runtime/config property. Benchmark this
            # against the unmodified checkpoint before submitting it.
            data["chunk_size"] = min(int(data.get("chunk_size", horizon)), horizon)
            data["n_action_steps"] = min(int(data.get("n_action_steps", horizon)), horizon)
        path.write_text(json.dumps(data, indent=2) + "\n")


def copy_tokenizer(source: Path, out: Path) -> list[str]:
    if not source.is_dir():
        raise RuntimeError(f"tokenizer source {source} is not a directory")
    copied: list[str] = []
    dest = out / "tokenizer"
    dest.mkdir()
    for name in TOKENIZER_FILES:
        src = source / name
        if src.is_file():
            shutil.copy2(src, dest / name)
            copied.append(name)
    if "tokenizer_config.json" not in copied or not ({"tokenizer.json", "tokenizer.model"} & set(copied)):
        raise RuntimeError(
            f"tokenizer source {source} lacks tokenizer_config.json plus tokenizer.json or tokenizer.model"
        )
    return copied


def check_input_output_disjoint(out: Path, inputs: list[Path]) -> None:
    out_resolved = out.resolve()
    for source in inputs:
        src = source.resolve()
        if out_resolved == src or out_resolved in src.parents or src in out_resolved.parents:
            raise RuntimeError(f"--out {out} must not contain or be contained in packaging input {source}")


def check_rejected_entries(root: Path) -> None:
    bad = [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p.suffix.lower() in REJECTED_SUFFIXES]
    links = [str(p.relative_to(root)) for p in root.rglob("*") if p.is_symlink()]
    if bad or links:
        raise RuntimeError(f"judged upload rejects archives/native binaries/symlinks: {bad + links}")


def write_license_files(out: Path, gemma_license: Path | None) -> None:
    text = gemma_license.read_text() if gemma_license else fetch_gemma_terms()
    if "Distribution and Redistribution" not in text:
        raise RuntimeError("the Gemma license file does not look like the Gemma Terms of Use")
    lic_dir = out / "licenses" / "gemma"
    lic_dir.mkdir(parents=True)
    (lic_dir / "LICENSE_GEMMA.txt").write_text(text if text.endswith("\n") else text + "\n")
    (out / "NOTICE").write_text(NOTICE_TEXT)
    (out / "README.md").write_text(
        "# pi0.5 Reality Check candidate\n\n"
        "This model repository contains a LeRobot pi0.5 checkpoint and the PaliGemma tokenizer files it loads.\n"
        "PaliGemma/Gemma materials are redistributed under the Gemma Terms of Use; see `licenses/gemma/LICENSE_GEMMA.txt` "
        "and the required `NOTICE`. The policy checkpoint is a Model Derivative of `lerobot/pi05_base` / PaliGemma.\n\n"
        "All runtime files are local to this repository: the judged policy loads `policy/` and `tokenizer/` from `/weights` "
        "with no network access.\n"
    )


def checkpoint_uses_ghost_views(out: Path) -> bool:
    data = json.loads((out / "policy" / "config.json").read_text())
    features = data.get("input_features") or {}
    for key in features:
        tail = str(key).rsplit(".", 1)[-1]
        if tail.endswith("_ghost") or tail == "ghost":
            return True
    return False


def write_root_config(out: Path, dtype: str, chunk_len: int, action_mode: str, observation: str) -> None:
    camera_map = {
        "observation.images.base_0_rgb": "left",
        "observation.images.left_wrist_0_rgb": "wrist",
        "observation.images.right_wrist_0_rgb": "right",
    }
    # If the checkpoint was trained directly on Reality Check camera names, identity mappings are also
    # accepted by rc/policy's automatic mapper. These explicit pi05 defaults preserve the base checkpoint's slots.
    policy_cfg = json.loads((out / "policy" / "config.json").read_text())
    if "observation.images.wrist_ghost" in (policy_cfg.get("input_features") or {}):
        camera_map["observation.images.wrist_ghost"] = "wrist_ghost"
    cfg = {
        "backend": "pi05",
        "checkpoint": "policy",
        "observation": observation,
        "text": "grounded" if observation == "painted" else "raw",
        "perception": {"backend": "color", "paint_wrist": checkpoint_uses_ghost_views(out) and any("wrist_ghost" in k for k in (json.loads((out / "policy" / "config.json").read_text()).get("input_features") or {}))},
        "chunk": {"mode": "fixed", "fixed_len": chunk_len, "min_len": 1, "max_len": 16, "overlap": "none"},
        "model": {
            "camera_map": camera_map,
            "state_mode": "proprio20",
            "state_units": "rad",
            "action_units": "rad",
            "action_mode": action_mode,
            "gripper_index": 6,
            "dtype": dtype,
            "tokenizer": "tokenizer",
        },
        "debug": False,
        "warmup": True,
        "_pi05_packaging": {
            "tokenizer": "tokenizer",
            "license": "licenses/gemma/LICENSE_GEMMA.txt",
            "notice": "NOTICE",
            "offline": True,
        },
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")


def build(checkpoint: Path, tokenizer: Path, out: Path, dtype: str, chunk_len: int,
          action_mode: str, gemma_license: Path | None = None, horizon: int = 0,
          observation: str = "auto") -> dict:
    check_input_output_disjoint(out, [checkpoint, tokenizer])
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    copy_checkpoint(checkpoint, out, horizon)
    copied_tokenizer = copy_tokenizer(tokenizer, out)
    write_license_files(out, gemma_license)
    obs_mode = ("painted" if checkpoint_uses_ghost_views(out) else "raw") if observation == "auto" else observation
    write_root_config(out, dtype, chunk_len, action_mode, obs_mode)
    check_rejected_entries(out)
    result = {
        "out": str(out),
        "tokenizer_files": copied_tokenizer,
        "policy_bytes": sum(p.stat().st_size for p in (out / "policy").rglob("*") if p.is_file()),
        "tokenizer_bytes": sum(p.stat().st_size for p in (out / "tokenizer").rglob("*") if p.is_file()),
        "total_bytes": sum(p.stat().st_size for p in out.rglob("*") if p.is_file()),
    }
    (out / "packaging_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, type=Path, help="fine-tuned LeRobot pi05 checkpoint directory")
    ap.add_argument("--tokenizer", required=True, type=Path, help="local PaliGemma tokenizer snapshot/directory")
    ap.add_argument("--out", required=True, type=Path, help="output weights directory (replaced if present)")
    ap.add_argument("--gemma-license", type=Path, default=None, help="saved Gemma Terms text; default downloads current terms")
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    ap.add_argument("--chunk-len", type=int, default=16, help="actions returned per /act call (1-16)")
    ap.add_argument("--action-mode", choices=["absolute", "delta"], default="absolute")
    ap.add_argument("--observation", choices=["auto", "raw", "painted"], default="auto",
                    help="runtime camera pixels; auto infers painted from *_ghost training inputs")
    ap.add_argument("--horizon", type=int, default=0,
                    help="optionally rewrite the checkpoint's generated action horizon; 0 preserves it")
    args = ap.parse_args()
    if not 1 <= args.chunk_len <= 16 or not 0 <= args.horizon <= 50:
        raise RuntimeError("--chunk-len must be 1..16 and --horizon must be 0..50")
    print(json.dumps(build(args.checkpoint, args.tokenizer, args.out, args.dtype, args.chunk_len,
                           args.action_mode, args.gemma_license, args.horizon, args.observation), indent=2))


if __name__ == "__main__":
    main()
