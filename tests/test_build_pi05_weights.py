import json
from pathlib import Path

import pytest

from tools.build_pi05_weights import build


def write_fake_checkpoint(root: Path) -> None:
    root.mkdir()
    (root / "config.json").write_text(json.dumps({
        "type": "pi05",
        "text_tokenizer_name": "google/paligemma-3b-pt-224",
        "input_features": {},
    }))
    (root / "model.safetensors").write_bytes(b"fake-weights")
    (root / "policy_preprocessor.json").write_text(json.dumps({
        "steps": [{
            "registry_name": "tokenizer_processor",
            "config": {"tokenizer_name": "google/paligemma-3b-pt-224"},
        }]
    }))
    (root / "policy_postprocessor.json").write_text(json.dumps({"steps": []}))


def write_fake_tokenizer(root: Path) -> None:
    root.mkdir()
    (root / "tokenizer_config.json").write_text("{}")
    (root / "tokenizer.json").write_text("{}")
    (root / "tokenizer.model").write_bytes(b"sentencepiece")
    (root / "model-00001-of-00003.safetensors").write_bytes(b"must not be copied")


def write_license(root: Path) -> Path:
    path = root / "LICENSE_GEMMA.txt"
    path.write_text(
        "Gemma Terms of Use\n\nSection 3: DISTRIBUTION AND RESTRICTIONS\n\n"
        "3.1 Distribution and Redistribution\n\nPaliGemma\n"
    )
    return path


def test_build_pi05_weights_layout_and_rewrites(tmp_path):
    ckpt = tmp_path / "checkpoint"
    tok = tmp_path / "paligemma"
    write_fake_checkpoint(ckpt)
    write_fake_tokenizer(tok)
    lic = write_license(tmp_path)
    out = tmp_path / "weights"

    result = build(ckpt, tok, out, "bfloat16", 16, "absolute", lic, horizon=16)

    assert (out / "policy" / "model.safetensors").is_file()
    assert (out / "tokenizer" / "tokenizer.json").is_file()
    assert (out / "tokenizer" / "tokenizer.model").is_file()
    assert not (out / "tokenizer" / "model-00001-of-00003.safetensors").exists()
    assert "Gemma Terms" in (out / "licenses" / "gemma" / "LICENSE_GEMMA.txt").read_text()
    assert (out / "NOTICE").read_text().startswith("Gemma is provided under")

    root_cfg = json.loads((out / "config.json").read_text())
    assert root_cfg["backend"] == "pi05"
    assert root_cfg["checkpoint"] == "policy"
    assert root_cfg["text"] == "raw"
    assert root_cfg["model"]["tokenizer"] == "tokenizer"
    assert root_cfg["model"]["dtype"] == "bfloat16"
    assert root_cfg["chunk"]["fixed_len"] == 16

    policy_cfg = json.loads((out / "policy" / "config.json").read_text())
    assert policy_cfg["text_tokenizer_name"] == "/weights/tokenizer"
    assert policy_cfg["chunk_size"] == 16
    assert policy_cfg["n_action_steps"] == 16
    pre = json.loads((out / "policy" / "policy_preprocessor.json").read_text())
    assert pre["steps"][0]["config"]["tokenizer_name"] == "/weights/tokenizer"
    assert "google/paligemma" not in (out / "policy" / "policy_preprocessor.json").read_text()

    assert result["policy_bytes"] > 0
    assert result["tokenizer_bytes"] > 0
    assert json.loads((out / "packaging_manifest.json").read_text())["total_bytes"] == result["total_bytes"]


def test_build_pi05_weights_infers_painted_for_ghost_inputs(tmp_path):
    ckpt = tmp_path / "checkpoint"
    tok = tmp_path / "paligemma"
    write_fake_checkpoint(ckpt)
    write_fake_tokenizer(tok)
    cfg_path = ckpt / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["input_features"] = {"observation.images.left_ghost": {"type": "VISUAL"}}
    cfg_path.write_text(json.dumps(cfg))
    lic = write_license(tmp_path)

    build(ckpt, tok, tmp_path / "weights", "bfloat16", 16, "absolute", lic)

    assert json.loads((tmp_path / "weights" / "config.json").read_text())["observation"] == "painted"


def test_build_pi05_weights_refuses_incomplete_tokenizer(tmp_path):
    ckpt = tmp_path / "checkpoint"
    tok = tmp_path / "paligemma"
    write_fake_checkpoint(ckpt)
    tok.mkdir()
    lic = write_license(tmp_path)

    with pytest.raises(RuntimeError, match="tokenizer_config"):
        build(ckpt, tok, tmp_path / "weights", "bfloat16", 16, "absolute", lic)


def test_build_pi05_weights_refuses_overlapping_output(tmp_path):
    ckpt = tmp_path / "checkpoint"
    tok = tmp_path / "paligemma"
    write_fake_checkpoint(ckpt)
    write_fake_tokenizer(tok)
    lic = write_license(tmp_path)

    with pytest.raises(RuntimeError, match="must not contain"):
        build(ckpt, tok, ckpt / "weights", "bfloat16", 16, "absolute", lic)
    with pytest.raises(RuntimeError, match="must not contain"):
        build(ckpt, tok, tmp_path, "bfloat16", 16, "absolute", lic)


def test_build_pi05_weights_refuses_sharded_checkpoint(tmp_path):
    ckpt = tmp_path / "checkpoint"
    tok = tmp_path / "paligemma"
    write_fake_checkpoint(ckpt)
    write_fake_tokenizer(tok)
    (ckpt / "model.safetensors").unlink()
    (ckpt / "model.safetensors.index.json").write_text("{}")
    lic = write_license(tmp_path)

    with pytest.raises(RuntimeError, match="single unsharded"):
        build(ckpt, tok, tmp_path / "weights", "bfloat16", 16, "absolute", lic)


def test_build_pi05_weights_refuses_incomplete_checkpoint(tmp_path):
    ckpt = tmp_path / "checkpoint"
    tok = tmp_path / "paligemma"
    ckpt.mkdir()
    write_fake_tokenizer(tok)
    lic = write_license(tmp_path)

    with pytest.raises(RuntimeError, match="missing"):
        build(ckpt, tok, tmp_path / "weights", "bfloat16", 16, "absolute", lic)
