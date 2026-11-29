"""Exercise the learned-policy export with judge-shaped inputs and a deterministic control."""
import importlib
import json

import numpy as np
import pytest

from rc.common.types import HOME_Q, encode_jpeg_b64, validate_action
from rc.policy.config import write_example_weights
from submission.export import export


@pytest.fixture
def exported(tmp_path, monkeypatch):
    monkeypatch.setenv("RC_STORE", str(tmp_path))
    folder = export("learned", "ghost_export_test")
    manifest = json.loads((folder / "manifest.json").read_text())
    monkeypatch.syspath_prepend(str(folder))
    module, cls = manifest["entry_point"].split(":")
    weights = write_example_weights(tmp_path / "weights", "hold", text="raw",
                                    observation="raw", warmup=False, safety={"workspace": False},
                                    chunk={"mode": "fixed", "fixed_len": 16})
    monkeypatch.setenv("RC_WEIGHTS_DIR", str(weights))
    policy = getattr(importlib.import_module(module), cls)()
    policy.load()
    return manifest, policy


def test_exported_v3_walk_and_grasp_hold(exported):
    manifest, policy = exported
    views = {c: encode_jpeg_b64(np.full((360, 640, 3), value, np.uint8))
             for c, value in (("left", 40), ("right", 80), ("wrist", 120))}
    request = {"episode_id": "walk", "step": 0, "task_id": "bolt_and_nut_to_fixture", "schema_version": 3,
               "instruction": "Seat the bolt in the hole and the nut in its pocket.", "images": views, "goal": views,
               "proprio": {"joint_pos": list(HOME_Q), "gripper": 1.0}}

    def actions(step, **fields):
        return validate_action(policy.act(dict(request, step=step, **fields)))

    assert manifest.get("schema_version") == 3
    calls, step = 0, 0
    while step < 1200:
        step += len(actions(step))
        calls += 1
    assert (calls, step) == (75, 1200)
    assert [len(actions(s)) for s in (298, 299, 300, 1198, 1199)] == [16, 16, 16, 2, 1]
    assert [len(actions(s, episode_id="rehearsal", schema_version=2)) for s in (295, 299)] == [5, 1]

    # Trigger a real gripper transition before each boundary, then sample it while still closing.
    predict = policy.backend.predict

    def close(batch):
        pred = predict(batch)
        pred.targets[:, 6] = 0
        return pred

    policy.backend.predict = close
    for close_step, expected in ((299, 2), (1198, 1)):
        fields = {"episode_id": f"grasp-{close_step}"}
        assert len(actions(close_step, **fields)) == 1
        held = actions(close_step + 1, **fields, proprio={"joint_pos": list(HOME_Q), "gripper": 0.7})
        assert len(held) == expected and all(a.gripper == 0 and not any(a.values) for a in held)


def test_raw_smolvla_package_matches_benchmark_inputs(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    import torch
    from PIL import Image

    from rc.policy.backends.smolvla import SmolVLABackend
    from rc.policy.config import load_config
    from rc.policy.main import RCPolicy
    from rc.train import package

    checkpoint = tmp_path / "checkpoint"
    tokenizer = checkpoint / "tokenizer"
    tokenizer.mkdir(parents=True)
    (tokenizer / "tokenizer_config.json").write_text("{}")
    (checkpoint / "config.json").write_text('{"type":"smolvla"}')
    upstream = tmp_path / "backbone"
    upstream.mkdir()
    (upstream / "config.json").write_text("{}")
    (upstream / "tokenizer.json").write_text("{}")
    (upstream / "model.safetensors").write_bytes(b"unused base weights")

    weights = tmp_path / "weights"
    monkeypatch.setattr(sys, "argv", ["package", "--checkpoint", str(checkpoint), "--out", str(weights),
                                      "--backbone", "smolvla", "--views", "raw", "--text", "raw",
                                      "--image-resize", "pillow_bilinear", "--smolvla-vlm", str(upstream)])
    package.main()
    cfg = load_config(weights)
    assert (weights / cfg.model.vlm / "tokenizer.json").is_file()
    assert not (weights / cfg.model.vlm / "model.safetensors").exists()
    backend = SmolVLABackend()
    pcfg = SimpleNamespace(vlm_model_name="upstream", load_vlm_weights=True)
    backend.configure(pcfg, weights / "policy", cfg)
    assert pcfg.vlm_model_name == str(weights / "vlm") and not pcfg.load_vlm_weights
    assert backend.preprocessor_overrides(pcfg, weights / "policy", cfg, "cpu") == {
        "device_processor": {"device": "cpu"}}
    backend.cfg, backend.torch = cfg, torch
    backend.image_shape = {"wrist": (3, 4, 6)}
    image = np.random.default_rng(17).integers(0, 256, size=(12, 18, 3), dtype=np.uint8)
    expected = np.asarray(Image.fromarray(image).resize((6, 4), Image.Resampling.BILINEAR), dtype=np.float32)
    np.testing.assert_array_equal(backend._image(image, "wrist").numpy(), expected.transpose(2, 0, 1) / 255)
    policy = RCPolicy()
    policy.cfg = cfg
    instruction = "Insert the M16 bolt into its hole, then place the nut in its pocket."
    assert policy._text(instruction, None) == instruction
