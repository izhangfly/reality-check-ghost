"""Fit a small command-relative readout on a frozen SmolVLA and replay held-out approaches.

    python -m modal run -m tools.modal_smolvla_hover --out /Volumes/YES/rc/runs/vla/alpha-hover

Writes a small readout .npz and the paired per-step evidence locally. The original
checkpoint is read-only. The evaluation is a single free-space chunk in simulation.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path

import modal

from tools.modal_eval_vla import ENGINE, MAX_DELTA, image, vol

DEFAULT_CHECKPOINT = "runs/vla-b2-8xh100__manual-20261128T215011Z-42c5b319/checkpoints/003000/pretrained_model"
app = modal.App("ghost-alpha-smolvla-hover", image=image)


@app.function(gpu="L40S", cpu=4, memory=16384, timeout=2700, volumes={"/vol": vol})
def probe(checkpoint: str, train_n: int, eval_n: int, eval_seed: int, frozen: bytes | None):
    sys.path[:0] = ["/repo", "/repo/submission/teacher"]
    import numpy as np
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from PIL import Image

    from tools.smolvla_hover import HORIZON, cases, fit_readout

    path = Path("/vol") / checkpoint
    model_path = path / "model.safetensors"
    with model_path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    model = SmolVLAPolicy.from_pretrained(str(path)).to("cuda").eval()
    pre, post = make_pre_post_processors(
        model.config, pretrained_path=str(path), preprocessor_overrides={"device_processor": {"device": "cuda"}}
    )
    cameras = model.config.image_features
    calls = 0

    @torch.inference_mode()
    def predict(frames, state, instruction, seed):
        nonlocal calls
        batch = {"observation.state": torch.as_tensor(state), "task": instruction}
        for key, feature in cameras.items():
            _, h, w = feature.shape
            pixels = Image.fromarray(frames[key.rsplit(".", 1)[1]]).resize((w, h), Image.Resampling.BILINEAR)
            batch[key] = torch.from_numpy(np.asarray(pixels, np.float32).transpose(2, 0, 1) / 255)
        cfg = model.config
        noise = torch.randn(
            (1, cfg.chunk_size, cfg.max_action_dim),
            generator=torch.Generator(device="cuda").manual_seed(seed),
            device="cuda",
        )
        model.reset()
        pred = post(model.predict_action_chunk(pre(batch), noise=noise))[0, :HORIZON, :6]
        if tuple(pred.shape) != (HORIZON, 6) or not torch.isfinite(pred).all():
            raise ValueError(f"invalid action chunk {pred.shape}")
        calls += 1
        return pred.float().cpu().numpy().astype(float)

    train_seeds = list(range(68100, 68100 + train_n))
    eval_seeds = list(range(eval_seed, eval_seed + eval_n))
    samples = []
    names = ("relative", "state_only")
    if frozen is None:
        for size in (16, 30):
            for swap in (False, True):
                fit_rows, _ = cases(size, swap, train_seeds, predict)
                samples.extend(fit_rows)
                print(f"fit m{size} swap={swap}: {len(fit_rows)} windows", flush=True)
        heads = {name: fit_readout(samples, name == "relative") for name in names}
    else:
        with np.load(io.BytesIO(frozen), allow_pickle=False) as data:
            if str(data["checkpoint_sha256"]) != digest or int(data["horizon"]) != HORIZON:
                raise ValueError("frozen readout is for a different checkpoint or horizon")
            heads = {
                name: {k: data[f"{name}_{k}"] for k in ("mean", "scale", "bias", "weights")} for name in names
            }
            train_seeds = list(map(int, data["fit_seeds"]))
    if set(train_seeds) & set(eval_seeds):
        raise ValueError("fit and test seed ranges overlap")
    rows = []
    for size in (16, 24, 30):
        for swap in (False, True):
            _, scored = cases(size, swap, eval_seeds, predict, heads, max_delta=MAX_DELTA)
            rows.extend(scored)
            print(f"test m{size} swap={swap}: {len(scored)} paired windows", flush=True)

    # Exercise the checkpoint's actual saved action normalizer and postprocessor on teacher labels.
    from lerobot.processor.normalize_processor import NormalizerProcessorStep

    normalizer = next(s for s in pre.steps if isinstance(s, NormalizerProcessorStep))
    raw = torch.tensor([a for row in rows for a in row["teach_abs"]], device="cuda")
    normalized = normalizer({"action": raw})["action"]
    decoded = post(normalized).to(raw.device)
    processor_error = (decoded - raw).abs().max().item()
    buf = io.BytesIO()
    np.savez(
        buf,
        **{f"{name}_{k}": v for name, head in heads.items() for k, v in head.items()},
        checkpoint_sha256=digest,
        horizon=HORIZON,
        fit_seeds=train_seeds,
    )
    return (frozen if frozen is not None else buf.getvalue()), {
        "checkpoint": checkpoint,
        "checkpoint_sha256": digest,
        "fit_seeds": train_seeds,
        "eval_seeds": eval_seeds,
        "fit_sizes": [16, 30],
        "heldout_size": 24,
        "processor_roundtrip_max": processor_error,
        "fit_windows": len(train_seeds) * 2 * 2 * 2,
        "reused_readouts": frozen is not None,
        "model_calls": calls,
        "rows": rows,
    }


@app.local_entrypoint()
def main(
    out: str,
    checkpoint: str = DEFAULT_CHECKPOINT,
    train_n: int = 8,
    eval_n: int = 4,
    eval_seed: int = 68200,
    frozen_readouts: str = "",
):
    if not 1 <= train_n <= 100 or not 1 <= eval_n <= 100:
        raise ValueError("train_n and eval_n must be in [1, 100] for the disjoint seed ranges")
    from tools.smolvla_hover import summarize

    target = Path(out)
    if target.exists():
        raise FileExistsError(target)
    frozen = Path(frozen_readouts).read_bytes() if frozen_readouts else None
    weights, result = probe.remote(checkpoint, train_n, eval_n, eval_seed, frozen)
    target.mkdir(parents=True)
    result["engine"] = (ENGINE.parent / "PUBLISHED_FROM").read_text().strip()
    (target / "readouts.npz").write_bytes(weights)
    (target / "paired.json").write_text(json.dumps(result, allow_nan=False, separators=(",", ":")))
    (target / "summary.json").write_text(json.dumps(summarize(result["rows"]), indent=2))
    print(target, len(result["rows"]), "windows", result["checkpoint_sha256"])
