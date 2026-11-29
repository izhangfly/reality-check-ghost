"""`accelerate launch` entry for the small washer-on-bolt ACT (rc/train/modal_act.py; also runs on one CPU/GPU).

    accelerate launch --multi_gpu --num_processes=8 rc/train/act_ddp_entry.py SPEC.json
    python rc/train/act_ddp_entry.py SPEC.json                       # single process

SPEC.json = rc.train.train.TrainSpec fields plus:
    act:        ACTConfig overrides for a SMALL model (dim_model, n_heads, dim_feedforward, n_encoder_layers, ...)
    val_frac:   fraction of episodes held out (every k-th episode, deterministic); 0 disables validation
    episodes:   explicit training episode indices (overrides val_frac)
Every rank runs the same spec; lerobot_train is accelerate-native, so only the main rank writes checkpoints.
The main rank writes <output_dir>/ghost_train_result.json (same shape as rc.train.train.run).
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rc.common.paths import setup_env  # noqa: E402
from rc.train.train import TrainSpec, build_config, last_checkpoint  # noqa: E402

SMALL_ACT = {"dim_model": 256, "n_heads": 4, "dim_feedforward": 1024, "n_encoder_layers": 2, "n_decoder_layers": 1,
             "n_vae_encoder_layers": 2}


def split_episodes(total: int, val_frac: float) -> tuple[list[int], list[int]]:
    """Deterministic hold-out: every k-th episode is validation (at least one when val_frac > 0 and total > 1)."""
    if val_frac <= 0 or total < 2:
        return list(range(total)), []
    k = max(2, round(1.0 / val_frac))
    val = [i for i in range(total) if i % k == k - 1] or [total - 1]
    return [i for i in range(total) if i not in set(val)], val


def main(spec_path: str) -> dict:
    raw = json.loads(Path(spec_path).read_text())
    act = {**SMALL_ACT, **(raw.pop("act", None) or {})}
    val_frac = float(raw.pop("val_frac", 0.1))
    episodes = raw.pop("episodes", None)
    spec = TrainSpec(**{k: v for k, v in raw.items() if k in TrainSpec.__dataclass_fields__})
    setup_env()
    from lerobot.scripts.lerobot_train import train

    cfg = build_config(spec)
    for key, value in act.items():
        if not hasattr(cfg.policy, key):
            raise ValueError(f"ACTConfig has no field {key!r}")
        setattr(cfg.policy, key, value)
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    total = LeRobotDatasetMetadata(spec.dataset_repo_id, root=spec.dataset_root).total_episodes
    train_eps, val_eps = (list(episodes), []) if episodes else split_episodes(total, val_frac)
    if len(train_eps) < total:
        cfg.dataset.episodes = train_eps
    t0 = time.time()
    train(cfg)
    try:
        from accelerate.state import PartialState
        is_main = PartialState().is_main_process
    except Exception:  # noqa: BLE001
        is_main = True
    result = {}
    if is_main:
        ck = last_checkpoint(cfg.output_dir)
        result = {"output_dir": str(cfg.output_dir), "checkpoint": str(ck) if ck else None,
                  "wall_s": round(time.time() - t0, 1), "status": "done", "error": None,
                  "train_episodes": len(train_eps), "val_episodes": val_eps, "act": act}
        (Path(cfg.output_dir) / "ghost_train_result.json").write_text(
            json.dumps({"spec": asdict(spec), **result}, indent=2))
    return result


if __name__ == "__main__":
    main(sys.argv[1])
