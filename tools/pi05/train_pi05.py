"""pi0.5 fine-tune on the GHOST teacher corpus (LeRobot v3 shards).

Run on a GPU box (Modal H100 or the team GB10). Offline: everything local.

    python tools/pi05/train_pi05.py \
        --shards /data/pi05_shard0 /data/pi05_shard1 /data/pi05_shard2 \
        --out /data/pi05_ghost_v1 --steps 20000 --batch 32

Notes (from fleet/model_options.md):
- rc-policy-v13 image: lerobot 0.7.0 (pi05 included), torch 2.14.1, SDPA fine,
  no flash-attn. Single ungated HF repo <= 100 GiB at judging.
- Actions in the corpus are ABSOLUTE next joint positions (6) + gripper,
  matching w3joe/reality-check-dataset. At inference convert to deltas:
  joint_delta = pred_absolute - tracked_q_cmd (NOT the starter example's
  clip(pred) - it clips absolutes as if they were deltas).
- Quantile stats (q01/q99) are populated by the recorder's save_episode.
"""
import argparse
import json
from pathlib import Path

import torch
from lerobot.configs.train import TrainPipelineConfig
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.scripts.lerobot_train import train as lerobot_train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--pretrained", default=None,
                    help="path/Hub id of pi05 base; None = random-init fallback")
    args = ap.parse_args()

    # LeRobot v3 multi-dataset: concatenate shards at the parquet level by
    # passing the first shard as the dataset root and letting extra shards be
    # merged offline beforehand. Simplest robust route: train per-shard is
    # wrong; instead require a pre-merged dataset dir. See merge_shards.py.
    if len(args.shards) != 1:
        raise SystemExit("merge shards first: python tools/pi05/merge_shards.py "
                         "--in shard0 shard1 shard2 --out corpus_merged")
    root = args.shards[0]

    cfg = TrainPipelineConfig(
        dataset=__import__("lerobot.configs.datasets", fromlist=["DatasetConfig"]).DatasetConfig(
            repo_id="ghost-pi05-corpus", root=root, episodes=None),
        policy=PI05Config(
            n_action_steps=args.chunk, chunk_size=args.chunk,
            pretrained_path=args.pretrained,
            optimizer_lr=args.lr,
            scheduler_warmup_steps=500,
        ),
        output_dir=args.out,
        steps=args.steps,
        batch_size=args.batch,
        save_freq=2500,
        log_freq=100,
        seed=0,
    )
    lerobot_train(cfg)
    (Path(args.out) / "ghost_meta.json").write_text(json.dumps({
        "source": "teacher truth-mode corpus, probe pack seeds 0-5",
        "action_convention": "absolute next joint positions (6) + gripper",
        "inference_fix": "joint_delta = pred_absolute - tracked_q_cmd",
    }))


if __name__ == "__main__":
    main()
