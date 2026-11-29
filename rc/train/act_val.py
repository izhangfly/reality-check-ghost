"""Validation loss of an ACT checkpoint on held-out episodes (teacher-forced, same loss as training).

    python -m rc.train.act_val --checkpoint <run>/checkpoints/last/pretrained_model --dataset <root> --episodes 9,19
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def val_loss(checkpoint: str, dataset_root: str, episodes: list[int], repo_id: str = "local/ghost",
             batch_size: int = 64, max_batches: int = 200, device: str = "auto", num_workers: int = 4) -> dict:
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    pcfg = PreTrainedConfig.from_pretrained(checkpoint)
    pcfg.device = device
    policy = get_policy_class(pcfg.type).from_pretrained(checkpoint, config=pcfg).to(device)
    # Keep train() mode off for dropout but ACT only returns the VAE/L1 loss from forward(); eval() is fine.
    policy.eval()
    pre, _ = make_pre_post_processors(policy.config, pretrained_path=checkpoint,
                                      preprocessor_overrides={"device_processor": {"device": device}})
    meta = LeRobotDatasetMetadata(repo_id, root=dataset_root)
    ds = LeRobotDataset(repo_id, root=dataset_root, episodes=episodes,
                        delta_timestamps=resolve_delta_timestamps(pcfg, meta))
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    keep = set(pcfg.input_features) | set(pcfg.output_features) | {"action_is_pad", "task"}
    tot, l1, n = 0.0, 0.0, 0
    with torch.no_grad():
        for i, batch in enumerate(dl):
            if i >= max_batches:
                break
            batch = pre({k: v for k, v in batch.items() if k in keep})
            loss, info = policy.forward(batch)
            b = len(batch["action"])
            tot += float(loss) * b
            l1 += float((info or {}).get("l1_loss", loss)) * b
            n += b
    return {"val_loss": tot / max(n, 1), "val_l1": l1 / max(n, 1), "val_frames": n, "val_episodes": episodes,
            "checkpoint": checkpoint}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--repo-id", default="local/ghost")
    ap.add_argument("--episodes", required=True, help="comma list of held-out episode indices")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = val_loss(a.checkpoint, a.dataset, [int(x) for x in a.episodes.split(",") if x], a.repo_id, device=a.device)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
