"""Merge LeRobot v3 dataset shards (parallel recorders) into one dataset.

    python tools/pi05/merge_shards.py --in shard0 shard1 shard2 --out corpus_merged

Rebuild-merge: streams every shard's frames through LeRobotDataset so video
chunk indexing and meta/stats.json (q01/q99 for pi05 quantile norm) are
recomputed correctly. A few minutes for tens of thousands of frames.
"""
import argparse
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; choose a fresh dir")

    first = LeRobotDataset(repo_id="shard", root=args.inputs[0])
    features = dict(first.meta.features)

    merged = LeRobotDataset.create(
        repo_id="ghost-pi05-corpus", fps=first.fps, root=out,
        robot_type="ur12e", features=features, use_videos=True)

    n_eps = 0
    for shard in args.inputs:
        ds = LeRobotDataset(repo_id="shard", root=shard)
        tasks_meta = ds.meta.tasks
        for ep in range(ds.meta.total_episodes):
            hf = ds.episode_data_index["from"][ep].item()
            ht = ds.episode_data_index["to"][ep].item()
            for i in range(hf, ht):
                item = ds[i]
                frame = {
                    "observation.images.wrist": item["observation.images.wrist"].permute(1, 2, 0).numpy()
                    if hasattr(item["observation.images.wrist"], "permute") else item["observation.images.wrist"],
                    "observation.images.left": item["observation.images.left"].permute(1, 2, 0).numpy()
                    if hasattr(item["observation.images.left"], "permute") else item["observation.images.left"],
                    "observation.images.right": item["observation.images.right"].permute(1, 2, 0).numpy()
                    if hasattr(item["observation.images.right"], "permute") else item["observation.images.right"],
                    "observation.state": np.asarray(item["observation.state"], dtype=np.float32),
                    "action": np.asarray(item["action"], dtype=np.float32),
                    "task": item["task"],
                }
                merged.add_frame(frame)
            merged.save_episode()
            n_eps += 1
            print(f"merged episode {n_eps} ({shard} ep {ep})")
    merged.finalize()
    print(f"done: {n_eps} episodes -> {out}")


if __name__ == "__main__":
    main()
