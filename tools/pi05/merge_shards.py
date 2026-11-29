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

CAMS = ("observation.images.wrist", "observation.images.left", "observation.images.right")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip", nargs="*", default=[],
                    help="episodes to drop, as shard_path:episode_index (e.g. failed demos)")
    args = ap.parse_args()
    skip = {tuple(s.rsplit(":", 1)) for s in args.skip}
    skip = {(sp, int(ei)) for sp, ei in skip}

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; choose a fresh dir")

    first = LeRobotDataset(repo_id="shard", root=args.inputs[0])
    features = dict(first.meta.features)

    merged = LeRobotDataset.create(
        repo_id="ghost-pi05-corpus", fps=first.fps, root=out,
        robot_type="ur12e", features=features, use_videos=True)

    def hwc_uint8(img):
        a = img.permute(1, 2, 0).numpy() if hasattr(img, "permute") else np.asarray(img)
        if a.dtype != np.uint8:
            a = (a * 255).round().astype(np.uint8)
        return a

    INDEX_COLS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}

    def frame_dict(item):
        # carry every data feature (e.g. action_delta from import_episodes shards);
        # dropping one breaks LeRobot validation at save_episode, and index
        # columns are recomputed by the dataset itself
        frame = {}
        for name, spec in features.items():
            if name in INDEX_COLS or name not in item:
                continue
            if spec.get("dtype") == "video":
                frame[name] = hwc_uint8(item[name])
            else:
                frame[name] = np.asarray(item[name], dtype=np.float32)
        frame["task"] = item["task"]
        return frame

    n_eps = 0
    for shard in args.inputs:
        ds = LeRobotDataset(repo_id="shard", root=shard)
        for ep_row in ds.meta.episodes:
            if (str(shard), int(ep_row["episode_index"])) in skip:
                print(f"skipping {shard} ep {ep_row['episode_index']} (excluded)", flush=True)
                continue
            lo, hi = int(ep_row["dataset_from_index"]), int(ep_row["dataset_to_index"])
            for i in range(lo, hi):
                merged.add_frame(frame_dict(ds[i]))
            merged.save_episode()
            n_eps += 1
            print(f"merged episode {n_eps} ({shard} ep {ep_row['episode_index']})", flush=True)
    merged.finalize()
    print(f"done: {n_eps} episodes -> {out}")


if __name__ == "__main__":
    main()
