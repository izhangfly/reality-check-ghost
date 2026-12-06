"""Produce a deployment-consistent copy of the organisers' real dataset.

    python tools/pi05/clamp_real_demos.py --root /path/to/rc-dataset \
        --exclude 52 57 58 89 --out /path/to/rc-dataset-clamped

Why: real demos record ACHIEVED next positions; 310 frames exceed the sim's
0.05 rad/step boundary. pi05 learns flow matching over action chunks — chunks
containing un-clippable jumps teach motions the judged boundary cannot execute.
This copy clamps action[:6] to state +/- 0.05 rad per frame, drops the heavy
offender episodes, rewrites indices, and recomputes meta/stats.json (q01/q99).
Videos are copied unchanged (frames stay aligned: clamping changes values,
not timing).
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

CAP = 0.05


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", type=int, nargs="*", default=[52, 57, 58, 89])
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; choose a fresh dir")
    out.mkdir(parents=True)
    for sub in ("data/chunk-000", "meta/episodes/chunk-000", "videos"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    eps = pd.read_parquet(root / "meta/episodes/chunk-000/file-000.parquet")
    data_files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    data = pd.concat([pd.read_parquet(f) for f in data_files], ignore_index=True)

    keep_rows, keep_eps, idx = [], [], 0
    ep_new = 0
    for _, ep in eps.iterrows():
        ei = int(ep["episode_index"])
        if ei in args.exclude:
            continue
        lo, hi = int(ep["dataset_from_index"]), int(ep["dataset_to_index"])
        seg = data.iloc[lo:hi].copy()
        states = np.stack(seg["observation.state"].to_numpy())
        actions = np.stack(seg["action"].to_numpy()).copy()
        lo6 = states[:, :6] - CAP
        hi6 = states[:, :6] + CAP
        actions[:, :6] = np.clip(actions[:, :6], lo6, hi6)
        seg["action"] = list(actions.astype(np.float32))
        seg["episode_index"] = ep_new
        seg["index"] = np.arange(idx, idx + len(seg))
        idx += len(seg)
        keep_rows.append(seg)
        ep2 = ep.copy()
        ep2["episode_index"] = ep_new
        ep2["dataset_from_index"] = int(seg.index.min() - (lo - 0)) if False else int(idx - len(seg))
        ep2["dataset_to_index"] = int(idx)
        keep_eps.append(ep2)
        ep_new += 1

    merged = pd.concat(keep_rows, ignore_index=True)
    eps_out = pd.DataFrame(keep_eps)
    merged.to_parquet(out / "data/chunk-000/file-000.parquet")
    eps_out.to_parquet(out / "meta/episodes/chunk-000/file-000.parquet")

    shutil.copy2(root / "meta/tasks.parquet", out / "meta/tasks.parquet")
    for cam in ("left", "right", "wrist"):
        src_dir = root / "videos" / f"observation.images.{cam}" / "chunk-000"
        dst_dir = out / "videos" / f"observation.images.{cam}" / "chunk-000"
        dst_dir.mkdir(parents=True, exist_ok=True)
        for f in src_dir.glob("file-*.mp4"):
            shutil.copy2(f, dst_dir / f.name)

    states = np.stack(merged["observation.state"].to_numpy())
    actions = np.stack(merged["action"].to_numpy())
    stats = {}
    for name, arr in (("observation.state", states), ("action", actions)):
        stats[name] = {
            "mean": arr.mean(0).tolist(), "std": np.maximum(arr.std(0), 1e-8).tolist(),
            "min": arr.min(0).tolist(), "max": arr.max(0).tolist(),
            "q01": np.quantile(arr, 0.01, axis=0).tolist(),
            "q99": np.quantile(arr, 0.99, axis=0).tolist(),
        }
    (out / "meta/stats.json").write_text(json.dumps(stats))
    info = json.loads((root / "meta/info.json").read_text())
    info["total_episodes"] = ep_new
    info["total_frames"] = len(merged)
    (out / "meta/info.json").write_text(json.dumps(info, indent=2))

    over = int((np.abs(actions[:, :6] - states[:, :6]).max(axis=1) > CAP + 1e-6).sum())
    print(f"clamped copy -> {out}: {ep_new} episodes, {len(merged)} frames, "
          f"frames still over cap: {over} (must be 0)")


if __name__ == "__main__":
    main()
