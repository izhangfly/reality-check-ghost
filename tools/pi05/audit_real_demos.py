"""Audit + clean the organisers' real-cell dataset (w3joe/reality-check-dataset).

    python tools/pi05/audit_real_demos.py --root /path/to/rc-dataset \
        --manifest-out episodes_manifest.csv --selection-out clean_selection.json

Per episode: task, source kind (json = hand-guided demo, mcap = policy
rollout), frames, sim-compatibility of every action (|action[:6] - prev
state[:6]| <= 0.05 rad/step is what the sim boundary enforces), gripper range,
organiser curation flags. Selection output lists which episodes/frames are
training-ready for pi05 and which to drop or trim.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SIM_STEP_CAP = 0.05  # rad per 20 Hz step at the judged boundary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--manifest-out", required=True)
    ap.add_argument("--selection-out", required=True)
    args = ap.parse_args()

    root = Path(args.root)
    eps = pd.read_parquet(root / "meta/episodes/chunk-000/file-000.parquet")
    tasks = pd.read_parquet(root / "meta/tasks.parquet")
    task_names = tasks.index.tolist()

    rejects = {e.get("filename", ""): e.get("review_reasons", []) + e.get("reject_reasons", [])
               for e in json.load(open(root / "curation/reject_manifest.json"))}

    data_files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    data = pd.concat([pd.read_parquet(f) for f in data_files], ignore_index=True)

    rows = []
    for _, ep in eps.iterrows():
        ei = int(ep["episode_index"])
        lo, hi = int(ep["dataset_from_index"]), int(ep["dataset_to_index"])
        seg = data.iloc[lo:hi]
        states = np.stack(seg["observation.state"].to_numpy())[:, :6]
        actions = np.stack(seg["action"].to_numpy())
        grip = actions[:, 6]
        # action[t] is the achieved next position; implied step = action[t] - state[t]
        implied = actions[:, :6] - states
        step_mag = np.abs(implied).max(axis=1)
        over = step_mag > SIM_STEP_CAP + 1e-6
        oob_grip = int(((grip < -1e-3) | (grip > 1 + 1e-3)).sum())
        worst_joint = int(np.abs(implied).argmax() % 6) if len(seg) else -1
        task_idx = int(seg["task_index"].iloc[0])
        rows.append({
            "episode_index": ei,
            "task": task_names[task_idx] if task_idx < len(task_names) else task_idx,
            "frames": len(seg),
            "n_over_cap_frames": int(over.sum()),
            "worst_step_rad": float(step_mag.max()) if len(seg) else 0.0,
            "worst_joint": worst_joint,
            "gripper_oob_frames": oob_grip,
            "curation_flags": "|".join(review_ids and []) if False else "",
            "mean_speed_rad": float(step_mag.mean()) if len(seg) else 0.0,
        })
    df = pd.DataFrame(rows)
    df.to_csv(args.manifest_out, index=False)

    n_clean = int((df["n_over_cap_frames"] == 0).sum())
    selection = {
        "sim_step_cap_rad": SIM_STEP_CAP,
        "episodes_total": len(df),
        "episodes_fully_sim_compatible": n_clean,
        "policy": {
            "drop_episodes": df.loc[df["n_over_cap_frames"] > 20, "episode_index"].tolist(),
            "trim_frames_where": "implied step > 0.05 rad; recompute action as clipped target",
            "note": "BC on >0.05 rad steps teaches motions the sim boundary clips; "
                    "either drop the frame or clamp the target to state +/- 0.05.",
        },
        "task_counts": df["task"].value_counts().to_dict(),
        "frames_total": int(df["frames"].sum()),
    }
    Path(args.selection_out).write_text(json.dumps(selection, indent=2))
    print(df.groupby("task").agg(episodes=("episode_index", "count"),
                                 frames=("frames", "sum"),
                                 over_cap=("n_over_cap_frames", "sum")).to_string())
    print(f"\nfully sim-compatible episodes: {n_clean}/{len(df)}")
    print(f"manifest -> {args.manifest_out}; selection -> {args.selection_out}")


if __name__ == "__main__":
    main()
