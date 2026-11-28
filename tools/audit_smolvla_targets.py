"""Compare clean joint labels with actually executed motion in a dual-action GHOST LeRobot corpus.

python -m tools.audit_smolvla_targets /path/to/lerobot/fastener_v2_b
Only data/*.parquet (including chunks) and episodes_meta.jsonl are needed, no videos.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def audit(dataset):
    meta = [json.loads(line) for line in (dataset / "episodes_meta.jsonl").read_text().splitlines()]
    seeds = {m["episode_index"]: m["seed"] for m in meta}
    if len(seeds) != len(meta) or any(m["label_source"] != "teacher" for m in meta):
        raise ValueError("expected one teacher-source metadata row per episode")
    table = pq.read_table(dataset / "data", columns=["episode_index", "frame_index", "action", "action_delta"])
    table = table.sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])
    ep = table["episode_index"].to_numpy()
    frame = table["frame_index"].to_numpy()
    if set(seeds) != set(ep) or np.any((np.diff(ep) == 0) & (np.diff(frame) != 1)):
        raise ValueError("incomplete or duplicate episode/frame sequence")
    intended = np.asarray(table["action_delta"].to_pylist())[:, :6]
    absolute = np.asarray(table["action"].to_pylist())[:, :6]
    # action[t] = command_before[t] + intended_delta[t] by construction. At the
    # next tick the command baseline has advanced by the engine's executed delta.
    executed = np.diff(absolute - intended, axis=0)
    error = np.abs(executed - intended[:-1]).max(axis=1)
    valid = np.diff(ep) == 0
    seed = np.array([seeds[x] for x in ep[:-1]])
    result = {"frames": len(ep), "episodes": len(seeds)}
    # Seed bands are specified in configs/fastener_corpus_v1.json.
    for key, mask in {
        "all": valid,
        "clean": valid & (seed >= 10000) & (seed < 20000),
        "first16": valid & (frame[:-1] < 16),
    }.items():
        e = error[mask]
        result[key] = {
            "steps": len(e),
            "over_0.005_rad": int(np.sum(e > 0.005)),
            "max_rad": float(e.max()) if len(e) else None,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    print(json.dumps(audit(parser.parse_args().dataset), indent=2))
