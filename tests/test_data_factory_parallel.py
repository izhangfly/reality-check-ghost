"""Parallel factory (--workers) gives the same episodes as a serial build. Slow: spawns processes (RC_SLOW=1)."""
import json
import os

import numpy as np
import pytest

SLOW = os.environ.get("RC_SLOW") == "1"


def _episodes(root, name):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    hf = LeRobotDataset(f"local/{name}", root=root).hf_dataset.with_format("numpy")
    ep = np.asarray(hf["episode_index"]).reshape(-1)
    act = np.stack(hf["action"])
    meta = [json.loads(line) for line in open(root / "episodes_meta.jsonl")]
    return {(m["task_id"], m["seed"]): act[ep == i] for i, m in enumerate(meta)}, meta


@pytest.mark.slow
@pytest.mark.skipif(not SLOW, reason="set RC_SLOW=1 (about 1 min)")
def test_parallel_build_matches_serial(tmp_path, monkeypatch):
    monkeypatch.setenv("RC_STORE", str(tmp_path))
    from rc.data.factory import build, build_parallel
    tasks, seeds = ["cup_lift_v0", "cup_place_v0"], [300, 301, 302]
    sp = build_parallel(tasks, seeds, "none", "par", workers=2)
    ss = build(tasks, seeds, "none", "ser", verbose=False)
    assert sp["kept"] == ss["kept"] == 6 and sp["frames"] == ss["frames"]
    par, meta = _episodes(tmp_path / "lerobot" / "par", "par")
    ser, _ = _episodes(tmp_path / "lerobot" / "ser", "ser")
    assert par.keys() == ser.keys()
    for k in ser:
        assert np.array_equal(par[k], ser[k]), k
    assert all((tmp_path / "lerobot" / "par" / m["snapshot"]).exists() for m in meta)
    assert not (tmp_path / "lerobot" / "_shards" / "par").exists()
