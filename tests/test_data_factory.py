"""Data factory: tiny 2-episode LeRobot v3 dataset round trip, plus the quality gate."""
from __future__ import annotations

import json
import shutil
import uuid

import numpy as np
import pytest

from rc.common.paths import cache_dir
from rc.common.types import STAGES


@pytest.fixture(scope="module")
def tiny_dataset():
    from rc.data.factory import build
    root = cache_dir("test_data") / f"factory_{uuid.uuid4().hex[:8]}"
    stats = build(["cup_lift_v0", "cup_tip_v0"], [0], "none", root.name, root=root, verbose=False)
    yield root, stats
    shutil.rmtree(root, ignore_errors=True)


def test_factory_writes_and_loads(tiny_dataset):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    root, stats = tiny_dataset
    assert stats["kept"] == 2
    ds = LeRobotDataset(f"local/{root.name}", root=root)
    assert ds.num_episodes == 2 and ds.num_frames == stats["frames"] and ds.fps == 20
    x = ds[5]
    for c in ("overhead", "left", "right", "wrist"):
        assert tuple(x[f"observation.images.{c}"].shape) == (3, 192, 256)
    assert tuple(x["observation.state"].shape) == (20,)
    assert tuple(x["action"].shape) == (7,) and tuple(x["action_delta"].shape) == (7,)
    assert isinstance(x["task"], str) and x["task"]
    # absolute action = previous command + delta, chained (no DART here)
    n0 = int(ds.meta.episodes[0]["length"]) if hasattr(ds.meta, "episodes") else 30
    a = np.stack([ds[i]["action"].numpy() for i in range(n0)])
    d = np.stack([ds[i]["action_delta"].numpy() for i in range(n0)])
    np.testing.assert_allclose((a[:, :6] - d[:, :6])[1:], a[:-1, :6], atol=1e-5)
    assert np.abs(d[:, :6]).max() <= 0.05 + 1e-6
    stages = {int(ds[i]["observation.stage"]) for i in range(0, ds.num_frames, 5)}
    assert stages <= set(range(len(STAGES))) and len(stages) >= 2


def test_factory_sidecars_restore(tiny_dataset):
    from rc.sim.mockcell import MockCell
    root, _ = tiny_dataset
    rows = [json.loads(line) for line in (root / "episodes_meta.jsonl").read_text().splitlines()]
    assert [r["episode_index"] for r in rows] == [0, 1]
    assert {r["task_id"] for r in rows} == {"cup_lift_v0", "cup_tip_v0"}
    for r in rows:
        assert r["gate_ok"] and r["target"] and "dr" in r and r["instruction"]
    env = MockCell(width=256, height=192)
    env.restore((root / rows[0]["snapshot"]).read_bytes())
    obs = env.observe()
    assert obs.step == 0 and obs.task_id == rows[0]["task_id"] and obs.instruction == rows[0]["instruction"]


def test_frame_transform_hook():
    """A frame_transform adds the three *_ghost views the shared sink expects."""
    from rc.data.factory import run_episode
    from rc.oracle.oracle import ScriptedOracle
    from rc.sim.mockcell import MockCell
    from rc.common.types import DRConfig

    def ghost(obs, priv):
        assert priv.masks                                   # masks are rendered when a transform is set
        return {f"{c}_ghost": obs.images[c] // 2 for c in ("overhead", "left", "right")}

    env = MockCell(width=256, height=192)
    ep = run_episode(env, ScriptedOracle(), "cup_lift_v0", 0, DRConfig(), frame_transform=ghost)
    assert ep["ok"]
    assert set(ep["frames"][0]["images"]) == {"overhead", "left", "right", "wrist", "overhead_ghost", "left_ghost",
                                              "right_ghost"}


# ----------------------------------------------------------------------------- quality gate
def _good(T=60):
    from rc.data.gate import EpisodeRecord
    stages = [0] * 10 + [1] * 10 + [2] * 10 + [3] * (T - 30)
    acts = np.zeros((T, 7))
    acts[:, 0] = 0.01
    acts[:, 6] = 1.0
    return EpisodeRecord(success=True, done=True, stages=stages, actions=acts, regrasps=0, success_step=T - 10)


def test_gate_accepts_good_episode():
    from rc.data import gate
    ok, reasons = gate.check(_good())
    assert ok, reasons


def test_gate_rejects_injected_bad_episodes():
    from rc.data import gate
    loop = _good()
    loop.regrasps = 3
    assert gate.check(loop) == (False, ["regrasp_loop:3"])

    stall = _good(80)
    stall.actions[15:45, :6] = 0.0                          # 30 frozen steps, no stage change
    stall.stages = [0] * 10 + [1] * 60 + [3] * 10
    ok, reasons = gate.check(stall)
    assert not ok and reasons[0].startswith("stall:")

    early = _good()
    early.done = False
    early.success = False
    assert gate.check(early)[1][0] == "early_stop"

    failed = _good()
    failed.success = False
    failed.success_step = None
    assert "no_success" in gate.check(failed)[1]

    # holding still after success (lift hold) is fine
    hold = _good(80)
    hold.success_step = 40
    hold.actions[41:, :6] = 0.0
    assert gate.check(hold)[0]
