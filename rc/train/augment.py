"""Train-time view dropout: blank one random camera view in a fraction of training samples.

Sim-to-real insurance. The real cell may lack a camera, or one may freeze or drop frames. At inference the policy
already feeds a black frame for a missing view (rc/policy/backends/lerobot_common.py), so training with
occasional black views makes that case familiar instead of out of distribution. At p around 0.1 it costs little
in simulation.

The dataset class must be importable by the DataLoader's spawned workers (macOS and the GB10 both spawn), so the
swap happens by setting `__class__` to a subclass defined here, with the settings as instance attributes.
"""
from __future__ import annotations

import random

from lerobot.datasets.lerobot_dataset import LeRobotDataset


class ViewDropoutDataset(LeRobotDataset):
    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        p = getattr(self, "rc_view_dropout", 0.0)
        keys = [k for k in getattr(self, "rc_view_keys", []) if k in item]
        if p > 0 and keys and random.random() < p:
            import torch
            k = random.choice(keys)
            item[k] = torch.zeros_like(item[k])
        return item


def install(p: float, keys: list[str]) -> None:
    """Make lerobot's training script wrap its train dataset (call before lerobot_train.train)."""
    import lerobot.scripts.lerobot_train as T
    orig = getattr(T, "_rc_orig_make_datasets", T.make_train_eval_datasets)
    T._rc_orig_make_datasets = orig

    def wrapped(cfg):
        ds, ev = orig(cfg)
        if type(ds) is LeRobotDataset:
            ds.__class__ = ViewDropoutDataset
            ds.rc_view_dropout, ds.rc_view_keys = float(p), list(keys)
            print(f"[rc.train] view dropout p={p} over {keys}", flush=True)
        return ds, ev

    T.make_train_eval_datasets = wrapped
