"""Train-time robustness: view dropout (blank one random camera) and proprio noise.

Sim-to-real insurance. The real cell may lack a camera, or one may freeze or drop frames. At inference the policy
already feeds a black frame for a missing view (rc/policy/backends/lerobot_common.py), so training with
occasional black views makes that case familiar instead of out of distribution. At p around 0.1 it costs little
in simulation.

State noise: simulated joint velocities are perfectly clean and the real arm's are not, so a policy that leans on
them can be thrown off on hardware. Small Gaussian noise on the 20-d proprio at train time (STATE_SIGMA x scale)
removes that crutch.

The dataset class must be importable by the DataLoader's spawned workers (macOS and the GB10 both spawn), so the
swap happens by setting `__class__` to a subclass defined here, with the settings as instance attributes.
"""
from __future__ import annotations

import random

from lerobot.datasets.lerobot_dataset import LeRobotDataset


# per-dimension noise std for the 20-d proprio [joint_pos 6, joint_vel 6, gripper, ee_pos 3, ee_quat 4], scale 1.0:
# encoder-level noise on positions, the real arm's much noisier velocity estimate, gripper reading jitter, ~2 mm TCP
STATE_SIGMA = [0.005] * 6 + [0.05] * 6 + [0.02] + [0.002] * 3 + [0.0] * 4


class ViewDropoutDataset(LeRobotDataset):
    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        sn = getattr(self, "rc_state_noise", 0.0)
        sk = getattr(self, "rc_state_key", "observation.state")
        if sn > 0 and sk in item and item[sk].shape[-1] == len(STATE_SIGMA):
            import torch
            sigma = torch.tensor(STATE_SIGMA, dtype=item[sk].dtype) * sn
            item[sk] = item[sk] + torch.randn_like(item[sk]) * sigma
        p = getattr(self, "rc_view_dropout", 0.0)
        keys = [k for k in getattr(self, "rc_view_keys", []) if k in item]
        if p > 0 and keys and random.random() < p:
            import torch
            k = random.choice(keys)
            item[k] = torch.zeros_like(item[k])
        return item


def install(p: float, keys: list[str], state_noise: float = 0.0, state_key: str = "observation.state") -> None:
    """Make lerobot's training script wrap its train dataset (call before lerobot_train.train)."""
    import lerobot.scripts.lerobot_train as T
    orig = getattr(T, "_rc_orig_make_datasets", T.make_train_eval_datasets)
    T._rc_orig_make_datasets = orig

    def wrapped(cfg):
        ds, ev = orig(cfg)
        if type(ds) is LeRobotDataset:
            ds.__class__ = ViewDropoutDataset
            ds.rc_view_dropout, ds.rc_view_keys = float(p), list(keys)
            ds.rc_state_noise, ds.rc_state_key = float(state_noise), state_key
            print(f"[rc.train] view dropout p={p} over {keys}; state noise x{state_noise}", flush=True)
        return ds, ev

    T.make_train_eval_datasets = wrapped
