"""A tiny synthetic dataset in the exact GHOST schema, for testing the training path without a simulator.

A coloured disc moves towards a goal; the "action" is a joint-space step towards it. Not useful as data,
only as plumbing: schema, video encoding, feature selection, training, checkpointing, loading.

    python -m rc.train.toy_dataset --out $RC_STORE/data/toy --episodes 6 --frames 60
"""
from __future__ import annotations

import argparse

import numpy as np

from rc.common.paths import data_dir, setup_env
from rc.flywheel.sink import IMG_H, IMG_W, LeRobotSink


def _scene(t: float, color, ghost: bool) -> np.ndarray:
    img = np.full((IMG_H, IMG_W, 3), 18 if ghost else 70, np.uint8)
    cx, cy = int(40 + t * 160), int(60 + 60 * np.sin(t * 3))
    yy, xx = np.mgrid[:IMG_H, :IMG_W]
    img[(xx - cx) ** 2 + (yy - cy) ** 2 < 15 ** 2] = color
    if ghost:
        img[((xx - 210) ** 2 + (yy - 120) ** 2 < 17 ** 2) & ((xx - 210) ** 2 + (yy - 120) ** 2 > 14 ** 2)] = (255, 79, 216)
    return img


def make(root, episodes: int = 6, frames: int = 60) -> str:
    sink = LeRobotSink("toy", with_ghost=True, root=root)
    rng = np.random.default_rng(0)
    for e in range(episodes):
        color = tuple(int(c) for c in rng.integers(60, 255, 3))
        q = rng.normal(0, 0.3, 6).astype(np.float32)
        fr = []
        for i in range(frames):
            t = i / frames
            delta = np.clip(-0.1 * q, -0.05, 0.05).astype(np.float32)
            grip = 1.0 if t < 0.5 else 0.0
            imgs = {c: _scene(t, color, False) for c in ("overhead", "left", "right", "wrist")}
            imgs.update({f"{c}_ghost": _scene(t, color, True) for c in ("overhead", "left", "right")})
            state = np.concatenate([q, np.zeros(6), [1.0 - t], [0.5, 0.0, 0.3], [1, 0, 0, 0]]).astype(np.float32)
            fr.append({"images": imgs, "state": state, "action": np.concatenate([q + delta, [grip]]),
                       "action_delta": np.concatenate([delta, [grip]]), "stage": min(7, int(t * 6)),
                       "task": "move the disc onto its ghost"})
            q = q + delta
        sink.add_episode(fr, {"task_id": "toy", "seed": e})
    sink.finalize()
    return str(sink.root)


if __name__ == "__main__":
    setup_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(data_dir("toy")))
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--frames", type=int, default=60)
    a = ap.parse_args()
    print(make(a.out, a.episodes, a.frames))
