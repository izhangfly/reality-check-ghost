"""LeRobot v3 episode sink shared by the flywheel (same feature schema as rc/data/factory.py).

Frames: {"images": {cam: HxWx3 uint8, "<cam>_ghost": ...}, "state": (20,), "action": (7,),
         "action_delta": (7,), "stage": int, "task": str}
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from rc.common.paths import data_dir
from rc.common.types import CONTROL_HZ, JOINT_NAMES

IMG_W, IMG_H = 256, 192
RAW = ("overhead", "left", "right", "wrist")
GHOST = ("overhead_ghost", "left_ghost", "right_ghost")
WRIST_GHOST = ("wrist_ghost",)


def cams(with_ghost: bool, wrist_ghost: bool = False) -> tuple[str, ...]:
    return RAW + (GHOST if with_ghost else ()) + (WRIST_GHOST if with_ghost and wrist_ghost else ())


def features(with_ghost: bool, wrist_ghost: bool = False) -> dict:
    img = {"dtype": "video", "shape": (IMG_H, IMG_W, 3), "names": ["height", "width", "channels"]}
    f = {f"observation.images.{c}": dict(img) for c in cams(with_ghost, wrist_ghost)}
    state_names = ([f"{j}.pos" for j in JOINT_NAMES] + [f"{j}.vel" for j in JOINT_NAMES] + ["gripper"]
                   + ["ee.x", "ee.y", "ee.z", "ee.qw", "ee.qx", "ee.qy", "ee.qz"])
    act_names = [f"{j}.cmd" for j in JOINT_NAMES] + ["gripper"]
    f["observation.state"] = {"dtype": "float32", "shape": (20,), "names": state_names}
    f["action"] = {"dtype": "float32", "shape": (7,), "names": act_names}
    f["action_delta"] = {"dtype": "float32", "shape": (7,), "names": act_names}
    f["observation.stage"] = {"dtype": "int64", "shape": (1,), "names": None}
    return f


def _fit(img: np.ndarray) -> np.ndarray:
    if img.shape[:2] == (IMG_H, IMG_W):
        return img
    return np.asarray(Image.fromarray(img).resize((IMG_W, IMG_H), Image.BILINEAR))


class LeRobotSink:
    def __init__(self, name: str, with_ghost: bool = True, root: Path | None = None, parallel_encoding: bool = False,
                 grounded_text: bool = True, quality: str | None = None, wrist_ghost: bool = False):
        self.parallel_encoding = parallel_encoding
        self.grounded_text = grounded_text
        self.quality = quality          # RECAP-lite tag for every frame unless a frame carries its own
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        self.root = Path(root) if root else data_dir("flywheel") / name
        if self.root.exists():
            shutil.rmtree(self.root)
        self.with_ghost = with_ghost
        self.wrist_ghost = wrist_ghost
        self.ds = LeRobotDataset.create(repo_id=f"local/{name}", fps=CONTROL_HZ, features=features(with_ghost, wrist_ghost),
                                        root=self.root, robot_type="ur12e_2f140_ghost", use_videos=True)
        self.meta_path = self.root / "episodes_meta.jsonl"
        self.n = 0

    def add_episode(self, frames: list[dict], meta: dict) -> None:
        if not frames:
            return
        keys = cams(self.with_ghost, self.wrist_ghost)
        for fr in frames:
            row = {f"observation.images.{c}": _fit(fr["images"][c]) for c in keys}
            row["observation.state"] = np.asarray(fr["state"], dtype=np.float32)
            row["action"] = np.asarray(fr["action"], dtype=np.float32)
            row["action_delta"] = np.asarray(fr["action_delta"], dtype=np.float32)
            row["observation.stage"] = np.asarray([fr["stage"]], dtype=np.int64)
            from rc.policy.prompt import prompt
            row["task"] = prompt(fr["task"], quality=fr.get("quality", self.quality), grounded=self.grounded_text)
            self.ds.add_frame(row)
        self.ds.save_episode(parallel_encoding=self.parallel_encoding)
        with self.meta_path.open("a") as f:
            f.write(json.dumps({"episode_index": self.n, **meta}) + "\n")
        self.n += 1

    def finalize(self) -> None:
        self.ds.finalize()
        if self.n == 0:
            shutil.rmtree(self.root, ignore_errors=True)
            self.root = Path("")
