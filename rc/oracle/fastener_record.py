"""Record teacher episodes as tar archives in the public demo layout (`w3joe/rc-public-sim-episodes`):

    images/{wrist,left,right}/NNNN.jpg   640x360 RGB, one per observation (T+1, step 0 = reset)
    goal.jpg                             640x480 finished scene (legacy single-goal engines)
    goal/{wrist,left,right}.jpg          640x360 finished-scene views (schema-v3 engines)
    state.npy  (T+1, 20) float32         joint_pos[6] joint_vel[6] gripper ee_pos[3] ee_quat_wxyz[4]
    action.npy (T, 7) float32            applied joint_delta[6] (after the engine's clamp/scale) + gripper
    action_teacher.npy (T, 7)            the teacher's intended action before injected noise (DART labels)
    phases.json                          per-step skill phase label (e.g. "descend:nut")
    metadata.json                        task, seed, success, score, steps, instruction, teacher config, ...

so `python -m rc.data.import_episodes --src <out> --out <name>` turns them into a LeRobot v3 dataset.
Archives go to <out>/<task>/<seed>.tar (failed episodes are dropped unless keep_failures).
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

CAMS = ("wrist", "left", "right")
TEACHER_VERSION = "fastener_teacher v1"


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return ""


def _jpg(arr: np.ndarray, quality: int) -> bytes:
    b = io.BytesIO()
    Image.fromarray(np.asarray(arr, np.uint8)).save(b, format="JPEG", quality=quality)
    return b.getvalue()


class TarRecorder:
    def __init__(self, out_dir: Path, keep_failures: bool = False, quality: int = 88):
        self.out = Path(out_dir)
        self.keep_failures = keep_failures
        self.quality = quality

    def begin(self, cell, obs, task_id: str, seed: int) -> None:
        self.cell = cell
        self.task, self.seed = task_id, seed
        self.frames = {c: [_jpg(obs.images[c], self.quality)] for c in CAMS}
        self.states = [obs.proprio.vector()]
        self.actions: list[np.ndarray] = []
        self.teacher_actions: list[np.ndarray] = []
        self.phases: list[str] = []
        self.instruction = obs.instruction
        goal = obs.goal_images.get("goal")
        self.goal = _jpg(goal, 92) if goal is not None else None
        self.goal_views = {c: _jpg(obs.goal_images[c], 92) for c in CAMS if obs.goal_images.get(c) is not None}
        self._prev_target = cell.joint_command()

    def add(self, dq, grip, res, phase: str, dq_clean=None) -> None:
        tgt = self.cell.joint_command()
        applied = tgt - self._prev_target
        self._prev_target = tgt
        self.actions.append(np.concatenate([applied, [grip]]).astype(np.float32))
        clean = dq if dq_clean is None else dq_clean
        self.teacher_actions.append(np.concatenate([np.asarray(clean, float), [grip]]).astype(np.float32))
        for c in CAMS:
            self.frames[c].append(_jpg(res.obs.images[c], self.quality))
        self.states.append(res.obs.proprio.vector())
        self.phases.append(phase)

    def end(self, result: dict) -> None:
        if not result["success"] and not self.keep_failures:
            return
        d = self.out / self.task
        d.mkdir(parents=True, exist_ok=True)
        goal_schema = "three_view" if self.goal_views else ("single" if self.goal is not None else "none")
        meta = {"task": self.task, "seed": self.seed, "success": result["success"], "score": result["score"],
                "quality": result["quality"], "steps": len(self.actions), "instruction": self.instruction,
                "goal_schema": goal_schema, "goal_views": sorted(self.goal_views),
                "source": TEACHER_VERSION, "repo_commit": _git_sha(),
                "engine": os.environ.get("RC_ENGINE", ""), "start_state": result.get("start_state"),
                "materials": result.get("materials"), "clutter": result.get("clutter"),
                "nudged": result.get("nudged"), "nudge": result.get("nudge"), "noise": result.get("noise"),
                "attempts": result.get("attempts"), "tag": "good" if result["success"] else "bad"}
        tmp = d / f".{self.seed}.tar.tmp"
        with tarfile.open(tmp, "w") as tf:
            def put(name: str, data: bytes) -> None:
                ti = tarfile.TarInfo(name)
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))

            def npy(arr) -> bytes:
                b = io.BytesIO()
                np.save(b, np.asarray(arr, np.float32))
                return b.getvalue()

            for c in CAMS:
                for t, jb in enumerate(self.frames[c]):
                    put(f"images/{c}/{t:04d}.jpg", jb)
            if self.goal is not None:
                put("goal.jpg", self.goal)
            for cam, jpeg in self.goal_views.items():
                put(f"goal/{cam}.jpg", jpeg)
            put("state.npy", npy(np.stack(self.states)))
            put("action.npy", npy(np.stack(self.actions)))
            put("action_teacher.npy", npy(np.stack(self.teacher_actions)))
            put("phases.json", json.dumps(self.phases).encode())
            put("metadata.json", json.dumps(meta, indent=1, default=str).encode())
        tmp.rename(d / f"{self.seed}.tar")
