"""On-policy detector data (DAgger for perception): labelled camera frames from the states the CAMERA-driven policy
visits (after misses, pushes, drops, occlusion by the gripper), not only fresh scenes or the privileged teacher's path.

Enabled in sweep workers by RC_ONPOLICY_DET=<dir> (tools/sweep_worker.worker_init calls install()). Wraps the
evaluator's official step: every RC_ONPOLICY_EVERY control steps (default 16), and whenever the teacher's phase
changes into an interesting one, the three camera images are saved with YOLO-pose labels from simulator truth (same
schema and labeller as tools/gen_det_data.py / gen_det_episode_data.py). Files go to <dir>/images|labels/{train,val}
(val = seed % 10 == 0). tools/modal_gen_onpolicy.py tars each chunk's frames into modal_gen_det-style shards.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

CAMS = ("left", "right", "wrist")
INTERESTING = {"push", "relook", "centre", "insert", "release", "verify", "stall", "grasp", "descend", "probe",
               "rescan", "redetect", "lower", "close"}
_S: dict = {}


def install(m, out: str, classes_path: str) -> None:
    """m = the eval_teacher_submission module of this worker."""
    import gen_det_data as base
    from PIL import Image
    spec = json.loads(Path(classes_path).read_text())
    base._W["name_to_id"] = spec["name_to_id"]
    base._W["fixture_kpts"] = spec["keypoints"]["fixture"]
    every = int(os.environ.get("RC_ONPOLICY_EVERY", "16"))
    root = Path(out)
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    orig = m._official_step

    def save(cell, images, tag: str) -> None:
        masks = cell.masks()
        task, seed, step = _S.get("task", "t"), _S.get("seed", 0), int(cell.env.step_count)
        split = "val" if seed % 10 == 0 else "train"
        for cam in CAMS:
            img = np.asarray(images[cam])
            h, w = img.shape[:2]
            rows = base._label_rows(cell, masks, cam, w, h, 40)
            stem = f"op_{task}_{seed}_{step:04d}_{tag}_{cam}".replace("/", "_")
            (root / "images" / split).mkdir(parents=True, exist_ok=True)
            (root / "labels" / split).mkdir(parents=True, exist_ok=True)
            Image.fromarray(img).save(root / "images" / split / f"{stem}.jpg", quality=90, subsampling=0)
            (root / "labels" / split / f"{stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
            _S["n"] = _S.get("n", 0) + 1

    def step(cell, action):
        res = orig(cell, action)
        try:
            import sweep_worker as sw
            pol = sw._READY.get("pol")
            phase = ""
            if pol is not None and getattr(pol, "ctrl", None) is not None:
                phase = str(getattr(pol.ctrl.teacher, "phase", "") or "")
            head = phase.split(":", 1)[0]
            k = int(cell.env.step_count)
            if k % every == 0 or (phase != _S.get("phase") and head in INTERESTING):
                save(cell, res.obs.images, head or "step")
            _S["phase"] = phase
        except Exception as exc:  # noqa: BLE001  data capture must never break the episode
            _S["err"] = repr(exc)
        return res

    m._official_step = step


def begin(task: str, seed: int) -> None:
    _S.update(task=task, seed=int(seed), phase=None)
