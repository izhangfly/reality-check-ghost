"""Record teacher episodes (schema-v3 framing) into a LeRobot v3 dataset for pi0.5 fine-tuning.

Runs the judged teacher package in-process through the same action boundary as the judge,
in truth state mode, recording wrist/left/right 640x360 frames + proprio + instructions.
Actions are stored as ABSOLUTE next joint positions + gripper (same convention as the
organisers' real-cell dataset w3joe/reality-check-dataset; convert to joint deltas at
inference time as delta = pred - tracked commanded target).

    python tools/record_teacher_corpus.py --pack /path/to/packs --tasks probe_nut_m24 --seeds 0-3 \
        --out /data/pi05_corpus --repo-id ghost/teacher-sim-v1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] if Path(__file__).resolve().parent.name == 'pi05' else Path(__file__).resolve().parents[1]
SUB = ROOT / "submission" / "teacher"
for p in (str(ROOT), str(ROOT / "tools"), str(SUB)):
    if p not in sys.path:
        sys.path.insert(0, p)

from fastener_pack import register_pack  # noqa: E402


def decode_jpeg(data: bytes) -> np.ndarray:
    import cv2
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def record_one(cell, task, seed, dataset) -> dict:
    import cv2
    from eval_fastener import _actions
    from policy.teacher import TeacherPolicy
    from rc.common.types import obs_to_envelope
    from rc_engine.embodiment import HOME_Q

    pol = TeacherPolicy()
    pol.load()
    cell._get(task).profile = "public"
    obs = cell.reset(task, seed, nudge=False)
    cell.peak_flange = 0.0

    from eval_teacher_submission import _TruthPerception
    tp = _TruthPerception(cell, plan=False)
    tp.start()
    pol._perception = tp

    instruction = getattr(getattr(cell.env, "episode", None), "instruction", "") or task
    q_cmd = np.array(HOME_Q, dtype=float)
    eid = f"{task}-{seed}"
    step, res = 0, None
    cams = ("wrist", "left", "right")

    while step < cell.episode_length:
        env_d = obs_to_envelope(obs, eid, cameras=cams, goal_camera=None)
        acts = _actions(pol.act(env_d))
        frame_images = {c: cv2.resize(np.asarray(obs.images[c]), (256, 144), interpolation=cv2.INTER_AREA) for c in cams if c in obs.images}
        state = np.concatenate([np.asarray(obs.proprio.joint_pos, dtype=np.float32),
                                np.asarray(obs.proprio.joint_vel, dtype=np.float32),
                                np.array([obs.proprio.gripper], dtype=np.float32),
                                np.asarray(obs.proprio.ee_pos, dtype=np.float32),
                                np.asarray(obs.proprio.ee_quat, dtype=np.float32)])
        for a in acts:
            res = cell.step(a)
            obs, step = res.obs, step + 1
            q_cmd = q_cmd + np.asarray(a.values[:6], dtype=float)
            action = np.concatenate([q_cmd.astype(np.float32),
                                     np.array([a.gripper], dtype=np.float32)])
            dataset.add_frame({
                "observation.images.wrist": frame_images.get("wrist"),
                "observation.images.left": frame_images.get("left"),
                "observation.images.right": frame_images.get("right"),
                "observation.state": state,
                "action": action,
                "task": instruction,
            })
            state = np.concatenate([np.asarray(obs.proprio.joint_pos, dtype=np.float32),
                                    np.asarray(obs.proprio.joint_vel, dtype=np.float32),
                                    np.array([obs.proprio.gripper], dtype=np.float32),
                                    np.asarray(obs.proprio.ee_pos, dtype=np.float32),
                                    np.asarray(obs.proprio.ee_quat, dtype=np.float32)])
            if res.done:
                break
        if res is not None and res.done:
            break

    dataset.save_episode()
    ev = cell.evaluation()
    return {"task": task, "seed": seed, "success": bool(res.success) if res else False,
            "steps": step, "points": round(float((res.info or {}).get("score", 0.0)), 2) if res else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default=str(ROOT / "configs" / "fastener_tasks"))
    ap.add_argument("--tasks", default="bolt_to_tray,bolt_and_nut_to_fixture")
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo-id", default="ghost/teacher-sim-v1")
    args = ap.parse_args()

    from rc.sim.tabletop_env import TabletopCell
    register_pack(args.pack)
    if args.tasks == "all":
        from rc_engine.tasks import tabletop
        tasks = sorted(tabletop.TASKS)
    else:
        tasks = args.tasks.split(",")

    def parse_seeds(s):
        out = []
        for part in s.split(","):
            if "-" in part:
                a, b = part.split("-")
                out.extend(range(int(a), int(b) + 1))
            else:
                out.append(int(part))
        return out

    seeds = parse_seeds(args.seeds)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    features = {
        "observation.images.wrist": {"dtype": "video", "shape": (144, 256, 3), "names": ["height", "width", "channels"]},
        "observation.images.left": {"dtype": "video", "shape": (144, 256, 3), "names": ["height", "width", "channels"]},
        "observation.images.right": {"dtype": "video", "shape": (144, 256, 3), "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (20,)},
        "action": {"dtype": "float32", "shape": (7,)},
    }
    out = Path(args.out)
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id, fps=20, features=features, root=out,
        robot_type="ur12e", use_videos=True,
    )

    cell = TabletopCell()
    rows = []
    for task in tasks:
        for seed in seeds:
            t0 = time.time()
            try:
                r = record_one(cell, task, seed, dataset)
                r["wall_s"] = round(time.time() - t0, 1)
                rows.append(r)
                print(json.dumps(r), flush=True)
            except Exception as exc:  # noqa: BLE001
                print(json.dumps({"task": task, "seed": seed, "error": repr(exc)}), flush=True)
    ok = sum(1 for r in rows if r.get("success"))
    print(f"TOTAL {ok}/{len(rows)} episodes recorded to {out}", flush=True)


if __name__ == "__main__":
    main()
