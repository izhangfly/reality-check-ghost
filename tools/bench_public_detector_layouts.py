"""Measure reset-view goal detection on both public task layouts under both camera profiles.

Run with RC_ENGINE and RC_WEIGHTS_DIR set. --teacher can select a packaged submission
checkout. The specified seed block is shared across profiles and must contain equal
numbers of odd and even seeds. The camera path sees only the policy's decoded JPEGs.
Simulation instance masks are used after prediction to score detection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rc.common.types import obs_to_envelope
from rc.sim.tabletop_env import TabletopCell
from eval_fastener import limit_threads

TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
CAMERAS = ("left", "right", "wrist")
MIN_PIXELS = 40
MIN_IOU = 0.5


def box_iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union else 0.0


def score_view(mask, kit, detections):
    y, x = np.nonzero(mask)
    box = [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)] if x.size else None
    overlap = max((box_iou(box, d.xyxy) for d in detections if d.class_name == kit and box),
                  default=0.0)
    return {"pixels": int(x.size), "truth_box": box, "best_correct_class_iou": float(overlap),
            "eligible": x.size >= MIN_PIXELS, "hit": x.size >= MIN_PIXELS and overlap >= MIN_IOU}


def score_scene(cell, perception, detector, task, seed, profile):
    cell._get(task).profile = profile
    obs = cell.reset(task, seed, nudge=False)
    played = cell.env.episode.profile
    if played != profile:
        raise RuntimeError(f"Requested {profile}, engine played {played} for {task} seed {seed}")
    wire = obs_to_envelope(obs, f"{task}-{seed}", cameras=CAMERAS, goal_camera="goal")
    images = {cam: perception._decode(wire["images"][cam]) for cam in CAMERAS}
    detections = detector.predict_views(images)
    masks = cell.masks()
    goals = []
    for name, _ in cell.goals():
        kit = cell.env._parts[name].part.part_id
        views = {}
        for camera in CAMERAS:
            mask = masks[camera][name]
            if mask.shape != images[camera].shape[:2]:
                raise ValueError(f"Mask and JPEG sizes differ for {camera}")
            views[camera] = score_view(mask, kit, detections[camera])
        goals.append({"instance": name, "kit": kit, "views": views,
                      "detected_in_any_view": any(v["hit"] for v in views.values())})
    scene = cell.env.task_def
    return {"task": task, "seed": seed, "profile": played, "variant": scene.variant_index(seed),
            "spawn_swapped": bool(scene.spawn_swap and seed % 2), "goals": goals}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher", type=Path, default=ROOT / "submission/teacher")
    ap.add_argument("--pack", type=Path, default=ROOT / "configs/champion_gate/standins",
                    help="directory containing profiles/eval.json")
    ap.add_argument("--seed-start", type=int, default=9831000)
    ap.add_argument("--seed-count", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.seed_start < 0 or args.seed_count < 2 or args.seed_count % 2:
        ap.error("provide a non-negative starting seed and an even seed count of at least two")

    limit_threads()
    sys.path.insert(0, str(args.teacher.resolve()))
    from policy.teacher import TeacherPolicy
    cell = TabletopCell(render=True)
    from rc_engine.tasks import variation
    if variation.load_eval_profile(args.pack) is None:
        ap.error(f"{args.pack}/profiles/eval.json is missing")
    policy = TeacherPolicy()
    policy.load()
    perception = policy._perception
    detector = perception._EST.D.get_detector()
    if detector is None:
        raise RuntimeError("Packaged detector did not load")
    scenes = []
    try:
        for task in TASKS:
            for seed in range(args.seed_start, args.seed_start + args.seed_count):
                for profile in ("public", "eval"):
                    scenes.append(score_scene(cell, perception, detector, task, seed, profile))
    finally:
        for env in cell._envs.values():
            env.close()

    summary = Counter()
    for scene in scenes:
        for goal in scene["goals"]:
            summary["goal_instances"] += 1
            summary["instances_detected"] += int(goal["detected_in_any_view"])
            for view in goal["views"].values():
                summary["eligible_views"] += int(view["eligible"])
                summary["view_hits"] += int(view["hit"])
    report = {"min_visible_pixels": MIN_PIXELS, "min_iou": MIN_IOU,
              "weights_sha256": digest(detector.weights_path),
              "detector_code_sha256": digest(perception._EST.D.__file__),
              "eval_profile_sha256": digest(args.pack / "profiles/eval.json"),
              "summary": dict(summary), "scenes": scenes}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"scenes": len(scenes), **summary}))


if __name__ == "__main__":
    main()
