"""Data factory: roll the scripted oracle in MockCell (optionally with DART noise) and write the
successful, gate-passing episodes as a LeRobot v3 dataset.

    python -m rc.data.factory --tasks all --seeds 0-49 --dr default --out <name> [--dart 0.01] [--slip 0.3]

Output: $RC_STORE/lerobot/<name>, the same feature schema as rc/flywheel/sink.py (shared via
LeRobotSink): observation.images.{overhead,left,right,wrist} (video 256x192), observation.state (20),
action (7: absolute joint command after this step's delta + gripper), action_delta (7: clipped delta +
gripper), observation.stage (int64, index into STAGES), task (instruction). With a frame_transform the
three "<cam>_ghost" views are added. Sidecars: episodes_meta.jsonl (per episode: task_id, seed, DR json,
target, destination, instruction, snapshot file, regrasps, gate) and snapshots/ep_XXXXXX.pkl (initial
MockCell snapshot bytes, restorable with MockCell.restore).
"""
from __future__ import annotations

import argparse
import importlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import numpy as np

from rc.common.paths import setup_env, store
from rc.common.types import MAX_JOINT_DELTA, TASK_IDS, DRConfig, JointDelta
from rc.data import gate
from rc.sim.samples import parse_range

IMG_W, IMG_H = 256, 192
FrameTransform = Callable[[object, object], dict]      # (SimObs, Privileged) -> {cam: HxWx3 uint8}

DR_PRESETS = {
    "none": dict(),
    "default": dict(light=0.5, texture=0.5, camera_pose=0.5, camera_fov=0.5, friction=0.5, table_height=0.5,
                    image_noise=0.3),
    "strong": dict(light=1.0, texture=1.0, camera_pose=1.0, camera_fov=1.0, friction=1.0, table_height=1.0,
                   image_noise=1.0),
}


def make_dr(preset: str, seed: int, rng: np.random.Generator) -> DRConfig:
    kw = dict(DR_PRESETS[preset])
    if preset in ("default", "strong"):
        kw["distractors"] = int(rng.integers(0, 3 if preset == "default" else 5))
        kw["jpeg_quality"] = int(rng.integers(70, 96)) if preset == "strong" else 90
    if preset == "strong":
        kw["action_latency_steps"] = int(rng.integers(0, 3))
        kw["gripper_speed"] = float(rng.uniform(0.5, 1.0))
    return DRConfig(seed=seed, **kw)


def run_episode(env, oracle, task_id: str, seed: int, dr: DRConfig, dart: float = 0.0,
                frame_transform: FrameTransform | None = None, rng: np.random.Generator | None = None) -> dict:
    """One oracle rollout. Returns frames (dataset rows before encoding), the gate record and metadata."""
    rng = rng or np.random.default_rng(seed)
    obs = env.reset(task_id, seed, dr)
    snap = env.snapshot()
    priv = env.privileged(masks=False)
    spec = priv.spec
    oracle.reset(env, spec)
    frames, stages, labels = [], [], []
    res = None
    success_step = None
    for _ in range(env.episode_length):
        priv = env.privileged(masks=frame_transform is not None)
        a = oracle.act(env).clipped()
        q_cmd = np.asarray(env.joint_command(), dtype=np.float64)
        images = {c: obs.images[c] for c in obs.images}
        if frame_transform is not None:
            images.update(frame_transform(obs, priv))
        delta = np.asarray(a.values, dtype=np.float64)
        frames.append({
            "images": images,
            "state": obs.proprio.vector(),
            "action": np.r_[q_cmd + delta, a.gripper].astype(np.float32),
            "action_delta": np.r_[delta, a.gripper].astype(np.float32),
            "stage": int(priv.stage_index),
            "task": spec.instruction,
        })
        stages.append(int(priv.stage_index))
        labels.append(np.r_[delta, a.gripper])
        executed = a
        if dart > 0:
            noisy = np.clip(delta + rng.normal(0.0, dart, 6), -MAX_JOINT_DELTA, MAX_JOINT_DELTA)
            executed = JointDelta(tuple(float(x) for x in noisy), a.gripper)
        res = env.step(executed)
        if res.success and success_step is None:
            success_step = len(frames)
        obs = res.obs
        if res.done:
            break
    rec = gate.EpisodeRecord(success=bool(res and res.success), done=bool(res and res.done), stages=stages,
                             actions=np.asarray(labels), regrasps=int(getattr(oracle, "regrasps", 0)),
                             success_step=success_step)
    ok, reasons = gate.check(rec)
    meta = {"task_id": task_id, "seed": int(seed), "dr": asdict(dr), "target": spec.target,
            "destination": spec.destination, "instruction": spec.instruction, "family": spec.family,
            "success": rec.success, "steps": len(frames), "regrasps": rec.regrasps, "dart_sigma": float(dart),
            "gate_ok": ok, "gate_reasons": reasons}
    return {"frames": frames, "record": rec, "meta": meta, "snapshot": snap, "ok": ok}


def build(tasks: list[str], seeds: list[int], dr_preset: str, out: str, dart: float = 0.0, slip: float = 0.0,
          frame_transform: FrameTransform | None = None, root: Path | None = None, verbose: bool = True) -> dict:
    setup_env()
    from rc.flywheel.sink import LeRobotSink
    from rc.oracle.oracle import ScriptedOracle
    from rc.sim.mockcell import MockCell

    root = Path(root) if root else store() / "lerobot" / out
    env = MockCell(width=IMG_W, height=IMG_H, slip_prob=slip)
    oracle = ScriptedOracle()
    sink = LeRobotSink(out, with_ghost=frame_transform is not None, root=root)
    snap_dir = sink.root / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    stats = {"kept": 0, "rejected": 0, "frames": 0, "by_task": {}}
    t0 = time.time()
    for task in tasks:
        kept = 0
        for seed in seeds:
            rng = np.random.default_rng([seed, TASK_IDS.index(task) if task in TASK_IDS else 0, 99])
            dr = make_dr(dr_preset, seed, rng)
            ep = run_episode(env, oracle, task, seed, dr, dart=dart, frame_transform=frame_transform, rng=rng)
            if not ep["ok"]:
                stats["rejected"] += 1
                if verbose:
                    print(f"  reject {task} seed {seed}: {ep['meta']['gate_reasons']}", flush=True)
                continue
            snap_path = snap_dir / f"ep_{sink.n:06d}.pkl"
            snap_path.write_bytes(ep["snapshot"])
            ep["meta"]["snapshot"] = str(snap_path.relative_to(sink.root))
            sink.add_episode(ep["frames"], ep["meta"])
            kept += 1
            stats["kept"] += 1
            stats["frames"] += len(ep["frames"])
        stats["by_task"][task] = kept
        if verbose:
            print(f"{task}: kept {kept}/{len(seeds)}  ({time.time() - t0:.0f}s)", flush=True)
    sink.finalize()
    env.close()
    stats["root"] = str(sink.root)
    stats["wall_s"] = round(time.time() - t0, 1)
    return stats


def load_transform(spec: str | None) -> FrameTransform | None:
    if not spec:
        return None
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="all", help="'all' or comma-separated task ids")
    ap.add_argument("--seeds", default="0-49", help="e.g. 0-49 or 0,3,7")
    ap.add_argument("--dr", default="default", choices=sorted(DR_PRESETS))
    ap.add_argument("--out", required=True, help="dataset name under $RC_STORE/lerobot/")
    ap.add_argument("--dart", type=float, default=0.0, help="DART noise std on executed joint deltas (rad)")
    ap.add_argument("--slip", type=float, default=0.0, help="probability of an injected grasp slip")
    ap.add_argument("--transform", default=None, help="module:function frame_transform(obs, priv) -> {cam: img}")
    a = ap.parse_args(argv)
    tasks = list(TASK_IDS) if a.tasks == "all" else a.tasks.split(",")
    stats = build(tasks, parse_range(a.seeds), a.dr, a.out, dart=a.dart, slip=a.slip,
                  frame_transform=load_transform(a.transform))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
