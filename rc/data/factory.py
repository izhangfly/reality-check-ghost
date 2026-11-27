"""Data factory: roll the scripted oracle in MockCell (optionally with DART noise) and write the
successful, gate-passing episodes as a LeRobot v3 dataset.

    python -m rc.data.factory --tasks all --seeds 0-49 --dr default --out <name> [--dart 0.01] [--slip 0.3] [--workers 8]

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
    # "default" with camera geometry pushed past the forecaster's test range (camera_pose 1.0 = +-2 cm / +-3 deg):
    # camera pose/FOV were the painted policy's biggest sensitivities in rehearsal (26 Nov)
    "camera": dict(light=0.5, texture=0.5, camera_pose=1.5, camera_fov=1.0, friction=0.5, table_height=0.5,
                   image_noise=0.3),
}


def make_dr(preset: str, seed: int, rng: np.random.Generator) -> DRConfig:
    kw = dict(DR_PRESETS[preset])
    if preset in ("default", "strong", "camera"):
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


def make_env(env_spec: str | None, slip: float = 0.0):
    """MockCell by default; `module:Factory` (e.g. rc.sim.rc_engine_env:RcEngineEnv) for the official engine."""
    if not env_spec or env_spec == "rc.sim.mockcell:MockCell":
        from rc.sim.mockcell import MockCell
        return MockCell(width=IMG_W, height=IMG_H, slip_prob=slip)
    mod, fn = env_spec.split(":")
    return getattr(importlib.import_module(mod), fn)()


def build(tasks: list[str], seeds: list[int], dr_preset: str, out: str, dart: float = 0.0, slip: float = 0.0,
          frame_transform: FrameTransform | None = None, root: Path | None = None, verbose: bool = True,
          env_spec: str | None = None) -> dict:
    setup_env()
    from rc.flywheel.sink import LeRobotSink
    from rc.oracle.oracle import ScriptedOracle

    root = Path(root) if root else store() / "lerobot" / out
    env = make_env(env_spec, slip)
    oracle = ScriptedOracle()
    import os
    sink = LeRobotSink(out, with_ghost=frame_transform is not None, root=root,
                       wrist_ghost=os.environ.get("RC_PAINT_WRIST") == "1")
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
    if hasattr(env, "close"):
        env.close()
    stats["root"] = str(sink.root)
    stats["wall_s"] = round(time.time() - t0, 1)
    return stats


def build_parallel(tasks: list[str], seeds: list[int], dr_preset: str, out: str, workers: int, dart: float = 0.0,
                   slip: float = 0.0, transform: str | None = None, env_spec: str | None = None) -> dict:
    """Shard the seeds over `workers` processes (each a normal single-process build into its own dataset),
    then aggregate into $RC_STORE/lerobot/<out> and merge the episodes_meta.jsonl / snapshot sidecars.
    Episodes are bit-identical to a serial build: every episode's RNG depends only on (task, seed)."""
    import os
    import shutil
    import subprocess
    import sys

    setup_env()
    final = store() / "lerobot" / out
    shard_root = store() / "lerobot" / "_shards" / out
    if final.exists():
        shutil.rmtree(final)
    shard_root.mkdir(parents=True, exist_ok=True)
    logs = Path(os.environ.get("RC_LOGS", str(store() / "logs")))
    logs.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    plan = {i: seeds[i::workers] for i in range(workers) if seeds[i::workers]}

    def complete(i: int) -> bool:
        """A shard is reusable if its last run finished (marker written by main) with the same seeds/settings."""
        mk = shard_root / f"s{i}" / "_complete.json"
        if not mk.exists():
            return False
        m = json.loads(mk.read_text())
        return (m.get("seeds") == plan[i] and m.get("tasks") == tasks and m.get("dr") == dr_preset
                and m.get("wrist", False) == (os.environ.get("RC_PAINT_WRIST") == "1"))

    def launch(i: int):
        d = shard_root / f"s{i}"
        if d.exists():
            shutil.rmtree(d)                       # partial shard from a crash: rebuild it
        cmd = [sys.executable, "-m", "rc.data.factory", "--tasks", ",".join(tasks), "--seeds",
               ",".join(map(str, plan[i])), "--dr", dr_preset, "--out", f"{out}__s{i}", "--root", str(d),
               "--dart", str(dart), "--slip", str(slip)]
        if transform:
            cmd += ["--transform", transform]
        if env_spec:
            cmd += ["--env", env_spec]
        fh = open(logs / f"factory_{out}_s{i}.log", "a")
        return subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT), fh

    def run(ids: list[int], at_once: int) -> dict[int, int]:
        codes, queue, live = {}, list(ids), []
        while queue or live:
            while queue and len(live) < at_once:
                i = queue.pop(0)
                live.append((i, *launch(i)))
            i, pr, fh = live.pop(0)
            codes[i] = pr.wait()
            fh.close()
        return codes

    todo = [i for i in plan if not complete(i)]
    reused = [i for i in plan if i not in todo]
    codes = run(todo, workers)
    failed = [i for i, c in codes.items() if c != 0]
    if failed:                                     # one retry, one at a time (crashes are usually memory)
        print(f"[factory] shards {failed} exited with {[codes[i] for i in failed]} (negative = killed by "
              f"signal); retrying them one at a time", file=sys.stderr, flush=True)
        codes.update(run(failed, 1))
        failed = [i for i in failed if codes[i] != 0]
    if failed:
        raise RuntimeError(f"factory shards {failed} failed twice (exit {[codes[i] for i in failed]}); logs in "
                           f"{logs}/factory_{out}_s*.log. Completed shards are kept: rerun the same command to resume.")
    procs = [(i, None, None) for i in plan]
    shards = [shard_root / f"s{i}" for i, _, _ in procs if (shard_root / f"s{i}" / "meta" / "info.json").exists()]
    from lerobot.datasets.aggregate import aggregate_datasets
    aggregate_datasets(repo_ids=[f"local/{out}__{p.name}" for p in shards], aggr_repo_id=f"local/{out}",
                       roots=shards, aggr_root=final)
    # sidecars: episode order after aggregation = shard order, so renumber with a running offset
    (final / "snapshots").mkdir(parents=True, exist_ok=True)
    stats = {"kept": 0, "rejected": 0, "frames": 0, "by_task": {}, "workers": workers, "reused_shards": reused,
             "built_shards": todo}
    with open(final / "episodes_meta.jsonl", "w") as out_meta:
        for p in shards:
            for line in open(p / "episodes_meta.jsonl"):
                m = json.loads(line)
                snap = m.get("snapshot")
                new = f"snapshots/ep_{stats['kept']:06d}.pkl"
                if snap and (p / snap).exists():
                    shutil.copyfile(p / snap, final / new)
                    m["snapshot"] = new
                out_meta.write(json.dumps(m) + "\n")
                stats["kept"] += 1
                stats["frames"] += int(m.get("steps", 0))
                stats["by_task"][m["task_id"]] = stats["by_task"].get(m["task_id"], 0) + 1
    stats["rejected"] = len(tasks) * len(seeds) - stats["kept"]
    shutil.rmtree(shard_root)
    stats["root"] = str(final)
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
    ap.add_argument("--workers", type=int, default=1, help="parallel processes (seeds sharded, then aggregated)")
    ap.add_argument("--env", default=None, help="module:Factory of an EnvAdapter (default MockCell); "
                                                "rc.sim.rc_engine_env:RcEngineEnv for the official engine")
    ap.add_argument("--root", default=None, help="dataset root (default $RC_STORE/lerobot/<out>)")
    ap.add_argument("--paint-wrist", action="store_true",
                    help="also paint the wrist view (adds observation.images.wrist_ghost; implies the ghost transform)")
    a = ap.parse_args(argv)
    if a.paint_wrist:
        import os
        os.environ["RC_PAINT_WRIST"] = "1"         # read by the transform and the sink; workers inherit it
        a.transform = a.transform or "rc.flywheel.views:factory_transform"
    tasks = list(TASK_IDS) if a.tasks == "all" else a.tasks.split(",")
    if a.workers > 1:
        stats = build_parallel(tasks, parse_range(a.seeds), a.dr, a.out, a.workers, dart=a.dart, slip=a.slip,
                               transform=a.transform, env_spec=a.env)
    else:
        stats = build(tasks, parse_range(a.seeds), a.dr, a.out, dart=a.dart, slip=a.slip,
                      frame_transform=load_transform(a.transform), root=Path(a.root) if a.root else None,
                      env_spec=a.env)
        if a.root:                                 # shard of a parallel build: mark it reusable
            import os
            Path(a.root, "_complete.json").write_text(json.dumps(
                {"seeds": parse_range(a.seeds), "tasks": tasks, "dr": a.dr, "kept": stats["kept"],
                 "wrist": os.environ.get("RC_PAINT_WRIST") == "1"}))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
