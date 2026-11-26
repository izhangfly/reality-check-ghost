"""The GHOST flywheel: automatic, human-free correction rounds (SimPT-style, arXiv 2610.29161).

One round:
  1. The current student (the judged RCPolicy, in-process, same code path as the container) drives every
     (task, seed) in the round's allocation. The privileged oracle labels EVERY state the student visits
     (DAgger); the first time each progress-graph stage is reached the sim state is snapshotted.
  2. On failure (timeout or a stall with no stage progress), recovery starts from the MOST ADVANCED stage
     snapshot and falls back to earlier ones until the oracle succeeds; that recovery is saved as an episode.
  3. Per-task student success decides the next round's allocation (GUILD-style: weakest families get more).
  4. Datasets are aggregated with everything so far and the student is fine-tuned from its last checkpoint.
  5. The round is appended to the ledger and posted to the portal (human_labels = 0, always).

    python -m rc.flywheel.round --base <dataset_root> --student <weights_dir> --rounds 2 --tasks all
"""
from __future__ import annotations

import argparse
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from rc.common.paths import runs_dir, setup_env
from rc.common.types import (EPISODE_STEPS, TASK_IDS, DRConfig, EnvAdapter, JointDelta, Oracle, SimObs,
                             obs_to_envelope, validate_action)


@dataclass
class RoundConfig:
    name: str = "fw"
    round: int = 1
    tasks: list[str] = field(default_factory=lambda: list(TASK_IDS))
    alloc: dict[str, int] = field(default_factory=dict)   # task -> episodes this round
    seed_base: int = 100_000
    stall_steps: int = 60
    dr_strength: float = 1.0
    hidden_task_frac: float = 0.25                          # send task_id "hidden" sometimes, like the judge
    max_recovery_tries: int = 3
    recap: bool = False                                     # RECAP-lite: also keep the student's own actions, tagged
    recap_lookahead: int = 40                               # steps within which progress makes an action "good"


@dataclass
class EpisodeLog:
    task_id: str
    seed: int
    success: bool
    steps: int
    stages_reached: int
    failure: str = ""
    dagger_frames: int = 0
    recovery_from_stage: int | None = None
    recovery_success: bool | None = None


def guild_allocation(success: dict[str, float], total: int, floor: int = 2) -> dict[str, int]:
    """More episodes where the student is weakest; every task keeps a floor."""
    tasks = list(success)
    need = np.array([max(0.05, 1.0 - success[t]) for t in tasks])
    raw = floor + (total - floor * len(tasks)) * need / need.sum()
    alloc = {t: int(round(r)) for t, r in zip(tasks, raw)}
    return alloc


class InProcessStudent:
    """The judged policy class, called with real /act envelopes (same path as the container)."""

    def __init__(self, weights_dir: str, perception: str = "policy"):
        import os
        os.environ["RC_WEIGHTS_DIR"] = str(weights_dir)
        from rc.policy.main import RCPolicy
        self.policy = RCPolicy()
        self.policy.load()
        self.perception = perception        # "policy": the package's own perception; "gt": sim truth (ghost)

    def attach(self, env: EnvAdapter) -> None:
        """With perception="gt", paint the student's views from sim truth exactly like the training views
        (rc.runner.practice.gt_grounding_fn, ghost mode), so the round measures the policy, not perception."""
        if self.perception == "gt":
            from rc.runner.practice import gt_grounding_fn
            self.policy.grounding_override = gt_grounding_fn(env, "ghost")

    def act(self, envelope: dict) -> list[JointDelta]:
        return validate_action(self.policy.act(envelope))


def _frame(obs: SimObs, label: JointDelta, stage: int, joint_cmd: np.ndarray, extra: dict | None = None) -> dict:
    vals = np.asarray(label.values, dtype=np.float32)
    return {
        "images": {**obs.images, **(extra or {})},
        "state": obs.proprio.vector(),
        "action": np.concatenate([joint_cmd + vals, [label.gripper]]).astype(np.float32),
        "action_delta": np.concatenate([vals, [label.gripper]]).astype(np.float32),
        "stage": int(stage),
        "task": obs.instruction,
        "_q": np.asarray(joint_cmd, dtype=np.float32),
    }


def _joint_cmd(env: EnvAdapter, obs: SimObs) -> np.ndarray:
    q = getattr(env, "joint_command", None)
    if callable(q):
        return np.asarray(q(), dtype=np.float32)
    return np.asarray(obs.proprio.joint_pos, dtype=np.float32)


def rollout(env: EnvAdapter, oracle: Oracle, student, task_id: str, seed: int, dr: DRConfig,
            hidden: bool, stall_steps: int, views=None) -> tuple[EpisodeLog, list[dict], dict[int, bytes]]:
    obs = env.reset(task_id, seed, dr)
    spec = env.privileged().spec
    oracle.reset(env, spec)
    episode_id = f"fw-{uuid.uuid4().hex[:10]}"
    if views is not None:
        views.reset(episode_id)
    frames: list[dict] = []
    snaps: dict[int, bytes] = {}
    best_stage, last_progress, success, step = 0, 0, False, 0
    snaps[0] = env.snapshot()
    while step < EPISODE_STEPS:
        chunk = student.act(obs_to_envelope(obs, episode_id, hidden_task=hidden))
        for a in chunk:
            label = oracle.act(env)                      # expert label at the state the STUDENT reached
            extra = views(obs, env) if views is not None else None
            frames.append(_frame(obs, label, env.privileged().stage_index, _joint_cmd(env, obs), extra))
            frames[-1]["_exec"] = a
            res = env.step(a)
            obs, step = res.obs, step + 1
            si = env.privileged().stage_index
            if si > best_stage:
                best_stage, last_progress = si, step
                snaps.setdefault(si, env.snapshot())
            if res.success:
                success = True
            if res.done or step >= EPISODE_STEPS:
                break
        if success or step >= EPISODE_STEPS or step - last_progress > stall_steps:
            break
    failure = "" if success else ("stall" if step - last_progress > stall_steps else "timeout")
    log = EpisodeLog(task_id, seed, success, step, best_stage, failure, dagger_frames=len(frames))
    if frames:
        frames[-1]["_success"] = success
    return log, frames, snaps


def recap_frames(frames: list[dict], lookahead: int = 40) -> list[dict]:
    """The student's EXECUTED actions, tagged good if the progress-graph stage advanced within `lookahead`
    steps (or the episode succeeded), else bad. RECAP-lite advantage = short-horizon stage progress."""
    if not frames:
        return []
    stages = [f["stage"] for f in frames]
    success = bool(frames[-1].get("_success"))
    out = []
    for i, f in enumerate(frames):
        a = f.get("_exec")
        if a is None:
            continue
        future = stages[i + 1:i + 1 + lookahead]
        good = success or (bool(future) and max(future) > stages[i])
        vals = np.asarray(a.values, dtype=np.float32)
        g = dict(f)
        g["action"] = np.concatenate([f["_q"] + vals, [a.gripper]]).astype(np.float32)
        g["action_delta"] = np.concatenate([vals, [a.gripper]]).astype(np.float32)
        g["quality"] = "good" if good else "bad"
        out.append(g)
    return out


def recover(env: EnvAdapter, oracle: Oracle, snaps: dict[int, bytes], max_tries: int,
            views=None) -> tuple[int | None, list[dict]]:
    """SimPT recovery: most advanced snapshot first, then earlier ones."""
    for stage in sorted(snaps, reverse=True)[:max_tries]:
        env.restore(snaps[stage])
        oracle.reset(env, env.privileged().spec)
        frames, ok = [], False
        obs = env.observe()
        if views is not None:
            views.reset(f"rec-{uuid.uuid4().hex[:10]}")
        for _ in range(EPISODE_STEPS):
            label = oracle.act(env)
            extra = views(obs, env) if views is not None else None
            frames.append(_frame(obs, label, env.privileged().stage_index, _joint_cmd(env, obs), extra))
            res = env.step(label)
            obs = res.obs
            if res.success:
                ok = True
                break
            if res.done:
                break
        if ok:
            return stage, frames
    return None, []


def run_round(cfg: RoundConfig, env_factory: Callable[[], EnvAdapter], oracle_factory: Callable[[], Oracle],
              student, sink_factory: Callable[[str], object], views_factory: Callable[[], object] | None = None) -> dict:
    from rc.robust.battery import training_dr

    env, oracle = env_factory(), oracle_factory()
    if hasattr(student, "attach"):
        student.attach(env)
    views = views_factory() if views_factory else None
    rng = np.random.default_rng(cfg.round)
    logs: list[EpisodeLog] = []
    dagger = sink_factory(f"{cfg.name}_r{cfg.round}_dagger")
    recov = sink_factory(f"{cfg.name}_r{cfg.round}_recovery")
    recap = sink_factory(f"{cfg.name}_r{cfg.round}_recap") if cfg.recap else None
    if cfg.recap:                                            # expert-labelled data is always "good"
        dagger.quality = recov.quality = "good"
    t0 = time.time()
    for task in cfg.tasks:
        for i in range(cfg.alloc.get(task, 4)):
            seed = cfg.seed_base + cfg.round * 1000 + i
            dr = training_dr(seed, cfg.dr_strength)
            log, frames, snaps = rollout(env, oracle, student, task, seed, dr,
                                         hidden=bool(rng.random() < cfg.hidden_task_frac),
                                         stall_steps=cfg.stall_steps, views=views)
            if frames:
                dagger.add_episode(frames, {"task_id": task, "seed": seed, "kind": "dagger", "round": cfg.round})
                if recap is not None:
                    rf = recap_frames(frames, cfg.recap_lookahead)
                    recap.add_episode(rf, {"task_id": task, "seed": seed, "kind": "recap", "round": cfg.round,
                                           "good": sum(f["quality"] == "good" for f in rf), "n": len(rf)})
            if not log.success:
                stage, rframes = recover(env, oracle, snaps, cfg.max_recovery_tries, views=views)
                log.recovery_from_stage, log.recovery_success = stage, bool(rframes)
                if rframes:
                    recov.add_episode(rframes, {"task_id": task, "seed": seed, "kind": "recovery",
                                                "from_stage": stage, "round": cfg.round})
            logs.append(log)
    dagger.finalize()
    recov.finalize()
    if recap is not None:
        recap.finalize()
    per_task = {}
    for t in cfg.tasks:
        ls = [l for l in logs if l.task_id == t]
        per_task[t] = round(sum(l.success for l in ls) / max(1, len(ls)), 3)
    summary = {
        "name": cfg.name, "round": cfg.round, "student_success": per_task,
        "student_success_mean": round(float(np.mean(list(per_task.values()))), 3),
        "episodes": len(logs), "dagger_frames": sum(l.dagger_frames for l in logs),
        "recoveries": sum(1 for l in logs if l.recovery_success),
        "human_labels": 0, "wall_s": round(time.time() - t0, 1),
        "datasets": {"dagger": str(getattr(dagger, "root", "")), "recovery": str(getattr(recov, "root", "")),
                     "recap": str(getattr(recap, "root", "")) if recap is not None else ""},
        "episodes_log": [asdict(l) for l in logs],
    }
    return summary


def append_ledger(summary: dict) -> Path:
    led = runs_dir("flywheel", summary["name"]) / "ledger.jsonl"
    with led.open("a") as f:
        f.write(json.dumps({k: v for k, v in summary.items() if k != "episodes_log"}) + "\n")
    try:
        from rc.portal_client.client import PortalClient
        PortalClient.from_env().create_round(n=summary["round"], success_after=summary["student_success"],
                                             human_labels=0, notes=json.dumps({k: summary[k] for k in (
                                                 "dagger_frames", "recoveries", "episodes", "wall_s")}))
    except Exception as exc:
        print(f"[flywheel] portal post skipped: {exc}")
    return led


def main() -> None:
    setup_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="fw")
    ap.add_argument("--base", required=True, help="base LeRobot dataset root (oracle demos)")
    ap.add_argument("--student", required=True, help="weights dir of the current student (config.json + policy/)")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--episodes", type=int, default=40, help="episodes per round across tasks")
    ap.add_argument("--train-steps", type=int, default=1500)
    ap.add_argument("--backbone", default="act")
    ap.add_argument("--views-backend", default="gt", choices=["gt", "sam3", "color"])
    ap.add_argument("--recap", action="store_true", help="RECAP-lite quality tags (language backbones only)")
    ap.add_argument("--env", default="", help="module:Factory of an EnvAdapter (sets RC_ENV; default MockCell)")
    ap.add_argument("--student-perception", default="policy", choices=["policy", "gt"],
                    help="gt: the student sees sim-truth ghost views (matches practice --gt-grounding)")
    a = ap.parse_args()
    if a.env:
        import os
        os.environ["RC_ENV"] = a.env
    from rc.flywheel.pipeline import flywheel_loop
    tasks = list(TASK_IDS) if a.tasks == "all" else a.tasks.split(",")
    flywheel_loop(a.name, a.base, a.student, a.rounds, tasks, a.episodes, a.train_steps, a.backbone,
                  views_backend=a.views_backend, recap=a.recap, student_perception=a.student_perception)


if __name__ == "__main__":
    main()
