"""Chain flywheel rounds: rollouts -> recovery -> aggregate -> fine-tune -> next round.

Local by default (MockCell + ACT on MPS). On the day the same loop runs against rc_engine, with the
fine-tune step queued to Modal through the portal for SmolVLA / pi0.5.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from rc.common.paths import data_dir, runs_dir
from rc.flywheel.round import RoundConfig, append_ledger, guild_allocation, run_round
from rc.flywheel.sink import LeRobotSink


def _env_factory():
    """MockCell, or RC_ENV=module:Factory (rc.sim.rc_engine_env:RcEngineEnv for the official engine)."""
    import importlib
    import os
    spec = os.environ.get("RC_ENV", "")
    if spec and spec != "rc.sim.mockcell:MockCell":
        mod, fn = spec.split(":")
        return getattr(importlib.import_module(mod), fn)()
    from rc.sim.mockcell import MockCell
    return MockCell()


def _oracle_factory():
    from rc.oracle.oracle import ScriptedOracle
    return ScriptedOracle()


def aggregate(roots: list[str], out_name: str) -> str:
    from lerobot.datasets.aggregate import aggregate_datasets
    roots = [r for r in roots if r and Path(r, "meta", "info.json").exists()]
    out = data_dir("agg") / out_name
    if out.exists():
        shutil.rmtree(out)
    aggregate_datasets(repo_ids=[f"local/{Path(r).name}" for r in roots], aggr_repo_id=f"local/{out_name}",
                       roots=[Path(r) for r in roots], aggr_root=out)
    return str(out)


def make_weights(student_dir: str, checkpoint: str, out: Path) -> str:
    """New weights dir = the previous one's config/perception assets + the new VLA checkpoint."""
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(student_dir, out, ignore=shutil.ignore_patterns("policy"))
    shutil.copytree(checkpoint, out / "policy")
    return str(out)


def flywheel_loop(name: str, base: str, student_dir: str, rounds: int, tasks: list[str], episodes: int,
                  train_steps: int, backbone: str = "act", views_backend: str = "gt", recap: bool = False,
                  student_perception: str = "policy") -> list[dict]:
    from rc.flywheel.round import InProcessStudent
    from rc.train.train import TrainSpec, run

    history, roots = [], [base]
    success = {t: 0.5 for t in tasks}
    for r in range(1, rounds + 1):
        cfg = RoundConfig(name=name, round=r, tasks=tasks, alloc=guild_allocation(success, episodes), recap=recap)
        student = InProcessStudent(student_dir, perception=student_perception)
        from rc.flywheel.views import GhostViewMaker
        summary = run_round(cfg, _env_factory, _oracle_factory, student,
                            lambda n: LeRobotSink(n, with_ghost=True),
                            views_factory=lambda: GhostViewMaker(backend=views_backend, seed=r))
        success = summary["student_success"]
        roots += [summary["datasets"]["dagger"], summary["datasets"]["recovery"], summary["datasets"].get("recap", "")]
        agg = aggregate(roots, f"{name}_r{r}_agg")
        out = runs_dir("flywheel", name, f"r{r}_train")
        res = run(TrainSpec(backbone=backbone, dataset_root=agg, dataset_repo_id=f"local/{name}_r{r}_agg",
                            views="ghost", steps=train_steps, init_from=str(Path(student_dir) / "policy"),
                            output_dir=str(out)))
        if res.get("checkpoint"):
            student_dir = make_weights(student_dir, res["checkpoint"], runs_dir("flywheel", name) / f"weights_r{r}")
        summary["train"] = res
        summary["student_after"] = student_dir
        append_ledger(summary)
        history.append(summary)
        print(json.dumps({k: summary[k] for k in ("round", "student_success_mean", "dagger_frames", "recoveries",
                                                   "human_labels")}))
    return history
