"""The packed tools must report the engine profile they actually selected."""

from types import SimpleNamespace
import sys

import pytest

from tools import eval_fast, sweep_worker


def fake_evaluator(monkeypatch):
    env = SimpleNamespace(episode=None)
    cell = SimpleNamespace(env=env, evaluation=lambda: SimpleNamespace(
        violations=[], decoys_clear=True, order_ok=True, counted=0))
    evaluator = SimpleNamespace(_W={"cell": cell}, _apply_cfg=lambda _: None)

    def run_one(job):
        env.episode = SimpleNamespace(profile=evaluator._W["profile"])
        return {"task": job[0], "seed": job[1], "truth_goals": [], "profile_played": env.episode.profile}

    evaluator.run_one = run_one
    monkeypatch.setitem(sys.modules, "eval_teacher_submission", evaluator)
    monkeypatch.setitem(sys.modules, "eval_fast", eval_fast)
    eval_profile = object()
    variation = SimpleNamespace(eval_profile=lambda: eval_profile)
    monkeypatch.setitem(sys.modules, "rc_engine.tasks", SimpleNamespace(variation=variation))
    monkeypatch.setattr(eval_fast, "_JOB_CFG", {})
    monkeypatch.setattr(eval_fast, "_INFO", {"eval_fast": False, "pack": "test-pack"})
    monkeypatch.setattr(sweep_worker, "_PROF", {"test-pack": eval_profile})
    return evaluator, variation, eval_profile


@pytest.mark.parametrize("profile, expected", [("public", "public"), ("wide", "eval"), ("eval", "eval")])
@pytest.mark.parametrize("worker", ["packed", "sweep"])
def test_profile_alias_matches_played_scene(monkeypatch, profile, expected, worker):
    evaluator, variation, eval_profile = fake_evaluator(monkeypatch)
    if worker == "packed":
        row = eval_fast.worker_run(("scene", 7, False, "", profile, "A"))
    else:
        row = sweep_worker.worker_run(("test-pack", profile, "scene", 7))
    assert evaluator._W["profile"] == expected
    assert row["profile"] == profile
    assert row["profile_requested"] == profile
    assert row["profile_played"] == expected
    if worker == "sweep" and expected == "eval":
        assert variation._EVAL is eval_profile


@pytest.mark.parametrize("worker", ["packed", "sweep"])
def test_unknown_profile_is_rejected_before_episode(monkeypatch, worker):
    evaluator, _, _ = fake_evaluator(monkeypatch)

    def unexpected_run(job):
        pytest.fail("invalid profile reached the episode runner")

    evaluator.run_one = unexpected_run
    with pytest.raises(ValueError, match="unknown scene profile"):
        if worker == "packed":
            eval_fast.worker_run(("scene", 7, False, "", "evla", "A"))
        else:
            sweep_worker.worker_run(("test-pack", "evla", "scene", 7))


def test_packed_default_row_after_eval_row_does_not_inherit_profile(monkeypatch):
    fake_evaluator(monkeypatch)
    eval_row = eval_fast.worker_run(("scene", 7, False, "", "eval", "A"))
    default_row = eval_fast.worker_run(("scene", 8, False))
    assert eval_row["profile_played"] == "eval"
    assert default_row["profile_requested"] == default_row["profile_played"] == "public"
