"""Smoke tests for the privileged fastener teacher (needs RC_ENGINE; skipped without the engine)."""
from __future__ import annotations

import os

import pytest

pytest.importorskip("mujoco")


def _cell():
    from rc.sim.tabletop_env import TabletopCell, engine_root
    if not (engine_root() / "rc_engine").is_dir():
        pytest.skip("RC_ENGINE not set to the contestant pack's engine/ folder")
    return TabletopCell(render=False)


@pytest.mark.parametrize("task,seed", [("bolt_to_tray", 100), ("bolt_to_tray", 101),
                                       ("bolt_and_nut_to_fixture", 101)])
def test_teacher_solves_public_seed(task, seed):
    from rc.oracle.fastener_teacher import run_episode
    r = run_episode(_cell(), task, seed, nudge=True)
    assert r["error"] is None, r
    assert r["success"], r
    assert r["score"] >= 70.0


def test_gripper_calibration_monotonic():
    from rc.oracle.fastener_engine import EngineView
    cell = _cell()
    cell.reset("bolt_to_tray", 0)
    v = EngineView(cell.env)
    _g, gaps, _reach = v.grip_table
    assert gaps[-1] > 0.10 and gaps[0] < 0.005
    assert 0.0 <= v.grip_for_gap(0.03) < v.grip_for_gap(0.06) <= 1.0


def test_seed_parser():
    import importlib.util
    import pathlib
    spec = importlib.util.spec_from_file_location(
        "teacher_fastener", pathlib.Path(__file__).resolve().parents[1] / "tools" / "teacher_fastener.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.parse_seeds("0-2,7") == [0, 1, 2, 7]
