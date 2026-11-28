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
    _g, gaps, _reach, _obs = v.grip_table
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


def test_kit_table_matches_engine():
    """fastener_state.KIT (judge-safe copy) equals the engine's kit geometry."""
    _cell()
    from rc_engine.tasks.tabletop import KIT as ENGINE_KIT

    from rc.oracle.fastener_state import KIT
    for k, p in ENGINE_KIT.items():
        mine = KIT[k]
        for f in ("across_flats", "thickness", "hole", "outer_diameter", "diameter", "length", "head_height"):
            assert abs(getattr(mine, f) - getattr(p, f)) < 1e-4, (k, f)
        assert mine.shape == p.shape


def test_truth_state_and_custom_source():
    """The teacher runs from any StateSource; a pass-through wrapper of the truth gives the same result."""
    from rc.oracle.fastener_state import TruthSource
    from rc.oracle.fastener_teacher import run_episode

    class Wrapped:
        inhand_reliable = True

        def __init__(self, cell):
            self.t, self.hints = TruthSource(cell), []

        def observe(self, step):
            return self.t.observe(step)

        def hint(self, event, part, step):
            self.hints.append(event)

    cell = _cell()
    a = run_episode(cell, "bolt_to_tray", 102, nudge=True)
    b = run_episode(cell, "bolt_to_tray", 102, nudge=True, source=Wrapped)
    assert a["success"] and b["success"] and a["steps"] == b["steps"]


def test_runtime_modules_are_judge_safe():
    """fastener_state/geom/arm/teacher must import without MuJoCo, the engine or rc.sim (they ship in the policy)."""
    import subprocess
    import sys
    code = ("import sys; import rc.oracle.fastener_state, rc.oracle.fastener_geom, rc.oracle.fastener_arm, "
            "rc.oracle.fastener_teacher; bad = [m for m in sys.modules if m.split('.')[0] in "
            "('mujoco', 'rc_engine') or m.startswith(('rc.sim', 'rc.common'))]; print(bad); sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_noisy_source_runs():
    from rc.oracle.fastener_noisy import factory
    from rc.oracle.fastener_teacher import run_episode
    r = run_episode(_cell(), "bolt_to_tray", 101, nudge=True, source=factory(1.0))
    assert r["error"] is None and r["success"], r
