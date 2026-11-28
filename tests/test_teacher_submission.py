"""Judge-time teacher runtime (submission/teacher/ghost) against the engine: exact FK/IK steps, sane collisions,
gripper reading -> gap table, and the policy wrapper's contract on a sample observation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submission" / "teacher"
sys.path.insert(0, str(SUB))
sys.path.insert(0, str(ROOT))


def _engine():
    try:
        from rc.sim.tabletop_env import TabletopCell
        cell = TabletopCell(render=False)
        cell.reset("bolt_and_nut_to_fixture", 0)
        return cell
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"engine not available: {exc}")


def test_numpy_arm_matches_mujoco_arm():
    cell = _engine()
    from ghost.arm import NumpyArm
    from rc.oracle.fastener_engine import MujocoArm as Arm
    from rc.oracle.fastener_engine import EngineView
    v = EngineView(cell.env)
    ref, arm = Arm(v.model, v.site, v.robot_body, v.base), NumpyArm()   # both in the observation (base) frame
    rng = np.random.default_rng(1)
    q0 = v.target()
    for _ in range(50):
        q = q0 + rng.uniform(-0.6, 0.6, 6)
        p, R = ref.fk(q)
        p2, R2 = arm.fk(q)
        assert np.allclose(p, p2, atol=1e-9) and np.allclose(R, R2, atol=1e-9)
        tgt = p + rng.uniform(-0.05, 0.05, 3)
        dq1, *_ = ref.step_toward(q, tgt, R, 0.5, 2.0)
        dq2, *_ = arm.step_toward(q, tgt, R, 0.5, 2.0)
        assert np.allclose(dq1, dq2, atol=1e-6)


def test_collisions_agree_with_engine_mostly():
    cell = _engine()
    from ghost.arm import NumpyArm
    from rc.oracle.fastener_engine import MujocoArm as Arm
    from rc.oracle.fastener_engine import EngineView
    v = EngineView(cell.env)
    ref, arm = Arm(v.model, v.site, v.robot_body, v.base), NumpyArm()   # both in the observation (base) frame
    fp = cell.env.fixture_pose
    part_bodies = set(cell.env.part_body.values())
    rng = np.random.default_rng(2)
    agree = n = 0
    for _ in range(300):
        # site poses low over the table and fixture, pointing down
        x, y, z = rng.uniform(0.45, 0.95), rng.uniform(-0.3, 0.35), rng.uniform(0.08, 0.30)
        R = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])
        q, ok = arm.solve(v.target(), np.array([x, y, z]), R, iters=100)
        if not ok:
            continue
        hits = ref.collisions(cell.env.data, q, part_bodies)
        want = len(hits) > 0
        got = len(arm.collisions(q, (fp.x, fp.y, fp.yaw), gap=0.06)) > 0
        n += 1
        agree += int(want == got)
    assert n > 100 and agree / n > 0.85, (agree, n)


def test_gripper_tables_monotone():
    from ghost.runtime_view import RuntimeView
    rv = RuntimeView()
    gaps = [rv.gap_from_reading(r) for r in (0.1, 0.3, 0.5, 0.7, 0.9)]
    assert all(b > a for a, b in zip(gaps, gaps[1:]))
    assert abs(rv.grip_for_gap(rv.gap_from_reading(0.5)) - 0.5) < 0.02


def test_vendored_copies_in_sync():
    sys.path.insert(0, str(ROOT / "tools"))
    from build_teacher_submission import VENDOR, check_imports
    for src, dst in VENDOR.items():
        p = ROOT / src
        if not p.is_file():
            continue
        body = (SUB / "ghost" / dst).read_text().split("\n", 1)[1]
        assert body == p.read_text(), f"run: python tools/build_teacher_submission.py --sync ({src} changed)"
    import filecmp
    from build_teacher_submission import VENDOR_DIR_EXCLUDE, VENDOR_DIRS
    for src, dst in VENDOR_DIRS.items():
        if (ROOT / src).is_dir():
            cmp = filecmp.dircmp(ROOT / src, SUB / "ghost" / dst, ignore=["__pycache__", *VENDOR_DIR_EXCLUDE])
            assert not (cmp.left_only or cmp.right_only or cmp.diff_files), f"re-sync {src}"
    bad, _lazy = check_imports(SUB)
    assert not bad, bad


def test_policy_runs_on_truth_state():
    """The whole judge path (envelope -> TeacherPolicy -> clamped deltas -> engine) with truth state finishes
    a public episode (official action boundary)."""
    _engine()
    sys.path.insert(0, str(ROOT / "tools"))
    import eval_teacher_submission as E
    E._init("truth", "", False, "official")
    r = E.run_one(("bolt_to_tray", 100, True))
    assert r.get("success"), r


def test_policy_survives_odd_requests():
    """Warm-up without images, schema-v3 goal dict, missing proprio, a repeated step: always a valid action."""
    from policy.teacher import TeacherPolicy
    pol = TeacherPolicy()
    pol.load()
    reqs = [
        {"episode_id": "w", "step": 0},
        {"episode_id": "e", "step": 0, "task_id": "1", "instruction": "Put the bolt in the tray.",
         "goal": {"left": "", "right": "", "wrist": ""}, "images": {}, "proprio": {}},
        {"episode_id": "e", "step": 1, "proprio": {"joint_pos": [float("nan")] * 6, "gripper": "x"}},
        {"episode_id": "e", "step": 1, "proprio": {"joint_pos": [float("nan")] * 6, "gripper": "x"}},
        "not a dict",
    ]
    for r in reqs:
        a = pol.act(r)
        assert a["type"] == "joint_delta" and len(a["values"]) == 6 and 0.0 <= a["gripper"] <= 1.0
        assert all(abs(v) <= 0.15708 for v in a["values"])


def test_judge_robot_covers_teacher_robot_io():
    """Every robot method the vendored teacher calls exists on the judge-time robot (a missing one silently
    zeroes the submission: each act() would raise and hold)."""
    import re
    from ghost.robot import JudgeRobot
    used = set(re.findall(r"self\.r\.([a-z_]+)", (SUB / "ghost" / "fastener_teacher.py").read_text()))
    missing = [m for m in sorted(used) if not hasattr(JudgeRobot, m) and m not in ("pad_half", "arm")]
    assert not missing, missing


def test_teacher_exception_restarts_and_traces(monkeypatch, capsys):
    """RC_TEACHER_RESTART: an exception inside the teacher (its generator ends) no longer parks the arm for the
    rest of the episode; RC_GHOST_TRACE prints the scene line, the exception and roll-up lines for a public task."""
    _engine()
    sys.path.insert(0, str(ROOT / "tools"))
    import eval_teacher_submission as E
    import policy.teacher as PT
    from ghost import fastener_teacher as FT
    real, hit = FT.Teacher.order_goals, []      # outside do_goal's own try: ends the generator

    def boom(self, *a, **k):
        if not hit:
            hit.append(self.step)
            raise ValueError("injected")
        return real(self, *a, **k)

    monkeypatch.setattr(FT.Teacher, "order_goals", boom)
    monkeypatch.setattr(PT, "RESTART", True)
    monkeypatch.setattr(PT, "TRACE", True)
    E._init("truth", "", False, "official")
    r = E.run_one(("bolt_to_tray", 100, True))
    out = capsys.readouterr().out
    lines = [x for x in out.splitlines() if x.startswith("[ghost] ")]
    assert hit and r.get("success") and r["policy_errors"] == 1, r
    assert any(" SCENE " in x and "goals=" in x for x in lines) and any("EXC act ValueError: injected" in x for x in lines)
    assert len(lines) <= 16 and all(len(x) <= 900 for x in lines), len(lines)
    monkeypatch.setattr(PT, "RESTART", False)
    hit.clear()
    r0 = E.run_one(("bolt_to_tray", 100, True))
    assert hit and not r0.get("success")       # the old behaviour: one exception = a missed repetition
