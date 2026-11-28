"""Issue #118: motion-speed flags of the teacher (defaults = the behaviour before). Engine-free except the last test."""
import dataclasses
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from rc.oracle.fastener_arm import ArmBase
from rc.oracle.fastener_geom import STEP_LIMIT, STEP_SAFE
from rc.oracle.fastener_teacher import SPEED_CFG, TeacherConfig

ROOT = Path(__file__).resolve().parents[1]


def test_defaults_unchanged():
    c = TeacherConfig()
    assert c.step_frac == 0.92 and c.v_free == 0.0 and c.grasp_settle == 0.002
    assert c.look_steps_cam == 12 and c.post_release_hold == 6 and c.tray_release_wait == 6
    assert c.probe_settle == 10 and c.centre_overlap is False and c.look_tray_steps == 0 and c.tray_drop == 0.0
    assert c.flange_vmax == 0.50
    assert ArmBase.step_safe is STEP_SAFE


def test_speed_cfg_names_real_fields():
    kinds = {f.name: type(f.default) for f in dataclasses.fields(TeacherConfig)}
    over = dict(kv.split("=", 1) for kv in SPEED_CFG.split(","))
    assert set(over) <= set(kinds)
    from rc.oracle.fastener_teacher import SPEED_CFG_FULL
    assert set(dict(kv.split("=", 1) for kv in SPEED_CFG_FULL.split(","))) <= set(kinds)
    frac = float(over.get("step_frac", 0.92))
    # the policy wrapper clips at 0.999 x 0.05 rad: the speed bundle stays under it, the engine never clamps
    assert frac * float(np.max(STEP_LIMIT)) <= 0.999 * 0.05 + 1e-12 or float(np.max(STEP_LIMIT)) > 0.05
    assert float(over["flange_vmax"]) < 0.6       # the engine's protective stop


def test_vendored_copy_in_sync():
    for name in ("fastener_teacher.py", "fastener_arm.py"):
        src = (ROOT / "rc" / "oracle" / name).read_text()
        ven = (ROOT / "submission" / "teacher" / "ghost" / name).read_text()
        assert src.split("\n", 1)[1] in ven or src in ven


def test_step_safe_scales_step_toward():
    class _Lin(ArmBase):           # a linear 'arm': site position = first three joints, no rotation
        def fk(self, q):
            return np.array(q[:3], float), np.eye(3)

        def jac(self):
            J = np.zeros((6, 6))
            J[:3, :3] = np.eye(3)
            J[3:, 3:] = np.eye(3)
            return J
    arm = _Lin()
    q = np.zeros(6)
    dq0, _, _ = arm.step_toward(q, np.array([1.0, 0, 0]), np.eye(3), vmax=100.0, wmax=1.0)
    arm.step_safe = 0.99 * STEP_LIMIT
    dq1, _, _ = arm.step_toward(q, np.array([1.0, 0, 0]), np.eye(3), vmax=100.0, wmax=1.0)
    assert abs(dq0[0]) == pytest.approx(float(STEP_SAFE[0]), rel=1e-6)
    assert abs(dq1[0]) == pytest.approx(0.99 * float(STEP_LIMIT[0]), rel=1e-6)


@pytest.mark.skipif(not os.environ.get("RC_ENGINE"), reason="needs RC_ENGINE (contestant-pack engine)")
def test_speed_bundle_truth_episode_faster():
    for p in (str(ROOT), str(ROOT / "tools"), str(ROOT / "submission" / "teacher")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import eval_teacher_submission as m
    from rc.oracle.fastener_teacher import SPEED_CFG_FULL
    m._init("truth", "", False, "official", False, SPEED_CFG_FULL)
    r = m.run_one(("bolt_to_tray", 8101, False))
    assert r["success"] and r["steps"] < 110 and not r.get("protective_stop")
