"""Issue #68: structural speed flags of the teacher (default off). Engine-free except the last test."""
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from rc.oracle.fastener_teacher import Teacher, TeacherConfig

ROOT = Path(__file__).resolve().parents[1]


def test_defaults_off():
    c = TeacherConfig()
    assert c.transit_adaptive is False and c.carry_blend is False
    assert c.verify_skip is False and c.centre_overlap is False and c.look_tray_steps == 0


def test_vendored_copy_in_sync():
    src = (ROOT / "rc" / "oracle" / "fastener_teacher.py").read_text()
    ven = (ROOT / "submission" / "teacher" / "ghost" / "fastener_teacher.py").read_text()
    assert src.split("\n", 1)[1] in ven or src in ven


def _teacher(**cfg):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(**cfg)
    t.held, t.T_sp = None, None
    fx = types.SimpleNamespace(x=0.6, y=0.0, yaw=0.0, half_footprint=(0.125, 0.115), block_x=(-0.026, 0.125),
                               block_top_z=-0.187 + 0.115)
    tray = types.SimpleNamespace(kind="tray", top_z=-0.187 + 0.022)
    t.s = types.SimpleNamespace(table_z=-0.187, parts={}, fixture=fx, seats={"tray": tray})
    t.site_cmd = lambda: (np.array([0.3, -0.4, 0.2]), np.eye(3))
    return t


def test_transit_height_bounded():
    t = _teacher()
    assert t._transit_height(np.array([0.3, 0.4, 0.0]), 0.14) == pytest.approx(t.transit_z)   # off: fixed height
    t = _teacher(transit_adaptive=True)
    far = t._transit_height(np.array([0.3, -0.2, 0.0]), 0.14)        # path clear of the fixture and of parts
    over = t._transit_height(np.array([0.65, 0.0, 0.0]), 0.14)       # ends over the raised block
    assert far < over <= t.transit_z + 1e-9
    assert far >= t.s.table_z + t.cfg.transit_min - 1e-9
    assert over >= t.s.fixture.block_top_z + 0.14 + t.cfg.transit_clear - 1e-9


@pytest.mark.skipif(not os.environ.get("RC_ENGINE"), reason="needs RC_ENGINE (contestant-pack engine)")
def test_flags_on_truth_episode_succeeds():
    for p in (str(ROOT), str(ROOT / "tools"), str(ROOT / "submission" / "teacher")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import eval_teacher_submission as m
    m._init("truth", "", False, "official", False, "carry_blend=true,transit_adaptive=true,centre_overlap=true")
    r = m.run_one(("bolt_and_nut_to_fixture", 2300, False))
    assert r["success"] and r["steps"] < 420 and not r.get("protective_stop")
