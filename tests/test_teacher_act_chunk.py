"""TeacherConfig.act_chunk (action_chunk answers in free-space moves) and act_call_cap_s (per-call compute cap) of the
judge-time wrapper (submission/teacher/policy/teacher.py)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submission" / "teacher"
sys.path.insert(0, str(SUB))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


def _engine():
    try:
        from rc.sim.tabletop_env import TabletopCell
        TabletopCell(render=False).reset("bolt_to_tray", 0)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"engine not available: {exc}")


def test_flags_default_off():
    from ghost.fastener_teacher import TeacherConfig
    c = TeacherConfig()
    assert c.act_chunk == 1 and c.act_call_cap_s == 0.0


def test_act_chunk_cuts_calls_only_in_free_phases():
    """A public episode with act_chunk=16 succeeds with fewer /act calls than steps; every chunk is 2..16 valid
    joint_delta elements; phases outside CHUNK_PHASES (descend, close, insert, release, probes, looks...) are still
    answered one step per call."""
    _engine()
    import eval_teacher_submission as E
    import policy.teacher as PT
    sent = []
    real_act = PT.TeacherPolicy.act

    def spy(self, obs):
        a = real_act(self, obs)
        sent.append(a)
        return a
    try:
        PT.TeacherPolicy.act = spy
        E._init("truth", "", False, "official", cfg="act_chunk=16")
        r = E.run_one(("bolt_to_tray", 100, True))
    finally:
        PT.TeacherPolicy.act = real_act
        E._apply_cfg("")
    assert r.get("success"), r
    st = r["act_stats"]
    assert st["chunks"] > 0 and r["act_calls"] < r["steps"], st
    for a in sent:
        items = a["actions"] if a["type"] == "action_chunk" else [a]
        assert 1 <= len(items) <= 16 and (a["type"] == "joint_delta" or len(items) >= 2)
        for it in items:
            assert set(it) == {"type", "values", "gripper"} and it["type"] == "joint_delta"
            assert all(abs(v) <= 0.05 for v in it["values"]) and 0.0 <= it["gripper"] <= 1.0
    for kind, (steps, calls) in st["phase"].items():
        if kind not in PT.CHUNK_PHASES:
            assert steps == calls, (kind, steps, calls)


def test_act_call_cap_holds_then_hands_over(monkeypatch):
    """act_call_cap_s: a call whose compute passes the cap answers a hold at once; the finished work answers a later
    call, and the episode still succeeds."""
    _engine()
    import eval_teacher_submission as E
    from ghost import controller as GC
    real, slow = GC.TeacherController.step, []

    def step(self, state, view):
        if self.n == 30 and not slow:
            slow.append(1)
            time.sleep(0.6)
        return real(self, state, view)

    monkeypatch.setattr(GC.TeacherController, "step", step)
    try:
        E._init("truth", "", False, "official", cfg="act_call_cap_s=0.2")
        r = E.run_one(("bolt_to_tray", 100, True))
    finally:
        E._apply_cfg("")
    assert slow and r.get("success"), r
    assert r["act_stats"].get("cap_fires") == 1, r["act_stats"]
    assert r["act_ms_max"] < 590, r["act_ms_max"]
