"""Planner -> teacher goal conversion (submission/teacher/ghost/goals.py): the asked tray pose and the
bolt-through-washer dest reach the teacher's GoalState."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission" / "teacher"))

from ghost.goals import plan_goals  # noqa: E402


@dataclass
class _Part:
    kit_id: str
    shape: str
    pos: np.ndarray
    pose: str = "lying"
    material: str = ""
    confidence: float = 1.0

    def cls(self) -> str:
        return self.pose


@dataclass
class _Seat:
    xy: tuple
    top_z: float = 0.0


class _State:
    def __init__(self, parts: dict):
        self.parts = parts
        self.seats = {"tray": _Seat((0.52, 0.09)), "bore_m16": _Seat((0.60, 0.0)), "bore_m24": _Seat((0.60, 0.05)),
                      "bore_m30": _Seat((0.60, 0.10)), "hex_m24": _Seat((0.65, 0.0)), "hex_m30": _Seat((0.65, 0.05)),
                      "hex_m36": _Seat((0.65, 0.10))}


def test_standing_pose_reaches_teacher():
    st = _State({"p0": _Part("bolt_m16x50", "bolt", np.array([0.75, -0.2, 0.0]))})
    goals, _ordered, _notes = plan_goals("Stand the bolt on its head in the tray.", st)
    assert [(g.part, g.seat, g.pose) for g in goals] == [("p0", "tray", "standing")]


def test_plain_tray_goal_has_no_pose():
    st = _State({"p0": _Part("bolt_m16x50", "bolt", np.array([0.75, -0.2, 0.0]))})
    goals, _ordered, _notes = plan_goals("Put the bolt in the tray.", st)
    assert [(g.part, g.seat, g.pose) for g in goals] == [("p0", "tray", "")]


def test_bolt_through_washer():
    st = _State({"w": _Part("washer_m33", "washer", np.array([0.75, -0.25, 0.0])),
                 "b": _Part("bolt_m30x100", "bolt", np.array([0.80, -0.10, 0.0]))})
    goals, _ordered, _notes = plan_goals(
        "Lay the washer over the largest hole, then insert the bolt through it into the hole.", st)
    got = {(g.part, g.seat, g.on) for g in goals}
    assert ("w", "bore_m30", "") in got and ("b", "bore_m30", "w") in got
