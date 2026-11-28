"""Size by touch and the platform-aware grasp check (numpy only: a fake robot feeds gripper readings)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from rc.oracle.fastener_state import KIT, PartState
from rc.oracle.fastener_teacher import SIM_EMPTY_READING, TOUCH_GAP, Teacher, TeacherConfig


class _Robot:
    """Engine-like gripper: free-motion reading == command, gap from a linear stand-in of the calibration."""

    def __init__(self, reading: float):
        self.reading = reading
        self.arm = None

    def gripper_obs(self) -> float:
        return self.reading

    def grip_for_gap(self, gap: float) -> float:          # 127 mm open at 1.0, 0 at 0.1 (engine-like)
        return float(np.clip(0.1 + gap / 0.1411, 0.0, 1.0))

    def gap(self) -> float:
        return (self.reading - 0.1) * 0.1411


def _teacher(kit: str, reading: float, platform: str, empty: float = SIM_EMPTY_READING) -> Teacher:
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig()
    t.r = _Robot(reading)
    t.platform = platform
    t.empty_reading = empty
    t.step = 0
    t.grasp_kind = ""
    t.trace = SimpleNamespace(events=[])
    t.s = SimpleNamespace(parts={"p": PartState("p", kit, np.zeros(3), np.eye(3))})
    return t


def test_real_gripper_readings_count_as_held():
    # full closes in the organisers' real dataset (notes/REAL_DATA_CHECK.md): the old gap band rejected all three
    for kit, reading in (("nut_m30", 0.308), ("bolt_m30x100", 0.203), ("washer_m33", 0.40)):
        assert _teacher(kit, reading, "real", empty=0.01).grasped("p"), kit


def test_empty_close_is_a_miss_on_both_platforms():
    assert not _teacher("nut_m30", SIM_EMPTY_READING, "sim").grasped("p")
    assert not _teacher("nut_m30", 0.01, "real", empty=0.01).grasped("p")


def test_engine_readings_count_as_held():
    for (kit, kind), gap in TOUCH_GAP.items():
        if kind == "head" or gap < 0.002:
            continue
        t = _teacher(kit, 0.0, "sim")
        t.r.reading = t.r.grip_for_gap(gap)
        assert t.grasped("p"), kit


def test_touch_table_separates_sizes_within_a_shape():
    # a mismatch needs |reading - wanted| > touch_tol and the other kit nearer by 2 mm: neighbours must be further apart
    for shape in ("bolt", "nut", "washer"):
        gaps = sorted(g for (kid, kind), g in TOUCH_GAP.items() if KIT[kid].shape == shape and kind != "head")
        assert min(np.diff(gaps)) > TeacherConfig().touch_tol + 0.002, shape
