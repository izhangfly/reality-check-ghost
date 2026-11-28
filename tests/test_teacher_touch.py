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


def _soft(kit: str, gap_read: float, label: str | None = None) -> Teacher:
    """A sim teacher right after a soft close (#43) on `label` (default: the kit itself), reading `gap_read`."""
    t = _teacher(label or kit, 0.0, "sim")
    k = KIT[label or kit]
    cfg = t.cfg
    t._soft_gap = (k.width - cfg.soft_close_depth) if k.shape == "washer" else (k.width - cfg.soft_close_nut)
    t._soft_close = t.r.grip_for_gap(t._soft_gap)
    t.r.reading = t.r.grip_for_gap(gap_read)
    t.touch_log, t.touch_kit = [], {}
    return t


# issue #77, sim readings of the right part under the soft close (tools/teacher_touch_cal.py, cov3_* tray tasks)
SOFT_READ = {"nut_m12": 0.01238, "washer_m12": 0.01645, "washer_m16": 0.02252, "washer_m20": 0.02957}


def test_soft_close_reading_of_the_right_part_is_not_a_mismatch():
    for kit, gap in SOFT_READ.items():
        assert _soft(kit, gap).touch_mismatch("p", kit) is None, kit


def test_soft_close_without_the_model_rejects_the_right_part():
    # the bug: the full-close table reads the M12 nut as an M16, the M12 washer as an M16, the M16 washer as an M20
    for kit, gap in SOFT_READ.items():
        t = _soft(kit, gap)
        t.cfg.touch_soft_model = False
        if kit != "washer_m20":
            assert t.touch_mismatch("p", kit) is not None, kit


def test_soft_close_still_catches_a_clearly_bigger_part():
    # aimed at an M12 washer (soft target 16 mm) but squeezing an M20 / M33 washer: the part holds the pads wider
    for big in ("washer_m20", "washer_m33"):
        t = _soft("washer_m12", TOUCH_GAP[(big, "")])
        assert t.touch_mismatch("p", "washer_m12") == big, big


def test_soft_hold_check_tells_a_held_small_part_from_an_empty_soft_close():
    # sim, truth path (issue #77): held M12 nut 12.38 mm / M12 washer 16.45 mm vs empty 12.00 / 16.00 (the target)
    for kit, held in (("nut_m12", 0.01238), ("washer_m12", 0.01645)):
        t = _soft(kit, held)
        t.cfg.soft_hold_check = True
        assert t.grasped("p"), kit
        t.r.reading = t.r.grip_for_gap(t._soft_gap)
        assert not t.grasped("p"), kit
        t.cfg.soft_hold_check = False
        assert t.grasped("p"), kit          # the old band: an empty soft close passes as held


# hc-touch (touch_v2): sim readings under the soft close, true state: a bigger part than the one aimed at reads the
# soft target too, but squeezed further past first contact (target +0.80..+1.44 mm vs +0.24..+0.58 for the right part)
SOFT_BIGGER = (("washer_m16", "washer_m20", 0.02333),)


def test_touch_v2_soft_close_catches_the_next_bigger_washer():
    for want, big, gap in SOFT_BIGGER:
        t = _soft(want, gap)
        t.cfg.touch_v2 = False
        assert t.touch_mismatch("p", want) is None, want           # v1: indistinguishable, a decoy passes
        t.cfg.touch_v2 = True
        assert t.touch_mismatch("p", want) == big, want


def test_touch_v2_keeps_the_right_part_under_the_soft_close():
    # camera re-grasp of the right M20 washer: soft target +0.93 mm (v4_11 s2201)
    for kit, gap in list(SOFT_READ.items()) + [("washer_m20", 0.02993)]:
        t = _soft(kit, gap)
        t.cfg.touch_v2 = True
        assert t.touch_mismatch("p", kit) is None, kit
