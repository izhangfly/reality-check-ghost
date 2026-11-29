"""washer_grasp_ladder (#216): successive missed washer grasps vary yaw and pad-tip height instead of
repeating the identical pinch. Geometry of pick_washer's pose() per miss count, on stubs."""

import math
import types

import numpy as np

from rc.oracle.fastener_state import KIT
from rc.oracle.fastener_teacher import Teacher, TeacherConfig


def _bare(cfg: TeacherConfig, kit_id: str, n_miss: int):
    t = Teacher.__new__(Teacher)
    t.cfg = cfg
    t.step = 100
    t.trace = types.SimpleNamespace(events=[], phases=[])
    g = KIT[kit_id]
    t.s = types.SimpleNamespace(parts={"w0": types.SimpleNamespace(kit=g)}, table_z=0.4)
    t.miss_spots = {"w0": [np.array([0.3, 0.1])] * n_miss}
    t.pose = lambda name: (np.array([0.3, 0.1, 0.4 + 0.5 * g.thickness]), np.eye(3))
    t.site_cmd = lambda: (np.zeros(3), np.eye(3))
    seen = {}

    def topdown_R(y, **k):
        seen["y"] = np.asarray(y, float)
        return np.eye(3)

    def site_for_pad_tip(p, Rs, width, tip_z):
        seen["tip_z"] = float(tip_z)
        seen["width"] = width
        return np.asarray(p, float)

    t._topdown_R = topdown_R
    t._site_for_pad_tip = site_for_pad_tip
    grabbed = {}
    t._grasp_at = lambda name, ps, Rs, width, approach, track=None, **k: (grabbed.update(
        pose_result=track()), iter([]))[1]     # evaluate the track closure once, then stop
    list(t.pick_washer("w0"))
    return seen, grabbed["pose_result"]


def test_first_grasp_unchanged_when_flag_off_or_fresh():
    for cfg, n in ((TeacherConfig(), 3), (TeacherConfig(washer_grasp_ladder=True), 0)):
        seen, _ = _bare(cfg, "washer_m16", n)
        assert np.allclose(seen["y"], np.eye(3)[:, 1]), "no yaw rotation without ladder misses"
        # base tip_z: max(table+0.0008, bottom+0.0008); bottom = table for a washer lying flat
        assert math.isclose(seen["tip_z"], 0.4 + 0.0008, abs_tol=1e-9)


def test_ladder_rotates_yaw_and_shifts_tip_per_miss():
    base, floor = 0.4 + 0.0008, 0.4 + 0.0004
    expect = [(90.0, -0.0012), (45.0, 0.001), (135.0, -0.0006), (22.5, 0.0006), (0.0, 0.0)]
    for i, (yaw, dz) in enumerate(expect, start=1):
        seen, _ = _bare(TeacherConfig(washer_grasp_ladder=True), "washer_m33", i)  # thick: no thin bias
        y0 = np.eye(3)[:, 1]
        cos = float(np.dot(seen["y"], y0))
        ang = math.degrees(math.acos(max(-1.0, min(1.0, cos))))
        assert math.isclose(ang, yaw, abs_tol=1e-6), f"miss {i}: yaw {ang} != {yaw}"
        assert math.isclose(seen["tip_z"], max(floor, base + dz), abs_tol=1e-9), f"miss {i}: dz"


def test_thin_washer_gets_extra_height_bias():
    base = 0.4 + 0.0008
    seen, _ = _bare(TeacherConfig(washer_grasp_ladder=True), "washer_m12", 2)     # 2.5 mm thick, dz +1.0 mm
    assert math.isclose(seen["tip_z"], base + 0.001 + 0.0006, abs_tol=1e-9), "thin bias added"
    cfg = TeacherConfig(washer_grasp_ladder=True, wgl_dz_thin=0.001)
    seen, _ = _bare(cfg, "washer_m12", 2)
    assert math.isclose(seen["tip_z"], base + 0.001 + 0.001, abs_tol=1e-9), "bias configurable"


def test_tip_never_below_table_floor():
    cfg = TeacherConfig(washer_grasp_ladder=True)
    seen, _ = _bare(cfg, "washer_m16", 1)
    assert seen["tip_z"] >= 0.4 + 0.0004 - 1e-12, "dz clamp keeps pad tips above the table"
