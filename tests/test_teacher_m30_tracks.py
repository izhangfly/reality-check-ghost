"""hc-m30: duplicate tracks after a touch reject, and phantom tracks after repeated empty closes (numpy only)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from rc.oracle.fastener_state import PartState
from rc.oracle.fastener_teacher import Teacher, TeacherConfig


def _teacher(parts: dict, site_xy=(0.0, 0.0), **cfg) -> Teacher:
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(**cfg)
    t.src = SimpleNamespace(inhand_reliable=False)
    t.r = SimpleNamespace(site_live=lambda: (np.array([site_xy[0], site_xy[1], 0.1]), np.eye(3)))
    t.step = 0
    t.held, t.T_sp = None, None
    t.placed, t.suspect, t.touch_kit, t.alias = {}, {}, {}, {}
    t.force_flat, t.pushed = set(), {}
    t.trace = SimpleNamespace(events=[])
    t.s = SimpleNamespace(parts={n: PartState(n, k, np.array([x, y, 0.2]), np.eye(3), confidence=c)
                                 for n, (k, x, y, c) in parts.items()}, table_z=-0.187)
    return t


# s1_043_pose s1 (sub5, local): p2 (labelled M30) touched as the M24; p6, 6 mm away, is the same standing M24
S1_043 = {"p2": ("bolt_m30x100", 0.847, -0.280, 0.83), "p6": ("bolt_m24x70", 0.847, -0.286, 0.09),
          "p3": ("bolt_m30x100", 0.570, -0.186, 0.04), "p1": ("bolt_m16x50", 0.592, -0.161, 0.99)}


def test_without_the_flag_the_duplicate_is_the_substitute():
    t = _teacher(S1_043, site_xy=(0.846, -0.29))
    assert t.substitute("p2", "p2", "bolt_m30x100", "bolt_m24x70") == "p6"


def test_touch_duplicate_is_ruled_out_and_the_other_m30_is_tried():
    t = _teacher(S1_043, site_xy=(0.846, -0.29), touch_dup_radius=0.05)
    t.touch_kit["p2"] = "bolt_m24x70"
    t._mark_touch_dups("p2", "bolt_m24x70")
    assert t.touch_kit["p6"] == "bolt_m24x70"
    assert t.substitute("p2", "p2", "bolt_m30x100", "bolt_m24x70") == "p3"


# s1_043_pose s3 (sub5, Modal): p0 a phantom 'lying M30' (0.92), the real M30 is p2 (tilted, 0.03)
S1_043_S3 = {"p0": ("bolt_m30x100", 0.757, -0.529, 0.92), "p1": ("bolt_m16x50", 0.590, -0.187, 0.78),
             "p2": ("bolt_m30x100", 0.521, -0.194, 0.03)}


def test_phantom_hands_the_goal_to_the_other_same_size_track():
    t = _teacher(S1_043_S3)
    spot = np.array([0.757, -0.529])
    t.suspect["p0"] = spot
    assert t._suspect_substitute("p0", "bolt_m30x100", spot) == "p2"


def test_phantom_switch_skips_suspects_placed_and_touch_rejects():
    t = _teacher(S1_043_S3)
    spot = np.array([0.757, -0.529])
    t.suspect["p0"] = spot
    t.touch_kit["p2"] = "bolt_m24x70"
    assert t._suspect_substitute("p0", "bolt_m30x100", spot) is None
    t.touch_kit.clear()
    t.placed["p2"] = (0, np.zeros(3), np.eye(3))
    assert t._suspect_substitute("p0", "bolt_m30x100", spot) is None
