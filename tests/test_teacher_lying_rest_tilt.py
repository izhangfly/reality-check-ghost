"""Issue #69: lying-bolt rest-tilt prior of the camera-path teacher (flag lying_rest_tilt, default off). No engine."""
import math
import types

import numpy as np

from rc.oracle.fastener_state import KIT, FastenerState, PartState, rotation_from_axis
from rc.oracle.fastener_teacher import Teacher, TeacherConfig

# settled lying bolts from truth (engine 60b22ac, 60 still steps): head-up tilt (deg), body-origin height (m)
TRUTH = {"bolt_m16x50": (4.56, 0.01029), "bolt_m24x70": (4.88, 0.01551), "bolt_m30x100": (4.57, 0.01960)}


def _teacher(tilt: bool, kit: str = "bolt_m30x100", reliable: bool = False):
    t = Teacher.__new__(Teacher)            # pose() only: no robot
    t.cfg = TeacherConfig(lying_rest_tilt=tilt)
    t.src = types.SimpleNamespace(inhand_reliable=reliable)
    a = np.array([math.cos(0.7), math.sin(0.7), 0.0])
    p = PartState("p0", kit, np.array([0.5, 0.1, KIT[kit].lying_radius]), rotation_from_axis("bolt", a))
    t.s = FastenerState(0, "t", {"p0": p}, {}, None, [])
    t.held, t.T_sp, t.force_flat, t.pushed = None, None, set(), {}
    return t, a


def test_off_keeps_level_axis():
    assert TeacherConfig().lying_rest_tilt is True     # build default since sub6
    t, a = _teacher(False)
    pos, R = t.pose("p0")
    assert abs(pos[2] - KIT["bolt_m30x100"].lying_radius) < 1e-12
    assert np.allclose(R[:, 0], a)


def test_tilt_matches_truth_rest_pose():
    for kit, (deg, z) in TRUTH.items():
        t, a = _teacher(True, kit)
        pos, R = t.pose("p0")
        assert abs(math.degrees(math.asin(R[2, 0])) - deg) < 0.1, kit           # head (+x) up
        assert abs(pos[2] - z) < 0.0002, kit
        h = np.array([R[0, 0], R[1, 0]])
        assert np.allclose(h / np.linalg.norm(h), a[:2])                         # heading unchanged
        assert np.allclose(pos[:2], [0.5, 0.1])
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and np.linalg.det(R) > 0.999
        assert t.s.parts["p0"].cls() == "lying"


def test_truth_source_untouched():
    t, a = _teacher(True, reliable=True)
    pos, R = t.pose("p0")
    assert np.allclose(R[:, 0], a) and abs(pos[2] - KIT["bolt_m30x100"].lying_radius) < 1e-12
