"""insert_feasible_grasp: pitched shank grasp of a lying bolt for a hole (camera path, default off). No engine."""
import math
import types

import numpy as np

from rc.oracle.fastener_geom import frame
from rc.oracle.fastener_state import KIT, FastenerState, PartState, rotation_from_axis
from rc.oracle.fastener_teacher import DOWN, Teacher, TeacherConfig

TABLE_Z = 0.0


def _teacher(heading: float = 0.7, flip: bool = False):
    t = Teacher.__new__(Teacher)            # grasp geometry only: no robot, no source
    t.cfg = TeacherConfig(lying_rest_tilt=False)
    t.src = types.SimpleNamespace(inhand_reliable=False)
    kit = "bolt_m30x100"
    a = np.array([math.cos(heading), math.sin(heading), 0.0])
    p = PartState("p0", kit, np.array([0.5, 0.1, KIT[kit].lying_radius]), rotation_from_axis("bolt", a))
    t.s = FastenerState(0, "t", {"p0": p}, {}, None, [])
    t.s.table_z = TABLE_Z
    t.held, t.T_sp, t.force_flat, t.pushed, t._lying_ax = None, None, set(), {}, {}
    t.r = types.SimpleNamespace(reach_for_gap=lambda w: 0.20, pad_half=np.array([0.012, 0.02, 0.005]))
    # square top-down hand, closing across the axis; `flip` puts the head along -site x
    t._topdown_R = lambda closing, sym=math.pi, p=None: frame(z=DOWN, y=(-closing if flip else closing))
    return t, a


def test_default_off():
    assert TeacherConfig().insert_feasible_grasp is False


def test_zero_pitch_is_the_square_grasp():
    t, a = _teacher()
    ps, Rs, _p, _R = t._lying_grasp_pose("p0", pitch=0.0)
    assert np.allclose(Rs[:, 2], DOWN)


def test_pitch_turns_head_toward_palm_about_closing_axis():
    for flip in (False, True):
        t, a = _teacher(flip=flip)
        ps0, Rs0, p, R = t._lying_grasp_pose("p0", pitch=0.0)
        ps, Rs, _p, _R = t._lying_grasp_pose("p0", pitch=math.radians(8))
        assert np.allclose(Rs[:, 1], Rs0[:, 1])                          # same closing axis
        assert abs(math.degrees(math.acos(float(Rs[:, 2] @ DOWN))) - 8) < 1e-6
        head_s = Rs.T @ R[:, 0]                                          # the bolt axis (head) in the site frame
        assert head_s[2] < -0.13                                         # toward -site z (the palm)
        # pads still straddle the same shank point, lowest pad corner clear of the table
        assert t.pad_low_z_free(ps, Rs, KIT["bolt_m30x100"].diameter) >= TABLE_Z + t.cfg.pad_table_clear - 1e-9
