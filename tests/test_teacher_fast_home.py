"""fast_home (default off): the HOME return takes wrist 3's nearest equivalent full turn."""
import math
from types import SimpleNamespace

import numpy as np

from rc.oracle import fastener_teacher as ft
from rc.oracle.fastener_geom import HOME_Q, JOINT_HI, JOINT_LO


def _t(q5):
    q = np.array(HOME_Q, float)
    q[5] = q5
    return SimpleNamespace(q=q, arm=SimpleNamespace(lo=JOINT_LO, hi=JOINT_HI))


def test_default_off():
    assert ft.TeacherConfig().fast_home is False


def test_nearest_equivalent_turn():
    f = ft.Teacher._home_equiv
    for q5 in (-6.2, -5.5, -4.0, -3.0, -1.0, 0.0, 1.0, 2.5, 3.5, 6.0):
        t = _t(q5)
        out = f(t, HOME_Q)
        d = (out[5] - HOME_Q[5]) / (2 * math.pi)
        assert abs(d - round(d)) < 1e-9                      # a whole number of turns: the same tool pose
        assert JOINT_LO[5] < out[5] < JOINT_HI[5]
        assert abs(out[5] - q5) <= abs(HOME_Q[5] - q5) + 1e-12   # never farther than unwinding to HOME_Q
        assert np.allclose(out[:5], HOME_Q[:5])
    assert f(_t(-5.5), HOME_Q)[5] < -5.0                      # wound far negative: stays on that turn
