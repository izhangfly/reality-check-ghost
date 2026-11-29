"""RC_ORGANIC (default off): the side grasp of a tilted bolt is taken half a turn round when that is clearly the
shorter move. No engine: a stub arm whose IK returns a chosen joint vector per hand heading."""
import types

import numpy as np

from rc.oracle.fastener_state import PartState
from rc.oracle.fastener_teacher import Teacher, TeacherConfig


def _teacher(q_plain, q_turned, ok_turned=True, box=lambda q: True, hit=lambda q: False, low=0.05):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig()
    t.q = np.zeros(6)
    t.step = 0
    t.s = types.SimpleNamespace(table_z=0.0, parts={"b": PartState("b", "bolt_m16x50", np.zeros(3), np.eye(3))})
    t.trace = types.SimpleNamespace(events=[])

    def solve(q0, p, R, iters=100):
        turned = R[0, 0] < 0
        return (np.asarray(q_turned if turned else q_plain, float), ok_turned if turned else True)
    t.arm = types.SimpleNamespace(solve=solve)
    t._box_ok = box
    t.r = types.SimpleNamespace(collisions=lambda q, held=None: [("table", 0.0)] if hit(q) else [])
    t.pad_low_z_free = lambda ps, Rs, w: low
    return t


PLAIN = [0.5, 0.5, 0.1, 0.2, 0.3, -2.5]
TURNED = [0.5, 0.5, 0.1, 0.2, 0.3, 0.64]
PS, RS = np.array([0.4, 0.0, 0.1]), np.eye(3)


def test_turns_when_much_shorter():
    t = _teacher(PLAIN, TURNED)
    assert t._side_grasp_sign("b", PS, RS) == -1.0
    assert "half a turn" in t.trace.events[0]


def test_keeps_the_plain_grasp_when_not_clearly_shorter():
    assert _teacher(PLAIN, [0.5, 0.5, 0.1, 0.2, 0.3, 2.2])._side_grasp_sign("b", PS, RS) == 1.0   # only 0.3 rad less
    assert _teacher(TURNED, PLAIN)._side_grasp_sign("b", PS, RS) == 1.0                           # plain is shorter


def test_keeps_the_plain_grasp_when_the_turned_one_is_unsafe():
    assert _teacher(PLAIN, TURNED, ok_turned=False)._side_grasp_sign("b", PS, RS) == 1.0           # no IK
    assert _teacher(PLAIN, TURNED, box=lambda q: q[5] < 0)._side_grasp_sign("b", PS, RS) == 1.0    # outside the box
    assert _teacher(PLAIN, TURNED, hit=lambda q: q[5] > 0)._side_grasp_sign("b", PS, RS) == 1.0    # collides
    assert _teacher(PLAIN, TURNED, low=0.0)._side_grasp_sign("b", PS, RS) == 1.0                   # pads at the table
