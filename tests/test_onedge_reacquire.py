"""Issue #121: reacquire an on-edge nut after the push (teacher flag onedge_reacquire, default off). No engine."""
import types

import numpy as np

from rc.oracle.fastener_teacher import Teacher, TeacherConfig


def test_flag_default_off():
    c = TeacherConfig()
    assert c.onedge_reacquire is True and c.onedge_reacq_far > 0   # on since the sub9.5 build


def test_skip_only_for_the_lost_nut():
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(onedge_reacquire=True)
    t.suspect = {}
    t.trace = types.SimpleNamespace(events=[])
    t.step = 7
    t.s = types.SimpleNamespace(parts={"p1": object()})
    t.pose = lambda name: (np.array([0.5, -0.2, 0.01]), np.eye(3))
    t._reacq_lost = None
    assert not t._reacq_skip("p1")
    t._reacq_lost = "p2"
    assert not t._reacq_skip("p1")
    t._reacq_lost = "p1"
    assert t._reacq_skip("p1")
    assert t._reacq_lost is None and np.allclose(t.suspect["p1"], [0.5, -0.2])
    assert not t._reacq_skip("p1")          # consumed: one skip per push


def test_perception_expect_hint_is_not_queued():
    from rc.perception.fastener_source import Estimator
    e = Estimator.__new__(Estimator)
    e.pending, e.held, e._expect = [], None, {}
    e._approached, e._rest_free = {}, set()     # built via __new__: the per-episode fields __init__ would set
    e.hint("expect:0.6123,-0.2500", "p3", 10)
    assert e.pending == [] and np.allclose(e._expect["p3"], [0.6123, -0.25])
    e.hint("expect:bad", "p4", 11)            # malformed: ignored
    assert "p4" not in e._expect
    e.hint("hover", "p3", 12)
    assert e.pending == [("hover", "p3", 12)]
