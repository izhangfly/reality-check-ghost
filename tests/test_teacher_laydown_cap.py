"""Issue #48: lay-down cap of the camera-path teacher (flag laydown_cap, default off). No engine."""
import types

from rc.oracle.fastener_teacher import Teacher, TeacherConfig


def _teacher(cap: int, reliable: bool = False):
    t = Teacher.__new__(Teacher)            # only the bookkeeping is exercised: no robot, no source
    t.cfg = TeacherConfig(laydown_cap=cap)
    t.src = types.SimpleNamespace(inhand_reliable=reliable)
    return t


def test_defaults_sub4_on():
    c = TeacherConfig()
    assert c.laydown_cap == 2 and c.through_top_from_seat is True   # sub4-build turns #62 on
    t = _teacher(0)
    t._laydowns = {"p0": 50}
    assert not t._laydown_capped("p0")


def test_capped_after_n_camera_only():
    t = _teacher(2)
    assert not t._laydown_capped("p0")
    t._laydowns = {"p0": 1}
    assert not t._laydown_capped("p0")
    t._laydowns = {"p0": 2}
    assert t._laydown_capped("p0")
    tr = _teacher(2, reliable=True)          # truth source: never capped (no lay-down loop there)
    tr._laydowns = {"p0": 9}
    assert not tr._laydown_capped("p0")
