"""trust_seated (RC_TRUST_SEATED, default off): a clean, probed (or upright, deep) insertion stays placed on one
disagreeing look; strong contrary evidence re-opens it. No engine: a stub teacher."""
import types

import numpy as np

from rc.oracle.fastener_state import HOLE
from rc.oracle.fastener_teacher import Teacher, TeacherConfig, Trace


def _goal():
    return types.SimpleNamespace(part="p0", seat="hole_a", on="", pose="")


def _bolt(pos, stamp, cls):
    kit = types.SimpleNamespace(shape="bolt", tip_x=0.05, length=0.05, head_height=0.01, diameter=0.016, width=0.024,
                                across_flats=0.024)
    return types.SimpleNamespace(stamp=stamp, confidence=0.9, pos=np.array(pos, float), cls=lambda: cls, kit=kit,
                                 shape="bolt", R=np.eye(3))


def _teacher(probed=True, stalled=False, **cfg):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(**{"watchdog": False, "seatcheck": False, "trust_seated": True, **cfg})
    t.src = types.SimpleNamespace(inhand_reliable=False)
    t.step = 100
    t.trace = Trace()
    t._insert_stalled = {"p0": stalled}
    t._misread, t._reopened = set(), {}
    t._probed_at = {"p0": (95, "hole_a")} if probed else {}
    Rp = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])       # part x axis (head -> tip) along +z
    t.placed = {"p0": (100, np.array([0.0, 0.0, -0.08]), Rp)}
    seat = types.SimpleNamespace(xy=np.zeros(2), kind=HOLE, top_z=0.0, radius=0.009, seat_id="hole_a",
                                 across_flats=0.0)
    t.s = types.SimpleNamespace(goals=[_goal()], parts={"p0": _bolt([0.0, 0.0, 0.0], 90, "standing")},
                                seats={"hole_a": seat}, extra={})
    return t


def _look(t, xy, stamp, cls="lying"):
    t.s.parts["p0"] = _bolt([xy[0], xy[1], 0.01], stamp, cls)


def test_one_disagreeing_look_keeps_it_placed():
    t = _teacher()
    _look(t, (0.05, 0.02), 130)
    assert t.trust_own_placement(_goal())
    assert any("trust_seated: look at 130" in e for e in t.trace.events)


def test_flag_off_reopens_on_the_same_look():
    t = _teacher(trust_seated=False)
    _look(t, (0.05, 0.02), 130)
    assert not t.trust_own_placement(_goal())


def test_two_agreeing_looks_reopen():
    t = _teacher()
    _look(t, (0.05, 0.02), 130)
    assert t.trust_own_placement(_goal())
    _look(t, (0.05, 0.03), 140)                 # too soon after the first: the same look
    assert t.trust_own_placement(_goal())
    _look(t, (0.055, 0.025), 170)
    assert not t.trust_own_placement(_goal())
    assert any("re-opened" in e for e in t.trace.events)


def test_two_looks_that_disagree_with_each_other_do_not_reopen():
    t = _teacher()
    _look(t, (0.05, 0.02), 130)
    assert t.trust_own_placement(_goal())
    _look(t, (-0.06, 0.09), 170)
    assert t.trust_own_placement(_goal())


def test_seat_check_empty_and_part_elsewhere_reopens():
    t = _teacher(seatcheck=True)
    t.s.extra = {"seat_filled": {"hole_a": {"part": "p0", "step": 128, "p": [0.01]}}}
    assert t._seatcheck(_goal()) is None        # the seat check alone: one look
    _look(t, (0.05, 0.02), 130)
    assert t._seatcheck(_goal()) is False
    assert not t.trust_own_placement(_goal())


def test_seat_check_leaning_seated_blocks_the_two_look_rule():
    t = _teacher(seatcheck=True)
    t.s.extra = {"seat_filled": {"hole_a": {"part": "p0", "step": 128, "p": [0.83]}}}
    _look(t, (0.05, 0.02), 130)
    assert t.trust_own_placement(_goal())
    _look(t, (0.05, 0.02), 170)
    assert t.trust_own_placement(_goal())


def test_stalled_deep_upright_bolt_is_still_trusted():
    t = _teacher(stalled=True)
    _look(t, (0.05, 0.02), 130)
    assert t.trust_own_placement(_goal())


def test_stalled_shallow_insertion_is_not_trusted():
    t = _teacher(stalled=True)
    t.placed["p0"] = (100, np.array([0.0, 0.0, -0.06]), t.placed["p0"][2])       # tip 10 mm down
    _look(t, (0.05, 0.02), 130)
    assert not t.trust_own_placement(_goal())


def test_unprobed_bolt_let_go_deep_and_upright_is_trusted():
    t = _teacher(probed=False)
    _look(t, (0.05, 0.02), 130)
    assert t.trust_own_placement(_goal())
    t2 = _teacher(probed=False)
    t2.placed["p0"] = (100, np.array([0.0, 0.0, -0.06]), t2.placed["p0"][2])     # tip 10 mm down: not enough
    _look(t2, (0.05, 0.02), 130)
    assert not t2.trust_own_placement(_goal())


def test_geom_bolt_down_its_bore_is_done_even_unplaced_and_tilted():
    t = _teacher(trust_seated=False, trust_seated_geom=True)
    t.placed, t.held = {}, None
    b = _bolt([0.004, 0.0, -0.002], 130, "tilted")
    b.kit.under_head_x = 0.0
    b.point = lambda x: b.pos + x * np.array([0.2, 0.0, -0.98])
    t.s.parts["p0"] = b
    assert t.trust_own_placement(_goal())
    b.cls = lambda: "lying"
    assert not t.trust_own_placement(_goal())
    t.cfg.trust_seated_geom = False
    b.cls = lambda: "tilted"
    assert not t.trust_own_placement(_goal())


def test_seat_check_empty_but_part_further_than_it_can_go_is_a_phantom():
    t = _teacher(seatcheck=True)
    t.s.extra = {"seat_filled": {"hole_a": {"part": "p0", "step": 128, "p": [0.01]}}}
    _look(t, (0.12, 0.03), 130, cls="standing")
    assert t._seatcheck(_goal()) is None
    assert t.trust_own_placement(_goal())
    assert any("further than it can have gone" in e for e in t.trace.events)
