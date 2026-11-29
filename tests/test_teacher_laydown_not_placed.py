"""Audit #13 (flag laydown_not_placed, default off): a lay-down for a re-grasp is not a placement. No engine: the real
do_goal / _place / lay_down / release / _verify_seat / trust_own_placement on a stub teacher whose motions only count
steps.

The flag-off chain this reproduces: grasp ok -> place_hole lays the bolt down (release() records it in `placed` at the
lay-down spot) -> verify look -> _verify_seat (on a stall flag left by an earlier insertion) sees it lying 7 cm off and
sets the lay-down pose aside in _reopened -> next grasp misses -> 'nothing where the re-open look put it: placed' ->
_misread -> trust_own_placement says the goal is done with the bolt on the table."""
import pytest
import types

import numpy as np

from rc.oracle.fastener_state import HOLE
from rc.oracle.fastener_teacher import Teacher, TeacherConfig, Trace

LAND = np.array([0.50, 0.07, 0.012])        # where lay_down puts the bolt (7 cm from the seat)


class _Src:
    inhand_reliable = False

    def __init__(self):
        self.hints = []

    def hint(self, ev, part, step):
        self.hints.append((ev, part, step))


def _bolt_state(t, pos, R, stamp, cls):
    k = types.SimpleNamespace(shape="bolt", kit_id="bolt_m16x50", width=0.016, diameter=0.016, length=0.05,
                              head_height=0.01, tip_x=0.03, head_x=-0.03, under_head_x=-0.025, lying_radius=0.012,
                              across_flats=0.024)
    p = types.SimpleNamespace(shape="bolt", kit=k, kit_id=k.kit_id, pos=np.array(pos, float), R=np.array(R, float),
                              stamp=stamp, confidence=0.9, cls=lambda: cls)
    p.point = lambda x, _p=p: _p.pos + x * _p.R[:, 0]
    return p


def _teacher(flag: bool, max_attempts: int = 2):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(laydown_not_placed=flag, max_attempts=max_attempts, watchdog=False, seatcheck=False, grasp_memory=False,
                          safety=False, staged_release=False, verify_seat=True, verify_steps=20,
                          goal_step_cap=0, ladder=False, laydown_cap=2)
    t.src = _Src()
    t.step = 0
    t.trace = Trace()
    t.phase = "start"
    t.grip = 1.0
    t.held = None
    t.T_sp = None
    t.alias, t.suspect, t.miss_spots, t.pushes, t.pushed = {}, {}, {}, {}, {}
    t.head_missed, t.force_flat, t._pred_refuted, t._rescanned = set(), set(), set(), set()
    t.touch_kit, t.want_kit, t._oe_grasps, t._push_dir = {}, {}, {}, {}
    t._order_bailed = set()
    t._hold_read = None
    t._insert_stalled = {"p0": True}           # left over from an earlier insertion of p0 that stalled
    t._reopened = {}
    t._misread = set()
    t.placed = {}
    t._probed_at = {}
    t._fix_corr = np.zeros(2)
    seat = types.SimpleNamespace(seat_id="bore_m16", kind=HOLE, xy=np.array([0.5, 0.0]), top_z=0.05, radius=0.009,
                                 chamfer=0.001, across_flats=0.0, diameter=0.018, half=(0.0, 0.0))
    goal = types.SimpleNamespace(part="p0", seat="bore_m16", on="", pose="")
    t.s = types.SimpleNamespace(goals=[goal], ordered=False, table_z=0.0, step=0, seats={"bore_m16": seat}, extra={},
                                parts={"p0": _bolt_state(t, [0.45, 0.0, 0.012], np.eye(3), 0, "lying")})

    def hold(n, grip=None):
        for _ in range(n):
            yield np.zeros(6), t.grip
            t.step += 1
            t.s.step = t.step
    t.hold = hold
    t.move = lambda *a, **k: hold(5)
    t.gripper = lambda *a, **k: hold(2)
    t.lift = lambda *a, **k: hold(3)
    t.carry_to = lambda *a, **k: hold(5)
    t.relook = lambda *a, **k: hold(3)
    t._request_redetect = lambda *a, **k: hold(4)
    t.preshape = lambda w: 0.5
    t.site_cmd = lambda: (np.array([0.4, 0.0, 0.2]), np.eye(3))
    t.r = types.SimpleNamespace(grip_for_gap=lambda w: 0.5, site_live=lambda: (np.array([0.4, 0.0, 0.2]), np.eye(3)),
                                gap=lambda: 0.016)
    t.part_from_site = lambda ps, Rs: (LAND.copy(), np.eye(3))
    t.pose = lambda n: (t.s.parts[n].pos, t.s.parts[n].R)
    t._free_dir = lambda *a, **k: np.array([0.0, 1.0, 0.0])
    t.orient_part = lambda *a, **k: (np.eye(3), np.eye(3))
    t.site_for_part = lambda p, R: (np.array(p, float), np.eye(3))
    t.pad_low_z_free = lambda *a, **k: 0.01
    t._set_phase = lambda ph: setattr(t, "phase", ph)
    t.state_of = lambda n: "lying"
    t._onedge_grasp_ok = lambda *a: False
    t.measure_hold = lambda n: setattr(t, "held", n)
    t._reading = lambda: None
    t.touch_mismatch = lambda n, w: None
    t.seat_ok = lambda g: False                # the bolt never is in its bore here
    t._seat_seen_filled = lambda *a: False
    t.looks = []

    def verify_look(name, seat_):               # the wrist look sees the bolt lying where it was laid down
        t.looks.append(t.step)
        yield from hold(t.cfg.verify_steps)
        t.s.parts[name] = _bolt_state(t, LAND, np.eye(3), t.step, "lying")
    t.verify_look = verify_look

    grasps = iter([True, False, False, False, False, False])
    t._grasp_ok = None

    def grasped(n):
        if t._grasp_ok is None:
            t._grasp_ok = next(grasps)
        return t._grasp_ok
    t.grasped = grasped

    def pick(*a, **k):                          # each pick decides once whether it holds the bolt
        t._grasp_ok = None
        yield from hold(10)
        if grasped("p0"):
            t.held = "p0"
    t.pick_lying_bolt = pick

    def place_hole(name, seat_, on=""):          # place_hole's 'no IK for hole insert, laying it down' path
        yield from t.lay_down(name)
    t.place_hole = place_hole
    return t, goal


def _run(t, goal):
    return sum(1 for _ in t.do_goal(goal))


def test_default_on_sub19():
    assert TeacherConfig().laydown_not_placed is True   # sub19: default on


def test_flag_off_reproduces_false_placed():
    t, goal = _teacher(False)
    _run(t, goal)
    ev = "\n".join(t.trace.events)
    assert "laid down for a re-grasp" in ev
    assert t.looks, "flag off: the lay-down is verified like a placement"
    assert "nothing where the re-open look put it: placed" in ev
    assert "p0" in t._misread and "p0" in t.placed
    assert np.allclose(t.placed["p0"][1], LAND)          # the 'placement' is the lay-down spot on the table
    assert t.trust_own_placement(goal)                   # the goal counts as done with the bolt on the table


def test_flag_on_laydown_not_placed():
    t, goal = _teacher(True)
    _run(t, goal)
    ev = "\n".join(t.trace.events)
    assert "laid down for a re-grasp" in ev
    assert "laid down, not placed: no verify look" in ev
    assert not t.looks                                   # no verify look (and no _verify_seat) on a lay-down
    assert "nothing where the re-open look put it" not in ev
    assert "p0" not in t._misread and "p0" not in t.placed and not t._reopened
    assert not t.trust_own_placement(goal)               # not done: the bolt is on the table
    assert "p0" not in t._insert_stalled                 # the stale stall flag was reset at the placement start


def test_flag_on_saves_the_verify_steps():
    off, g1 = _teacher(False, max_attempts=1)
    on, g2 = _teacher(True, max_attempts=1)
    n_off, n_on = _run(off, g1), _run(on, g2)
    assert n_on < n_off                                  # the hold, lift, verify look and re-detect are skipped


def test_flag_on_undoes_offset_learned_by_the_laid_down_insertion():
    t, goal = _teacher(True, max_attempts=1)
    learned = np.array([0.004, 0.0])

    def place_hole(name, seat_, on=""):          # the search 'found' the bore, then the probe gate laid it down
        t._learned_from = (name, t._fix_corr.copy())
        t._fix_corr = learned.copy()
        yield from t.lay_down(name)
    t.place_hole = place_hole
    _run(t, goal)
    assert np.allclose(t._fix_corr, 0.0) and t._learned_from is None


def test_flag_on_keeps_offset_learned_earlier():
    t, goal = _teacher(True, max_attempts=1)
    earlier = ("p0", np.zeros(2))
    t._learned_from = earlier                     # an earlier insertion learned it; this one only lays down
    t._fix_corr = np.array([0.004, 0.0])
    _run(t, goal)
    assert np.allclose(t._fix_corr, [0.004, 0.0]) and t._learned_from is earlier


@pytest.fixture(autouse=True)
def _fast_contact_off(monkeypatch):
    # these mocks have no q_cmd; RC_FAST_CONTACT (stack default on) is pinned off here
    monkeypatch.setenv("RC_FAST_CONTACT", "0")
