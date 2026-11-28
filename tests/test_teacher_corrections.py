"""Teacher self-correction flags (ladder, hold_check, verify_seat; all off by default). No engine: a stub teacher
whose skills only count steps."""
import types

import numpy as np
import pytest

from rc.oracle.fastener_state import Hint
from rc.oracle.fastener_teacher import Dropped, Teacher, TeacherConfig, Trace


class _Src:
    inhand_reliable = False

    def __init__(self):
        self.hints = []

    def hint(self, ev, part, step):
        self.hints.append((ev, part, step))


def _goal(part, seat="hole_a", on=""):
    return types.SimpleNamespace(part=part, seat=seat, on=on, pose="")


def _pocket():
    from rc.oracle.fastener_state import POCKET
    return types.SimpleNamespace(xy=np.zeros(2), kind=POCKET, top_z=0.0)


def _nut(pos, stamp=40, cls="flat"):
    return types.SimpleNamespace(stamp=stamp, confidence=0.9, pos=pos, cls=lambda: cls,
                                 kit=types.SimpleNamespace(shape="nut"))


def _teacher(ordered=False, n_goals=2, **cfg):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(**{"watchdog": False, "seatcheck": False, **cfg})   # (seatcheck off: stub state has no .extra) unit stub: no observe() for the watchdog wrapper
    t.src = _Src()
    t.step = 0
    t.trace = Trace()
    t.phase = "start"
    t.grip = 1.0
    t.held = None
    t.alias, t.suspect, t.miss_spots, t.pushes = {}, {}, {}, {}
    t.head_missed = set()
    t.touch_kit = {}
    t._order_bailed = set()
    t._hold_read = None
    t._insert_stalled = {}
    t._reopened = {}
    t._misread = set()
    t.placed = {}
    goals = [_goal(f"p{i}") for i in range(n_goals)]
    t.s = types.SimpleNamespace(goals=goals, ordered=ordered, table_z=0.0, step=0, parts={}, seats={})
    t.want_kit = {}
    t.site_cmd = lambda: (np.array([0.4, 0.0, 0.2]), np.eye(3))

    def hold(n, grip=None):
        for _ in range(n):
            yield np.zeros(6), t.grip
            t.step += 1
            t.s.step = t.step
    t.hold = hold
    t.move = lambda target, v, **k: hold(5)
    t.order_goals = lambda: list(goals)
    t.done = set()
    t._goal_done = lambda g: g.part in t.done
    t.calls = []

    def do_goal(goal, want="", depth=0):        # a goal whose part is never found: returns at once, no steps
        t.calls.append((t.step, goal.part))
        return iter(())
    t.do_goal = do_goal
    return t


def _run(t, limit=5000):
    n = 0
    for _ in t.actions():
        n += 1
        if t.phase == "done" or n >= limit:
            break
    return n


def test_defaults_sub7_build():
    c = TeacherConfig()          # sub7-build turns the measured set on; the rest stays off
    assert c.ladder and c.hold_check and c.verify_seat and c.insert_search
    assert not c.staged_release and not c.search_line and not c.press_seat


def test_no_ladder_parks_at_once():
    t = _teacher(ladder=False)
    _run(t)
    assert t.phase == "done" and t.step < 50          # the old behaviour: 'done' + idle with both goals unmet


def test_ladder_keeps_trying_until_budget():
    t = _teacher(ladder=True)
    _run(t)
    assert t.phase == "done"
    assert t._ep_left() <= t.cfg.ladder_min_left      # parked only with the budget used up
    assert t._ladder > 10
    assert any(h[0] == Hint.RELEASED and h[1] == "" for h in t.src.hints)   # full re-detections asked for
    assert {p for _s, p in t.calls} == {"p0", "p1"}


def test_ladder_clears_marks_and_swaps_grasp():
    t = _teacher(ladder=True)
    t.suspect["p0"] = np.zeros(2)
    t.miss_spots["p0"] = [np.zeros(2)]
    t._gave_up = {"p0": 0}
    list(t._ladder_step([_goal("p0")]))
    assert "p0" not in t.suspect and "p0" not in t.miss_spots and "p0" not in t._gave_up
    assert "p0" not in t.head_missed and t.cfg.tilted_to_hole == "side"
    list(t._ladder_step([_goal("p0")]))                # second rung: the other grasp
    assert "p0" in t.head_missed and t.cfg.tilted_to_hole == "push"


def test_ordered_waits_then_skips_ahead_near_the_end():
    t = _teacher(ordered=True, ladder=True)
    _run(t)
    early = [p for s, p in t.calls if s < t.cfg.step_budget - t.cfg.order_skip_left]
    late = [p for s, p in t.calls if s >= t.cfg.step_budget - t.cfg.order_skip_left]
    assert early and set(early) == {"p0"}              # goal 2 is not touched while goal 1 can still be finished
    assert "p1" in late                                # ... and is done for partial credit near the end


def test_order_skip_never_for_the_last_goal():
    t = _teacher(ordered=True, ladder=True)
    t.step = t.s.step = 1100
    assert t._order_skip(t.s.goals[0]) and not t._order_skip(t.s.goals[-1])
    t.cfg = TeacherConfig(ladder=False)
    assert not t._order_skip(t.s.goals[0])


def test_slip_raises_dropped():
    t = _teacher(hold_check=True)
    t.held = "p0"
    t.s.parts = {"p0": object()}
    t._hold_read = 0.36
    t._reading = lambda: 0.35
    t.grasped = lambda n: True
    t._check_slip()                                    # small change, still held: carry on
    t._reading = lambda: 0.08
    t.grasped = lambda n: False
    with pytest.raises(Dropped):
        t._check_slip()
    assert t._hold_read is None
    t._check_slip()                                    # raised once per hold


def test_verify_seat_only_after_a_stall():
    t = _teacher(verify_seat=True)
    t.seat_ok = lambda g: False
    t._seat_seen_filled = lambda g, s, st: False
    looked = []

    def vl(name, seat):
        looked.append(name)
        return iter(())
    t.verify_look = vl
    seat = _pocket()
    t.placed["p0"] = (10, np.zeros(3), np.eye(3))
    list(t._verify_seat(_goal("p0"), "p0", seat))
    assert not looked                                  # dropped straight in: nothing to check
    t._insert_stalled["p0"] = True
    cur = _nut(np.array([0.10, 0.0, 0.01]))            # on the block top, 10 cm away
    t.s.parts = {"p0": cur}
    list(t._verify_seat(_goal("p0"), "p0", seat))
    assert looked == ["p0"] and "p0" not in t.placed   # seen 10 cm away: no longer 'placed'


def test_verify_seat_keeps_placement_when_not_refound():
    t = _teacher(verify_seat=True)
    t.seat_ok = lambda g: False
    t._seat_seen_filled = lambda g, s, st: False
    t.verify_look = lambda n, s: iter(())
    t.placed["p0"] = (10, np.zeros(3), np.eye(3))
    t._insert_stalled["p0"] = True
    t.s.parts = {"p0": _nut(np.zeros(3), stamp=5)}
    list(t._verify_seat(_goal("p0"), "p0", _pocket()))
    assert "p0" in t.placed                            # stale estimate: the hand's estimate still decides


def test_ladder_throttles_full_looks():
    t = _teacher(ladder=True)
    _run(t)
    looks = [h[2] for h in t.src.hints if h[0] == Hint.RELEASED and h[1] == ""]
    assert len(looks) >= 2 and min(b - a for a, b in zip(looks, looks[1:])) >= 60   # /act compute: one per 60 steps


def test_ladder_re_measures_a_touch_ruled_out_part():
    t = _teacher(ladder=True)
    t.want_kit = {"p0": "nut_m30"}
    t.touch_kit = {"p0": "nut_m20"}
    list(t._ladder_step([_goal("p0")]))
    assert t.touch_kit == {"p0": "nut_m20"}            # first rung: re-detect only
    list(t._ladder_step([_goal("p0")]))
    assert "p0" not in t.touch_kit                     # second rung: grasped and measured once more


def test_site_pose_prefers_fk_of_joints():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission" / "teacher"))
    from ghost.kin import HOME_Q, fk_pose
    from ghost.runtime_view import RuntimeView
    v = RuntimeView()
    q = HOME_Q + 0.1
    v.update({"joint_pos": list(q), "ee_pos": [9.0, 9.0, 9.0], "ee_quat": [1.0, 0.0, 0.0, 0.0]})
    p, R = v.site_pose()
    p0, R0 = fk_pose(q)
    assert np.allclose(p, p0) and np.allclose(R, R0)   # the real runner's ee_* palm frame differs: never used
    v.update({"ee_pos": [0.1, 0.2, 0.3], "ee_quat": [1.0, 0.0, 0.0, 0.0]})
    assert np.allclose(v.site_pose()[0], [0.1, 0.2, 0.3])   # no joints: ee_* fallback


def test_verify_seat_undoes_a_wrongly_learned_offset():
    t = _teacher(verify_seat=True)
    t._fix_corr = np.array([0.001, 0.0])
    t._learned_from = ("p0", np.array([0.001, 0.0]))
    t.seat_ok = lambda g: False
    t._seat_seen_filled = lambda g, s, st: False
    t.verify_look = lambda n, s: iter(())
    t.placed["p0"] = (10, np.zeros(3), np.eye(3))
    t._insert_stalled["p0"] = True
    t._fix_corr = np.array([-0.0077, 0.0025])          # learned at the stall
    t.s.parts = {"p0": _nut(np.array([0.012, 0.0, 0.01]))}
    list(t._verify_seat(_goal("p0"), "p0", _pocket()))
    assert "p0" not in t.placed and np.allclose(t._fix_corr, [0.001, 0.0])


def test_verify_seat_never_pulls_out_a_sunk_part():
    t = _teacher(verify_seat=True)
    t.seat_ok = lambda g: False                        # the seat estimate is off by the fixture error ...
    t._seat_seen_filled = lambda g, s, st: False
    t.verify_look = lambda n, s: iter(())
    t.placed["p0"] = (10, np.zeros(3), np.eye(3))
    t._insert_stalled["p0"] = True
    t.s.parts = {"p0": _nut(np.array([0.009, 0.0, -0.012]))}   # ... but the nut is down in a pocket
    list(t._verify_seat(_goal("p0"), "p0", _pocket()))
    assert "p0" in t.placed


def test_misread_placement_is_trusted():
    t = _teacher(verify_seat=True)
    t._misread = {"p0"}
    t.placed["p0"] = (10, np.zeros(3), np.eye(3))
    assert t.trust_own_placement(_goal("p0"))


def test_endgame_lets_go_of_a_held_part_in_any_phase():
    t = _teacher()
    t.held = "p0"
    t.phase = "carry:p0"
    t.step = t.s.step = t.cfg.step_budget - 10
    assert t._ep_left() <= t.cfg.endgame_hold_steps
    t.cfg.safety = False
    t.r = types.SimpleNamespace(q_cmd=lambda: np.zeros(6), joint_pos=lambda: np.zeros(6))
    t._observe = lambda step: t.s
    t.touch_kit = {}
    t._soft_close = None
    t._cal_reads = None
    dq, g = next(t._emit(np.full(6, 0.01), 0.0))
    assert g == 1.0 and not np.any(dq)                 # stopped and opened
    assert any("let go" in e for e in t.trace.events)


def test_ordered_retry_and_ladder_compose():
    t = _teacher(ordered=True, ladder=True, ordered_retry=True)
    n = {"unblock": 0}

    def unblock(goal):                                 # #115: clears a verdict twice, then has nothing left
        n["unblock"] += 1
        return n["unblock"] <= 2
    t._ordered_unblock = unblock
    steps = _run(t)
    assert t.phase == "done" and steps < 5000          # never spins without taking steps
    assert t._ladder > 0 and n["unblock"] >= 2         # the retries happened, then the ladder took over
    late = [p for s, p in t.calls if s >= t.cfg.step_budget - t.cfg.order_skip_left]
    early = [p for s, p in t.calls if s < t.cfg.step_budget - t.cfg.order_skip_left]
    assert set(early) == {"p0"} and "p1" in late       # order kept until the end-game skip
