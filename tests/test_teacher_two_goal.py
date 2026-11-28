"""Issue #80: easy-first goal order and the first-pass goal budget of the camera-path teacher (flags easy_first,
goal_budget; default off). No engine."""
import types

from rc.oracle.fastener_state import HOLE, KIT, POCKET, TRAY
from rc.oracle.fastener_teacher import Teacher, TeacherConfig


def _goal(part, seat, on=""):
    return types.SimpleNamespace(part=part, seat=seat, on=on, pose="")


def _teacher(reliable=False, ordered=False, **cfg):
    t = Teacher.__new__(Teacher)            # only the bookkeeping is exercised: no robot, no source
    t.cfg = TeacherConfig(**cfg)
    t.src = types.SimpleNamespace(inhand_reliable=reliable)
    seats = {"bore_m30": types.SimpleNamespace(kind=HOLE), "bore_m16": types.SimpleNamespace(kind=HOLE),
             "hex_m24": types.SimpleNamespace(kind=POCKET), "tray": types.SimpleNamespace(kind=TRAY)}
    parts = {"b30": types.SimpleNamespace(kit=KIT["bolt_m30x100"]), "b16": types.SimpleNamespace(kit=KIT["bolt_m16x50"]),
             "n24": types.SimpleNamespace(kit=KIT["nut_m24"]), "w33": types.SimpleNamespace(kit=KIT["washer_m33"])}
    goals = [_goal("b30", "bore_m30"), _goal("n24", "hex_m24"), _goal("b16", "tray")]
    t.s = types.SimpleNamespace(seats=seats, parts=parts, goals=goals, ordered=ordered)
    t.held, t.step, t._round = None, 0, 0
    t.done = set()
    t._goal_done = lambda g: g.part in t.done          # noqa: E731
    return t


def test_defaults_off_keep_order():
    c = TeacherConfig()
    assert c.easy_first is False and c.goal_budget == 0
    t = _teacher()
    assert [g.part for g in t.order_goals()] == ["b30", "n24", "b16"]     # holes, pockets, tray (unchanged)
    t.step = 5000
    assert not t._over_goal_budget(t.s.goals[0], 0)


def test_easy_first_camera_unordered_only():
    t = _teacher(easy_first=True)
    assert [g.part for g in t.order_goals()] == ["b16", "n24", "b30"]     # tray, pocket, long bolt to a hole
    assert [g.part for g in _teacher(easy_first=True, ordered=True).order_goals()] == ["b30", "n24", "b16"]
    assert [g.part for g in _teacher(easy_first=True, reliable=True).order_goals()] == ["b30", "n24", "b16"]


def test_easy_first_keeps_resting_goals_last():
    t = _teacher(easy_first=True)
    t.s.goals = [_goal("b30", "bore_m30", on="w33"), _goal("w33", "bore_m30")]   # bolt through a washer
    assert [g.part for g in t.order_goals()] == ["w33", "b30"]


def test_goal_budget_first_pass_with_untried_independent_goal():
    t = _teacher(goal_budget=400)
    order = t.order_goals()                                  # b30, n24, b16
    first, last = order[0], order[-1]
    t.step = 399
    assert not t._over_goal_budget(first, 0)                 # under budget
    t.step = 400
    assert t._over_goal_budget(first, 0)                     # later goals untried: move on
    assert not t._over_goal_budget(last, 0)                  # nothing after the last goal: keep going
    t.held = "b30"
    assert not t._over_goal_budget(first, 0)                 # never with a part in the hand
    t.held = None
    t._round = 1
    assert not t._over_goal_budget(first, 0)                 # later rounds: no budget
    t._round = 0
    t.done = {"n24", "b16"}
    assert not t._over_goal_budget(first, 0)                 # the rest is done already
    assert not _teacher(goal_budget=400, ordered=True)._over_goal_budget(first, 0)
    tr = _teacher(goal_budget=400, reliable=True)
    tr.step = 5000
    assert not tr._over_goal_budget(first, 0)


def test_goal_budget_ignores_goals_resting_on_this_part():
    t = _teacher(goal_budget=400)
    t.s.goals = [_goal("w33", "bore_m30"), _goal("b30", "bore_m30", on="w33")]
    order = t.order_goals()
    t.step = 1000
    assert not t._over_goal_budget(order[0], 0)              # the bolt needs the washer first
