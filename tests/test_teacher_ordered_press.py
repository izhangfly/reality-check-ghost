"""hc-ordered-press: ordered_look_first (audit #8b) and press_chamfer (audit #6), both flags default off. No engine."""
import types

import numpy as np

from rc.oracle.fastener_teacher import Teacher, TeacherConfig


def test_defaults_off():
    c = TeacherConfig()
    assert c.ordered_look_first is True          # sub13 build: on (#176)
    assert c.press_chamfer is False and c.press_seat is False
    assert c.ordered_look_max == 2 and c.ordered_survey_max == 4
    assert c.press_chamfer_v == 0.015 and c.press_chamfer_depth == 0.0015 and c.press_chamfer_max_step == 850


def _teacher(parts, pos0, *, goals=2, reliable=False, placed=(), alias=None, **cfg):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(**cfg)
    t.src = types.SimpleNamespace(inhand_reliable=reliable)
    t.s = types.SimpleNamespace(ordered=True, goals=[object()] * goals,
                                parts={n: types.SimpleNamespace(pos=np.array(p, float)) for n, p in parts.items()})
    t._pos0 = {n: np.array(p, float) for n, p in pos0.items()}
    t.alias = dict(alias or {})
    t.placed = {n: None for n in placed}
    return t


GOAL = types.SimpleNamespace(part="p0")


def test_look_first_unmoved_or_unseen():
    t = _teacher({"p0": (0.30, 0.10, 0.0)}, {"p0": (0.31, 0.10, 0.0)}, ordered_look_first=True)
    assert t._look_first(GOAL)                                   # 1 cm from step 0: never moved
    t = _teacher({"p0": (0.50, 0.10, 0.0)}, {"p0": (0.31, 0.10, 0.0)}, ordered_look_first=True)
    assert not t._look_first(GOAL)                               # it moved (knocked away): the soft order applies
    t = _teacher({}, {"p0": (0.31, 0.10, 0.0)}, ordered_look_first=True)
    assert t._look_first(GOAL)                                   # no estimate at all: unseen
    t = _teacher({"p0": (0.30, 0.10, 0.0)}, {"p0": (0.31, 0.10, 0.0)}, ordered_look_first=True, placed=("p0",))
    assert not t._look_first(GOAL)


def test_look_first_scope_and_bound():
    kw = dict(parts={"p0": (0.30, 0.10, 0.0)}, pos0={"p0": (0.30, 0.10, 0.0)})
    assert not _teacher(**kw, ordered_look_first=False)._look_first(GOAL)         # flag off
    assert not _teacher(**kw, ordered_look_first=True, goals=3)._look_first(GOAL)    # 2-goal tasks only
    assert not _teacher(**kw, ordered_look_first=True, reliable=True)._look_first(GOAL)   # camera sources only
    t = _teacher(**kw, ordered_look_first=True, ordered_look_max=2)
    t._look_first_n = {"p0": 1}
    assert t._look_first(GOAL)
    t._look_first_n = {"p0": 2}
    assert not t._look_first(GOAL)                                               # bounded: then the soft order


def test_press_head_signature_keeps_the_old_call():
    import inspect
    sig = inspect.signature(Teacher.press_head)
    assert list(sig.parameters)[:4] == ["self", "name", "xy", "head_top"]
    assert all(sig.parameters[k].default is not inspect.Parameter.empty for k in ("v", "depth", "slow_from"))


def test_plan_missing_and_replan():
    from dataclasses import dataclass, field, replace

    from rc.perception.fastener_source import Estimator

    @dataclass
    class G:
        part: str
        seat: str = ""
        on: str = ""

    @dataclass
    class St:
        parts: dict
        seats: dict
        goals: list
        ordered: bool = True
        extra: dict = field(default_factory=dict)

    class Fake:
        held = None
        log: list = []

        def __init__(self, plans):
            self.plans = list(plans)
            self.state = St({"p0": 1, "p1": 2}, {}, [G("p0")], True, {"plan_missing": 1})
            self._plan_missing, self._plan_instr = 1, "Put the nut in the tray, then the bolt in its hole."
            self._plan_missing_kinds = ["nut"]

        def _plan(self, obs, parts, seats):
            goals, missing = self.plans.pop(0)
            self._plan_missing, self._plan_missing_kinds = missing, ["nut"] * missing
            return goals, True

    f = Fake([([G("p1"), G("p0")], 0)])                 # the nut is found now; the bolt's goal object is kept
    old = f.state.goals[0]
    Estimator._replan_missing(f, 40)
    assert [g.part for g in f.state.goals] == ["p1", "p0"] and f.state.goals[1] is old
    assert f.state.extra["plan_missing"] == 0 and f._plan_missing == 0
    f = Fake([([G("p0")], 1)])                          # nothing new: the plan stays and the count is restored
    Estimator._replan_missing(f, 40)
    assert [g.part for g in f.state.goals] == ["p0"] and f._plan_missing == 1
    f = Fake([([G("p1"), G("p2")], 0)])                 # a plan that drops the current goal's part is refused
    Estimator._replan_missing(f, 40)
    assert [g.part for g in f.state.goals] == ["p0"] and f._plan_missing == 1
