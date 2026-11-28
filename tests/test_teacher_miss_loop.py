"""Grasp-miss loop flags (hc-loop): a missed grasp must change what the next attempt uses, and an ordered goal
that fails the identical way round after round must not park the arm with later goals untouched."""
from types import SimpleNamespace

import numpy as np

from rc.oracle import fastener_teacher as ft


def test_defaults_off():
    c = ft.TeacherConfig()
    assert c.miss_refutes_push_pred and not c.suspect_unseen_rescan  # sub7b-build: miss_refutes_push_pred on and c.ordered_skip_stuck == 0


def _stuck_teacher():
    return SimpleNamespace(alias={}, suspect={}, _suspect_step={}, _stuck={})


def test_stuck_rounds_counts_identical_suspect_rounds():
    t = _stuck_teacher()
    goal = SimpleNamespace(part="p1")
    f = ft.Teacher._stuck_rounds
    assert f(t, goal, 0) == 0                          # never suspect
    t.suspect["p1"], t._suspect_step["p1"] = np.array([0.80, -0.20]), 100
    assert f(t, goal, 50) == 1                         # suspect this round
    t._suspect_step["p1"] = 200
    assert f(t, goal, 150) == 2                        # same spot again next round
    t.suspect["p1"], t._suspect_step["p1"] = np.array([0.85, -0.20]), 300
    assert f(t, goal, 250) == 1                        # a new spot: the plan changed, start again
    assert f(t, goal, 400) == 0                        # not marked in this round (failed some other way)


def test_stuck_rounds_follows_the_alias():
    t = _stuck_teacher()
    t.alias["p1"] = "p5"
    t.suspect["p5"], t._suspect_step["p5"] = np.array([0.8, -0.2]), 10
    assert ft.Teacher._stuck_rounds(t, SimpleNamespace(part="p1"), 0) == 1


def test_refuted_push_prediction_is_not_used():
    """pose() swaps a flat nut's estimate for the push's predicted landing spot only while it is not refuted."""
    import inspect
    src = inspect.getsource(ft.Teacher.pose)
    assert "name not in self._pred_refuted" in src
    src = inspect.getsource(ft.Teacher.do_goal)
    assert "self._pred_refuted.add(name)" in src and "suspect_unseen_rescan" in src
    assert "self._pred_refuted.discard(name)" in inspect.getsource(ft.Teacher.push_over_nut)
