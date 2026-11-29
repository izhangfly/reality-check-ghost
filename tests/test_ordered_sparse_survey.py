from types import SimpleNamespace

import numpy as np
import pytest

from rc.oracle.fastener_teacher import Teacher, TeacherConfig, Trace


@pytest.mark.parametrize(
    ("flag", "shapes", "steps_left", "resolve", "wide_count"),
    [
        (False, ["bolt"], 1200, False, 0),
        (True, ["bolt"], 1200, False, 2),
        (True, ["bolt"], 1200, True, 1),
        (True, ["bolt", "nut"], 1200, False, 0),
        (True, ["bolt", "bolt", "washer"], 1200, False, 0),
        (True, ["bolt"], 599, False, 0),
    ],
)
def test_missing_goal_survey_expands_only_for_sparse_unresolved_scenes(
    flag, shapes, steps_left, resolve, wide_count
):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(ordered_sparse_survey=flag)
    t.s = SimpleNamespace(
        goals=[],
        extra={"plan_missing": 1, "plan_missing_kinds": ["nut"]},
        parts={f"p{i}": SimpleNamespace(shape=shape) for i, shape in enumerate(shapes)},
        fixture=SimpleNamespace(x=0.62, y=0.04),
    )
    t.step = 0
    t.trace = Trace()
    t.src = SimpleNamespace(hint=lambda *_: None)
    t._request_redetect = lambda *_: iter(())
    t.hold = lambda *_: iter(())
    t._ep_left = lambda: steps_left
    t._missing_spot = lambda _: np.array([0.49, -0.39])
    spots = []

    def look(xy):
        spots.append(tuple(xy))
        if resolve and len(spots) == 5:
            t.s.extra["plan_missing"] = 0
        return iter(())

    t._survey_look = look
    list(t._find_missing_goals())

    local_count = 4 if steps_left >= 600 else 0
    assert len(spots) == local_count + wide_count
    assert spots[:local_count] == [(0.49, -0.39)] * local_count
    if wide_count:
        np.testing.assert_allclose(spots[local_count], [0.86, -0.34])


def test_sparse_survey_is_opt_in():
    assert not TeacherConfig().ordered_sparse_survey
