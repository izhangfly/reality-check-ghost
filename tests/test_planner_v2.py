"""planner_v2 (RC_PLANNER_V2, default off): the paraphrase cases hold with the flag off and on, and the
perceived-scene cases (phantom washer, unseen part, seatless clutter nut) hold with it on."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "tools"))
sys.path.insert(0, str(HERE))

import test_planner_paraphrase as T  # noqa: E402
import rc.planner.fastener_planner as FP  # noqa: E402


@pytest.fixture
def flag():
    v0 = FP.PLANNER_V2
    yield
    FP.PLANNER_V2 = v0


def test_default_off():
    import importlib
    import os
    if os.environ.get("RC_PLANNER_V2", "0") != "1":
        assert importlib.reload(FP).PLANNER_V2 is False


@pytest.mark.parametrize("on", [False, True])
def test_paraphrases_both_ways(flag, on):
    FP.PLANNER_V2 = on
    bad = [c[0] for c in T.CASES if not T.check(*c)[0]]
    assert not bad, bad


def test_perceived_scenes_v2(flag):
    FP.PLANNER_V2 = True
    bad = [c[0] for c in T.V2_CASES if not T.check(*c)[0]]
    assert not bad, bad


def test_flag_off_keeps_old_choices(flag):
    """With the flag off the old behaviour stands (the phantom washer still gets its goal, the M36 is 'the middle')."""
    FP.PLANNER_V2 = False
    p = FP.plan(T.V2_CASES[0][0], T.V2_CASES[0][1], T.SEATS)
    assert sum(g.dest.startswith("over:") for g in p.goals) == 2
    p = FP.plan("Seat the middle-sized nut in its hex pocket.", T.NUTS_NO30, T.SEATS)
    assert [g.dest for g in p.goals] == ["hex_m36"]
