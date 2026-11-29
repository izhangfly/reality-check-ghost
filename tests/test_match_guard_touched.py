"""RC_MATCH_GUARD must not freeze the track of a part the arm has manipulated (grasped / released / pushed)."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission" / "teacher" / "ghost" / "perception"))   # vlm_local, as the policy does


@pytest.mark.parametrize("path", ["rc/perception/fastener_source.py", "submission/teacher/ghost/perception/__init__.py"])
@pytest.mark.parametrize("event", ["grasped", "released", "expect:0.6000,-0.2000"])
def test_manipulated_part_unblocks_far_match(path, event):
    spec = importlib.util.spec_from_file_location(f"_mg_{abs(hash((path, event)))}", ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    e = mod.Estimator()
    e.hint("hover", "p1", 10)                       # one approach: the guard would still block a far match
    assert e._approached.get("p1", 0) < 2
    e.hint(event, "p1", 11)
    assert e._approached.get("p1", 0) >= 2          # manipulated: far matches allowed again
    e.hint("hover", "p2", 12)
    assert e._approached.get("p2", 0) == 1          # an untouched part keeps the guard


@pytest.mark.parametrize("path", ["rc/perception/fastener_source.py", "submission/teacher/ghost/perception/__init__.py"])
@pytest.mark.parametrize("event", ["expect:bad", "expect:nan,0.1", "expect:0.1"])
def test_malformed_expect_keeps_the_guard(path, event):
    spec = importlib.util.spec_from_file_location(f"_mg2_{abs(hash((path, event)))}", ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    e = mod.Estimator()
    e.hint("hover", "p1", 10)
    e.hint(event, "p1", 11)
    assert e._approached.get("p1", 0) == 1          # no parsed, finite landing spot: not marked as moved
