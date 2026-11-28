"""G2 stress tooling: failure classification (no engine) and the committed stress pack's index."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import stress_report as sr  # noqa: E402

PACK = ROOT / "configs" / "fastener_stress_v1"


def _ep(**kw):
    r = {"task": "t", "seed": 0, "success": False, "points": 3.0, "steps": 1200, "goals": [], "events": []}
    r.update(kw)
    return r


def test_end_reason():
    assert sr.end_reason(_ep(error="boom")) == "error"
    assert sr.end_reason(_ep(protective_stop={"limit": "speed:tcp"})) == "stop:speed:tcp"
    assert sr.end_reason(_ep(violations=["decoy washer_m33 in tray"])) == "decoy"
    assert sr.end_reason(_ep(violations=["goal 2 before goal 1"])) == "order"
    assert sr.end_reason(_ep()) == "step_limit"
    assert sr.end_reason(_ep(steps=300)) == "unfinished"


def test_plan_ok_ignores_order_and_none():
    tk = [["nut_m20", "tray", None], ["washer_m33", "bore_m16", None]]
    assert sr.plan_ok(_ep(planned_kits=list(reversed(tk)), truth_kits=tk)) is True
    assert sr.plan_ok(_ep(planned_kits=tk[:1], truth_kits=tk)) is False
    assert sr.plan_ok(_ep()) is None


def test_goal_kind_and_causes():
    assert sr.goal_kind([["bolt_m30x100", "bore_m30", None]]) == "bolt_bore"
    assert sr.goal_kind([["washer_m33", None, "bolt_m30x100"]]) == "washer_on_bolt"
    t = _ep(goals=[{"part": "bolt_m30x100", "seat": "bore_m30", "met": False, "distance": 0.1}])
    assert sr.control_cause(t, {"axis": "pose"}).startswith("M30 bolt")
    cam = _ep(goals=[{"part": "nut_m24", "seat": "hex_m24", "met": False, "distance": 0.2}],
              percep={"parts": {"nut_m24": {"kit": "nut_m24", "cls": "on_edge", "est_kit": "nut_m24",
                                            "est_cls": "flat", "xy_mm": 4.0}}})
    assert sr.percep_cause(cam, {"axis": "pose"}, []) == "wrong pose nut on_edge -> flat"
    cam["percep"]["parts"]["nut_m24"] = {"kit": "nut_m24", "cls": "flat", "missed": True}
    assert sr.percep_cause(cam, {"axis": "edge_front", "target": "nut_m24"}, []).startswith("missed nut (flat) far")


def test_pack_index_matches_tasks():
    rows = json.loads((PACK / "index" / "axes.json").read_text())
    files = {p.stem for p in PACK.glob("*.json")}
    assert {r["task"] for r in rows} == files and len(files) == 135
    for p in PACK.glob("*.json"):
        doc = json.loads(p.read_text())
        assert 1 <= len(doc["parts"]) <= 4 and doc["instructions"] and len(doc.get("clutter", [])) <= 4
    prof = json.loads((PACK / "profiles" / "eval.json").read_text())
    assert prof["profile"] == "eval" and prof["clutter"]["max"] <= 4


@pytest.mark.skipif(importlib.util.find_spec("gen_standins") is None, reason="needs tools/gen_standins.py (PR #61)")
def test_generator_axes_list():
    import gen_fastener_stress as g
    assert g.AXES[0] == "baseline" and len(g.AXES) == 9
