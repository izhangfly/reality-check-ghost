"""Planner regression guard on the stress set (tools/test_planner_stress.py). Pure Python, < 1 s."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from rc.planner.fastener_planner import plan  # noqa: E402
from test_planner_stress import DEFAULT_SET, judge  # noqa: E402


def _cases():
    return [json.loads(line) for line in Path(DEFAULT_SET).read_text().splitlines() if line.strip()]


def test_pack_phrasings_all_right():
    """Every phrasing of the hidden-like train pack and the stand-in pack (organiser register)."""
    bad = [c["id"] for c in _cases() if c["source"].startswith("pack:") and not judge(c, plan)[0]]
    assert not bad, bad[:10]


def test_stress_floor():
    cases = _cases()
    ok = sum(judge(c, plan)[0] for c in cases)
    assert ok / len(cases) >= 0.98, f"{ok}/{len(cases)}"
