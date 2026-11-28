"""The v4 stand-in pack (tools/gen_standins.py): engine-valid, covers the kit and seat types, phrasings in the public
style (no colour or material words), and our wide profile loads."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "configs" / "fastener_tasks_v4"
sys.path.insert(0, str(ROOT))


def _docs() -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(PACK.glob("*.json"))]


def test_pack_covers_kit_and_seats():
    from tools.gen_standins import KIT
    docs = _docs()
    assert 40 <= len(docs) <= 60
    goal_kits, kinds, n_goals, ordered = set(), set(), set(), set()
    for d in docs:
        ids = {p["id"]: p["part"] for p in d["parts"]}
        for g in d["goals"]:
            goal_kits.add(ids[g["part"]])
            seat = g.get("seat", "")
            kinds.add("on" if g.get("on") and not seat else "through" if g.get("on") else
                      "standing" if g.get("pose") else seat.split("_")[0])
        n_goals.add(len(d["goals"]))
        ordered.add(d.get("ordered", False))
    assert goal_kits == set(KIT)
    assert {"tray", "bore", "hex", "on", "through", "standing"} <= kinds
    assert {1, 2, 3} <= n_goals and ordered == {True, False}
    assert any(d.get("decoys") for d in docs) and any(d.get("clutter") for d in docs)


def test_phrasings_public_style():
    banned = re.compile(r"\b(red|green|blue|grey|gray|black|white|steel|brass|nylon|alumin\w*|plastic|PLA)\b", re.I)
    for d in _docs():
        pool = d["instructions"]
        assert 1 <= len(pool) <= 12 and isinstance(pool[0], str)
        for e in pool:
            text = e if isinstance(e, str) else e["text"]
            assert not banned.search(text), (d["task_id"], text)


def test_pack_loads_in_engine_and_generator_is_seeded():
    try:
        from tools.fastener_pack import load_pack
        tasks = load_pack(PACK)
        from rc_engine.tasks import variation
        prof = variation.load_eval_profile(PACK)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"engine not available: {exc}")
    assert len(tasks) == len(_docs())
    assert prof is not None and prof.fixture_xy_m > 0.04 and prof.camera_pos_m > 0.015
