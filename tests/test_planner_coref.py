"""Audit #6 (RC_PLANNER_COREF, default off): 'this bolt' / 'the same bolt' / a bare repeated 'the bolt' is the part
named just before, not the next unused part (often the decoy). Pure Python, about 2 s."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from rc.planner.fastener_planner import plan  # noqa: E402
from test_planner_paraphrase import CASES, SEATS, TWO_BOLTS_NUT, WASHER_BOLT  # noqa: E402

# TWO_BOLTS_NUT: 0 = M16 bolt (brass), 1 = M24 bolt (the decoy), 2 = M30 nut
FIXED = [
    ("Grab the smaller bolt and insert this bolt into its hole", TWO_BOLTS_NUT, [(0, "bore_m16")]),
    ("Pick up the smaller bolt and put the bolt in its hole.", TWO_BOLTS_NUT, [(0, "bore_m16")]),
    ("Take the small bolt; the bolt goes into its hole.", TWO_BOLTS_NUT, [(0, "bore_m16")]),
    ("Pick up the M16 bolt, then insert the same bolt into its hole.", TWO_BOLTS_NUT, [(0, "bore_m16")]),
    ("Pick up the brass bolt and drop that bolt in the tray.", TWO_BOLTS_NUT, [(0, "tray")]),
    ("Grab the smaller bolt and insert that bolt into its matching hole, then put the nut in its pocket.",
     TWO_BOLTS_NUT, [(0, "bore_m16"), (2, "hex_m30")]),
    ("Take the nut, then seat this nut in its hex pocket, and put the smaller bolt in its hole.",
     TWO_BOLTS_NUT, [(2, "hex_m30"), (0, "bore_m16")]),
    ("Lay the washer over the biggest hole, then take the bolt and push this bolt through it.",
     WASHER_BOLT, [(0, "over:bore_m30"), (1, "through:bore_m30:0")]),
]

# genuinely different parts, or no restatement at all: the same plan with the flag on or off
UNCHANGED = [
    ("Put the smaller bolt in its hole and the larger bolt in its hole.", TWO_BOLTS_NUT, [(0, "bore_m16"), (1, "bore_m24")]),
    ("Put the smaller bolt in its hole and the other bolt in the tray.", TWO_BOLTS_NUT, [(0, "bore_m16"), (1, "tray")]),
    ("Put the smaller bolt in its hole and then the bolt in the tray.", TWO_BOLTS_NUT, [(0, "bore_m16"), (1, "tray")]),
    ("Put both bolts into their matching holes.", TWO_BOLTS_NUT, [(0, "bore_m16"), (1, "bore_m24")]),
    ("Put the M16 bolt in the tray and the M24 bolt in its hole.", TWO_BOLTS_NUT, [(0, "tray"), (1, "bore_m24")]),
    ("Take the smaller bolt. Insert it into its hole.", TWO_BOLTS_NUT, [(0, "bore_m16")]),
    ("Lay the washer over the biggest hole, then push the bolt through it.",
     WASHER_BOLT, [(0, "over:bore_m30"), (1, "through:bore_m30:0")]),
]


def _goals(instr, parts):
    return [(g.part, g.dest) for g in plan(instr, parts, SEATS).goals]


@pytest.mark.parametrize("instr,parts,want", FIXED, ids=[c[0][:50] for c in FIXED])
def test_restatement_binds_the_antecedent(instr, parts, want, monkeypatch):
    monkeypatch.setenv("RC_PLANNER_COREF", "1")
    p = plan(instr, parts, SEATS)
    assert [(g.part, g.dest) for g in p.goals] == want
    assert not [n for n in p.notes if n.startswith("no ")], p.notes


def test_flag_off_keeps_the_old_plan(monkeypatch):
    monkeypatch.delenv("RC_PLANNER_COREF", raising=False)
    assert _goals(FIXED[0][0], TWO_BOLTS_NUT) == [(0, "bore_m16"), (1, "bore_m24")]   # the decoy is seated (bug #6)


@pytest.mark.parametrize("instr,parts,want", UNCHANGED, ids=[c[0][:50] for c in UNCHANGED])
def test_different_parts_unchanged(instr, parts, want, monkeypatch):
    monkeypatch.setenv("RC_PLANNER_COREF", "0")
    off = repr(plan(instr, parts, SEATS))
    monkeypatch.setenv("RC_PLANNER_COREF", "1")
    assert repr(plan(instr, parts, SEATS)) == off
    assert _goals(instr, parts) == want


def _stress():
    out = []
    for f in sorted((ROOT / "configs" / "planner_stress").glob("*.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out.append((r["instruction"], r["parts"], {k: tuple(v) for k, v in r["seats"].items()}))
    return out


def test_paraphrase_and_stress_sets_identical_with_flag(monkeypatch):
    cases = [(i, p, SEATS) for i, p, _ in CASES] + _stress()
    monkeypatch.setenv("RC_PLANNER_COREF", "0")
    off = [repr(plan(i, p, s)) for i, p, s in cases]
    monkeypatch.setenv("RC_PLANNER_COREF", "1")
    on = [repr(plan(i, p, s)) for i, p, s in cases]
    bad = [cases[k][0] for k in range(len(cases)) if on[k] != off[k]]
    assert not bad, (len(bad), bad[:5])
