"""Audit #20: locative phrases and the goal preposition in the destination search (RC_PLAN_LOCATIVE, default off)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from rc.planner import fastener_planner as fp  # noqa: E402
from test_planner_paraphrase import (BOLT_TRAY, CASES, NUTS3, SEATS, TWO_BOLTS_NUT, TWO_BOLTS_POS,  # noqa: E402
                                     WASHER_BOLT)


def _goals(text, parts):
    return [(g.part, g.dest) for g in fp.plan(text, parts, SEATS).goals]


def _dump(p):
    return [(g.part, g.dest, g.mention, g.pose) for g in p.goals], p.ordered, p.order_cue, list(p.notes)


FIXED = [
    ("Put the nut next to the tray into its pocket.", TWO_BOLTS_NUT, [(2, "hex_m30")], [(2, "tray")]),
    ("Put the nut in its hole.", TWO_BOLTS_NUT, [(2, "hex_m30")], [(2, "bore_m30")]),
    ("Put the nut into the pocket next to the tray.", TWO_BOLTS_NUT, [(2, "hex_m30")], [(2, "tray")]),
    ("Put the nut from the tray into its pocket.", TWO_BOLTS_NUT, [(2, "hex_m30")], [(2, "tray")]),
    ("Insert the bolt beside the tray into its hole.", BOLT_TRAY, [(0, "bore_m30")], [(0, "tray")]),
    ("Put the M24 nut in the hole that fits it.", NUTS3, [(0, "hex_m24")], [(0, "bore_m24")]),
    ("Seat the nut by the tray in its hexagonal pocket.", TWO_BOLTS_NUT, [(2, "hex_m30")], [(2, "tray")]),
    ("Put the nut close to the tray in the hole that matches it.", TWO_BOLTS_NUT, [(2, "hex_m30")], [(2, "tray")]),
]

# must not change with the flag on: part selectors ("the bolt nearer the tray"), a locative that is the only seat
# word, plain tray / pocket / washer phrasings
UNCHANGED = [
    ("Insert the bolt closest to the tray into its hole.", TWO_BOLTS_POS, [(0, "bore_m16")]),
    ("Insert the bolt nearer the tray into its hole.", TWO_BOLTS_POS, [(0, "bore_m16")]),
    ("Insert the bolt that is nearest to the tray into its hole.", TWO_BOLTS_POS, [(0, "bore_m16")]),
    ("Insert the bolt furthest from the tray into its hole.", TWO_BOLTS_POS, [(1, "bore_m16")]),
    ("Put the bolt nearest the robot in the tray.", TWO_BOLTS_POS, [(0, "tray")]),
    ("Put the bolt next to the tray.", BOLT_TRAY, [(0, "tray")]),
    ("Put the nut in the tray.", TWO_BOLTS_NUT, [(2, "tray")]),
    ("Put the bolt in the tray next to the fixture.", BOLT_TRAY, [(0, "tray")]),
    ("Lay the washer over the biggest hole, then push the bolt through it.", WASHER_BOLT,
     [(0, "over:bore_m30"), (1, "through:bore_m30:0")]),
]


@pytest.mark.parametrize("text,parts,want,old", FIXED, ids=[c[0] for c in FIXED])
def test_flag_on_fixes(monkeypatch, text, parts, want, old):
    monkeypatch.setenv("RC_PLAN_LOCATIVE", "1")
    assert _goals(text, parts) == want


@pytest.mark.parametrize("text,parts,want,old", FIXED, ids=[c[0] for c in FIXED])
def test_flag_off_is_old_plan(monkeypatch, text, parts, want, old):
    monkeypatch.setenv("RC_PLAN_LOCATIVE", "0")   # sub18: default on, so off is explicit
    assert _goals(text, parts) == old


@pytest.mark.parametrize("flag", ["0", "1"])
@pytest.mark.parametrize("text,parts,want", UNCHANGED, ids=[c[0] for c in UNCHANGED])
def test_must_not_change(monkeypatch, flag, text, parts, want):
    monkeypatch.setenv("RC_PLAN_LOCATIVE", flag)
    assert _goals(text, parts) == want


def test_paraphrase_suite_identical_on_and_off(monkeypatch):
    def run():
        return [_dump(fp.plan(t, parts, SEATS)) for t, parts, _ in CASES]
    monkeypatch.setenv("RC_PLAN_LOCATIVE", "0")
    off = run()
    monkeypatch.setenv("RC_PLAN_LOCATIVE", "1")
    assert run() == off


def test_pack_phrasings_identical_on_and_off(monkeypatch):
    """Every hidden-like / stand-in pack phrasing (organiser register) plans exactly the same with the flag on."""
    cases = [json.loads(x) for x in (ROOT / "configs/planner_stress/stress_v1.jsonl").read_text().splitlines() if x.strip()]
    cases = [c for c in cases if c["source"].startswith("pack:")]
    assert cases

    def run():
        return [_dump(fp.plan(c["instruction"], c["parts"], c["seats"])) for c in cases]
    monkeypatch.setenv("RC_PLAN_LOCATIVE", "0")
    off = run()
    monkeypatch.setenv("RC_PLAN_LOCATIVE", "1")
    assert run() == off
