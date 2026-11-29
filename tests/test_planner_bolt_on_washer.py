"""Audit #5 (default on; RC_BOLT_ON_WASHER=0 is the old plan): 'put the bolt on (top of) the washer' with the washer
going over a hole planned the bolt as on:<washer>; the judged converter (Estimator._plan) then gave the bolt no seat
and the teacher's _place raised NotImplementedError after every grasp. Now: through:<bore>:<washer>."""
from __future__ import annotations

import numpy as np
import pytest

from rc.planner import fastener_planner as PL

PARTS = [{"kit": "bolt_m16x50", "shape": "bolt", "pos": (0.60, -0.25, 0.012), "pose": "lying", "material": None,
          "confidence": 0.9},
         {"kit": "washer_m16", "shape": "washer", "pos": (0.75, -0.30, 0.002), "pose": "flat", "material": None,
          "confidence": 0.9},
         {"kit": "bolt_m24x70", "shape": "bolt", "pos": (0.85, -0.20, 0.012), "pose": "lying", "material": None,
          "confidence": 0.9}]
SEATS = {"tray": (0.58, 0.10, 0.022), "bore_m24": (0.677, 0.033, 0.115), "bore_m16": (0.595, 0.021, 0.115),
         "bore_m30": (0.51, 0.0085, 0.115), "hex_m30": (0.679, -0.0375, 0.115), "hex_m36": (0.597, -0.05, 0.115),
         "hex_m24": (0.52, -0.06, 0.115)}
INSTR = ["Put the washer over the M16 hole, then put the M16 bolt on the washer.",
         "Put the washer over the M16 hole, then put the M16 bolt on top of the washer.",
         "Place the washer over the smaller hole, then set the smaller bolt onto the washer.",
         "Put the M16 bolt on the washer after putting the washer over the M16 hole."]


@pytest.mark.parametrize("instr", INSTR)
def test_bolt_on_washer_goes_through_it(instr, monkeypatch):
    monkeypatch.delenv("RC_BOLT_ON_WASHER", raising=False)
    p = PL.plan(instr, PARTS, SEATS)
    assert [(g.part, g.dest) for g in p.goals] == [(1, "over:bore_m16"), (0, "through:bore_m16:1")]
    monkeypatch.setenv("RC_BOLT_ON_WASHER", "0")
    assert [(g.part, g.dest) for g in PL.plan(instr, PARTS, SEATS).goals] == [(1, "over:bore_m16"), (0, "on:1")]


def test_estimator_converter_gives_the_bolt_a_seat(monkeypatch):
    """The judged converter: the bolt goal now has the washer's bore as its seat (no NotImplementedError in _place)."""
    monkeypatch.delenv("RC_BOLT_ON_WASHER", raising=False)
    from rc.oracle import fastener_state as FS
    from rc.perception.fastener_source import Estimator
    e = Estimator.__new__(Estimator)
    e.FS, e.PL, e.log = FS, PL, []
    names = ["bolt_a", "washer_a", "bolt_b"]
    parts = {n: FS.PartState(n, p["kit"], np.array(p["pos"], float), np.eye(3),
                             FS.LYING if p["shape"] == "bolt" else FS.FLAT, 0.9, 0, "")
             for n, p in zip(names, PARTS)}
    seats = {k: FS.SeatState(k, FS.HOLE if k.startswith("bore") else (FS.TRAY if k == "tray" else FS.POCKET),
                             np.array(v[:2]), v[2], v[2] - 0.05, 0.0) for k, v in SEATS.items()}
    goals, ordered = e._plan({"instruction": INSTR[0]}, parts, seats)
    assert [(g.part, g.seat, g.on) for g in goals] == [("washer_a", "bore_m16", ""), ("bolt_a", "bore_m16", "washer_a")]
