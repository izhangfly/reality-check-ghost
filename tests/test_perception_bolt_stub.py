"""RC_BOLT_STUB_FIX (#117): a standing bolt whose right-camera view is only the tip stub at the image's bottom edge.

Recorded step-0 detections and self-calibrated side cameras from hl1 tr059_bolt_through seed 1597000 (public profile,
det_real_v3, engine 60b22ac). True bolt: M30x100 standing at world (0.8147, -0.4963). Flag off: read LYING ~163 mm
away (the reconstruction the teacher acted on, episode scored 7.5). Flag on: standing within 15 mm.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission" / "teacher" / "ghost" / "perception"))   # the shipped (vendored) copy
from vlm_local.classical import detector as D  # noqa: E402
from vlm_local.classical import vision as V  # noqa: E402

CAMS = {"left": {"pos": [1.0273, 0.3007, 0.1903], "mat": [-0.58182, -0.11607, 0.80499, 0.81309, -0.05958, 0.57908,
                                                          -0.01925, 0.99145, 0.12904]},
        "right": {"pos": [1.1262, -0.2001, 0.5736], "mat": [0.41311, -0.62318, 0.66406, 0.90989, 0.31285, -0.27245,
                                                            -0.03797, 0.71677, 0.69627]}}
DETS = {"left": [("bolt_m30x100", "bolt", 0.955, (23.9, 177.9, 57.1, 245.7),
                  [[37.7, 202.8, 1.0], [41.1, 236.5, 1.0], [35.3, 179.0, 1.0]])],
        "right": [("bolt_m30x100", "bolt", 0.952, (15.4, 344.5, 59.2, 359.8),
                   [[36.5, 360.0, 0.01], [51.2, 360.0, 0.01], [25.3, 356.9, 0.53]])]}
TRUE_XY = np.array([0.8147, -0.4963])


def _run(flag: bool, monkeypatch) -> dict:
    monkeypatch.setattr(D, "BOLT_STUB_FIX", flag)
    cams = {v: V.Camera(v, np.array(c["pos"]), np.array(c["mat"]).reshape(3, 3), 54.9, 640, 360) for v, c in CAMS.items()}
    dets = {}
    for v, ds in DETS.items():
        out = []
        for cls, kind, conf, box, k in ds:
            kx, kc = np.zeros((6, 2)), np.zeros(6)
            for i, (u, w, c) in enumerate(k):
                kx[i], kc[i] = (u, w), c
            out.append(D.Detection2D(v, 0, cls, kind, conf, box, kx, kc))
        dets[v] = out
    seats, meta = V._seats_from_fixture_pose(0.66, 0.15, 0.0)
    fix = {"fixture_position": [0.66, 0.15, 0.0], "fixture_yaw": 0.0, "seats": seats, "seat_meta": meta}
    parts = [p for p in D.reconstruct_parts(dets, cams, {}, fix) if p["kind"] == "bolt"]
    assert len(parts) == 1
    return parts[0]


def test_flag_default_off():
    import importlib
    import os
    if os.environ.get("RC_BOLT_STUB_FIX"):
        pytest.skip("RC_BOLT_STUB_FIX set in the environment")
    assert importlib.reload(D).BOLT_STUB_FIX is False


def test_off_reproduces_the_lying_misread(monkeypatch):
    p = _run(False, monkeypatch)
    assert p["pose"] == "lying"
    assert np.linalg.norm(np.array(p["position"][:2]) - TRUE_XY) > 0.10


def test_on_reads_standing_in_place(monkeypatch):
    p = _run(True, monkeypatch)
    assert p["pose"] == "standing"
    assert np.linalg.norm(np.array(p["position"][:2]) - TRUE_XY) < 0.015
    assert p["views"] == ["left", "right"]
