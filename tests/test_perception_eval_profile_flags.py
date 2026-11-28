"""Eval-profile robustness flags (issue #76): all default off, and the _clean guard keeps touching parts apart."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "submission" / "teacher"), str(ROOT / "submission" / "teacher" / "ghost" / "perception")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _est():
    from ghost import perception as gp
    return gp.Estimator()


def _part(est, name, kit, xy):
    FS = est.FS
    k = FS.KIT[kit]
    return FS.PartState(name, kit, np.array([xy[0], xy[1], 0.5 * k.thickness]), np.eye(3), confidence=0.9)


def test_flags_default_off(monkeypatch):
    for k in ("RC_CLEAN_GUARD", "RC_CALIB_WIDE", "RC_FIXTURE_RIMFIT"):
        monkeypatch.delenv(k, raising=False)
    from vlm_local.classical import vision as V
    assert not V.calib_wide()
    est = _est()
    a, b = _part(est, "a", "nut_m12", (0.60, 0.0)), _part(est, "b", "nut_m16", (0.621, 0.0))
    assert est._same_part(a, b)                       # default: same shape within 2.5 cm merges


def test_clean_guard_keeps_touching_nuts(monkeypatch):
    monkeypatch.setenv("RC_CLEAN_GUARD", "1")
    est = _est()
    a, b = _part(est, "a", "nut_m12", (0.60, 0.0)), _part(est, "b", "nut_m16", (0.621, 0.0))   # flats touching
    assert not est._same_part(a, b)
    c = _part(est, "c", "nut_m16", (0.605, 0.0))                                             # 5 mm: one part
    assert est._same_part(a, c)
    d, e = _part(est, "d", "nut_m30", (0.60, 0.0)), _part(est, "e", "nut_m30", (0.635, 0.0))  # same kit, 35 mm
    assert est._same_part(d, e)
