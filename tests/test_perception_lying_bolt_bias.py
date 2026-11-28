"""Issue #48: per-kit along-axis correction of a lying bolt's step-0 estimate (flag CORRECT_LYING_BOLT_ALONG)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission" / "teacher" / "ghost" / "perception"))   # vlm_local (vendored)

import rc.perception.fastener_source as fsrc  # noqa: E402


def _est():
    e = fsrc.Estimator.__new__(fsrc.Estimator)
    e.FS, e.PL, e.V, e.D = fsrc._imports()
    return e


RAW = {"kind": "bolt_m30x100", "position": [0.5, 0.1, 0.023], "axis_head_to_tip": [0.0, -1.0, 0.0], "pose": "lying"}


def test_flag_off_keeps_position(monkeypatch):
    monkeypatch.setattr(fsrc, "CORRECT_LYING_BOLT_ALONG", False)
    p = _est()._part(dict(RAW), "p0", 0)
    assert np.allclose(p.pos, RAW["position"])


def test_flag_on_moves_toward_head(monkeypatch):
    monkeypatch.setattr(fsrc, "CORRECT_LYING_BOLT_ALONG", True)
    p = _est()._part(dict(RAW), "p0", 0)
    d = p.pos - np.asarray(RAW["position"])
    # head is at +y (head->tip points -y): the estimate moves 5.5 mm toward it, nothing across or in z
    assert abs(d[1] - 0.0055) < 1e-6 and abs(d[0]) < 1e-9 and abs(d[2]) < 1e-9
    nut = _est()._part({"kind": "nut_m30", "position": [0.4, 0.0, 0.01], "pose": "lying"}, "p1", 0)
    assert np.allclose(nut.pos, [0.4, 0.0, 0.01])
