"""RC_CALIB_GATE: the WIDE2 fit replaces the default fit only when the default fit shows a large tripod shift."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission/teacher/ghost/perception"))
from vlm_local.classical import vision as V  # noqa: E402


def _fake(calls, dpos, drot):
    def fit(img, name, maps, mask, fx, wide2):
        calls.append(wide2)
        return ("W2" if wide2 else "D"), {"dpos": dpos, "drot_deg": drot, "score": 1.0}
    return fit


def test_small_shift_keeps_default(monkeypatch):
    calls = []
    monkeypatch.delenv("RC_CALIB_WIDE2", raising=False)
    monkeypatch.delenv("RC_CALIB_GATE", raising=False)
    monkeypatch.setattr(V, "_calibrate_side_camera_fit", _fake(calls, [0.012, -0.008, 0.0], [0.5, -1.0, 0.2]))
    cam, info = V._calibrate_side_camera(None, "left", None, None, None)
    assert cam == "D" and calls == [False] and "gated_from" not in info


def test_large_shift_uses_wide2(monkeypatch):
    calls = []
    monkeypatch.delenv("RC_CALIB_WIDE2", raising=False)
    monkeypatch.delenv("RC_CALIB_GATE", raising=False)
    monkeypatch.setattr(V, "_calibrate_side_camera_fit", _fake(calls, [0.031, 0.0, 0.0], [0.1, 0.1, 0.1]))
    cam, info = V._calibrate_side_camera(None, "left", None, None, None)
    assert cam == "W2" and calls == [False, True] and "gated_from" in info


def test_large_rotation_uses_wide2(monkeypatch):
    calls = []
    monkeypatch.delenv("RC_CALIB_WIDE2", raising=False)
    monkeypatch.delenv("RC_CALIB_GATE", raising=False)
    monkeypatch.setattr(V, "_calibrate_side_camera_fit", _fake(calls, [0.0, 0.0, 0.0], [0.0, 3.2, 0.0]))
    cam, _ = V._calibrate_side_camera(None, "left", None, None, None)
    assert cam == "W2"


def test_gate_off_and_force(monkeypatch):
    calls = []
    monkeypatch.setattr(V, "_calibrate_side_camera_fit", _fake(calls, [0.05, 0.0, 0.0], [0.0, 0.0, 0.0]))
    monkeypatch.setenv("RC_CALIB_GATE", "0")
    monkeypatch.delenv("RC_CALIB_WIDE2", raising=False)
    assert V._calibrate_side_camera(None, "left", None, None, None)[0] == "D"
    monkeypatch.setenv("RC_CALIB_WIDE2", "1")
    assert V._calibrate_side_camera(None, "left", None, None, None)[0] == "W2"
