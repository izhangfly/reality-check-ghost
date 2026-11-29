"""RC_CALIB_ROBOT (robot-anchored tripod refinement): default off, flag off is the identical code path, the rim model
gates on the start pose, and both shipped copies of the classical vision module and the rim model stay identical."""
import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CLS = ("vlm_local", "classical")
COPIES = (ROOT / "submission" / "teacher" / "ghost" / "perception", ROOT / "submission" / "fastener_v3")


def _vision():
    p = str(COPIES[0])
    if p not in sys.path:
        sys.path.insert(0, p)
    return importlib.import_module("vlm_local.classical.vision")


def _obs(q):
    rng = np.random.default_rng(3)
    img = lambda: rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
    return {"images": {"left": img(), "right": img()},
            "proprio": {"joint_pos": list(q), "ee_pos": [0.5254, -0.0662, 0.3973], "ee_quat": [0.0, 0.0, 1.0, 0.0],
                        "gripper": 1.0}}


HINT = {"fixture_position": [0.594, 0.009, 0.0], "fixture_yaw": -1.5708, "fixture_confidence": 0.9}


def test_default_off(monkeypatch):
    V = _vision()
    monkeypatch.delenv("RC_CALIB_ROBOT", raising=False)
    assert V._calib_robot() is False
    from vlm_local.classical import robot_rim as RR
    assert V._robot_rim_for("left", _obs(RR.HOME_Q)["proprio"]) is None


def test_rim_gates_on_start_pose(monkeypatch):
    V = _vision()
    from vlm_local.classical import robot_rim as RR
    monkeypatch.setenv("RC_CALIB_ROBOT", "1")
    if V._cell.CELL_NAME != "real":
        pytest.skip("rims exist for the real cell only")
    for name in ("left", "right"):
        rim = V._robot_rim_for(name, _obs(RR.HOME_Q)["proprio"])
        assert rim is not None and rim.shape[1] == 5
    q = list(RR.HOME_Q)
    q[0] += 0.05
    assert V._robot_rim_for("left", _obs(q)["proprio"]) is None


def test_flag_off_identical_path(monkeypatch):
    V = _vision()
    from vlm_local.classical import robot_rim as RR

    def boom(*a, **k):
        raise AssertionError("robot refinement ran with the flag off")

    monkeypatch.setattr(V, "_robot_refine", boom)
    obs = _obs(RR.HOME_Q)
    monkeypatch.delenv("RC_CALIB_ROBOT", raising=False)
    a = V._estimate_scene_classical(obs, fixture_hint=HINT, cameras_only=True)
    monkeypatch.setenv("RC_CALIB_ROBOT", "0")
    b = V._estimate_scene_classical(obs, fixture_hint=HINT, cameras_only=True)
    assert a["camera_calibration"] == b["camera_calibration"]
    for cal in a["camera_calibration"].values():
        assert "robot" not in cal


def test_flag_on_runs_refinement(monkeypatch):
    V = _vision()
    from vlm_local.classical import robot_rim as RR
    if V._cell.CELL_NAME != "real":
        pytest.skip("rims exist for the real cell only")
    monkeypatch.setenv("RC_CALIB_ROBOT", "1")
    res = V._estimate_scene_classical(_obs(RR.HOME_Q), fixture_hint=HINT, cameras_only=True)
    for cal in res["camera_calibration"].values():
        assert "robot" in cal and "kept" in cal["robot"]


@pytest.mark.parametrize("fname", ["vision.py", "robot_rim.py"])
def test_vendored_copies_identical(fname):
    a, b = (c.joinpath(*CLS, fname) for c in COPIES)
    assert a.read_text() == b.read_text()
