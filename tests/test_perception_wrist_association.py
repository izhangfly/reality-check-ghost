"""Wrist association flows from detector ranking to the packaged grasp target."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SUBMISSION = Path(__file__).resolve().parents[1] / "submission/teacher"
sys.path[:0] = [str(SUBMISSION), str(SUBMISSION / "ghost/perception")]

from ghost import fastener_state as FS  # noqa: E402
from ghost import perception  # noqa: E402
from ghost.controller import TeacherController  # noqa: E402
from ghost.runtime_view import RuntimeView  # noqa: E402
from vlm_local.classical import detector as wrist_detector  # noqa: E402
from vlm_local.classical.vision import Camera  # noqa: E402


class WristScene:
    """Supply fixed detector observations and intercept motion without actuating a robot."""

    def __init__(self, monkeypatch):
        self.camera = Camera("wrist", np.array([0.60, 0.02, 0.23]), np.eye(3), 55.0, 240, 180)
        self.obs = {"images": {"wrist": np.zeros((180, 240, 3), np.uint8)}}
        self.detections = []
        self.matched = []
        model = SimpleNamespace(predict_views=lambda _: {"wrist": self.detections})
        detector = SimpleNamespace(get_detector=lambda: model, make_wrist_camera=lambda **_: self.camera)
        monkeypatch.setattr(perception, "_imports", lambda: (FS, None, None, detector))
        est = perception.Estimator()
        monkeypatch.setattr(est, "_base_world", lambda: np.array([0.0, 0.0, 0.187]))
        monkeypatch.setattr(est, "_measure_kit", self.record_match)
        self.est = est
        part = FS.PartState("target", "washer_m12", np.array([0.600, 0.020, 0.00125]), np.eye(3))
        fixture = FS.FixtureState(0.70, 0.20, 0.0, 0.115, (-0.026, 0.125), (0.125, 0.115))
        est.state = FS.FastenerState(1, "test", {"target": part}, {}, fixture, [FS.GoalState("target", "tray")])
        est.last_full = 1

    def detection(self, x, confidence=0.95, kit="washer_m12", box_left=None):
        u, v, _ = self.camera.project(np.array([x, 0.02, 0.00125]))
        return SimpleNamespace(kind="washer", class_name=kit, conf=confidence,
                               xyxy=(u - 9 if box_left is None else box_left, v - 9, u + 10, v + 10),
                               kpts_xy=np.array([[u, v]]), usable_kpt=lambda k, *_: k == 0)

    def record_match(self, part, cls, points, detection, image_size):
        self.matched.append(detection)
        return None

    def descent_target(self, monkeypatch):
        state = self.est._out(self.est.state)
        controller = TeacherController(RuntimeView(), state, hint_fn=self.est.hint)
        teacher = controller.teacher
        teacher.platform = "sim"
        teacher.s, teacher.step = state, 1
        for method in ("go_high", "gripper", "hold"):
            monkeypatch.setattr(teacher, method, lambda *_, **__: iter(()))
        descent = []

        def intercept(target, speed, **kwargs):
            xyz, _ = target()
            if teacher.phase == "descend:target":
                descent.append(xyz.copy())
            if kwargs.get("max_steps") == 12:
                for _ in range(12):
                    yield None

        monkeypatch.setattr(teacher, "move", intercept)
        for step, _ in enumerate(teacher.pick_washer("target"), 2):
            controller.src.state = self.est.update(self.obs, step)
            teacher.s = teacher._observe(step)
            teacher.step = step
        assert controller.hints == [(1, "hover", "target")]
        assert len(descent) == 1
        return descent[0]


@pytest.mark.parametrize("reverse", [False, True])
def test_same_kit_decoy_cannot_move_the_committed_grasp(monkeypatch, reverse):
    monkeypatch.setenv("RC_WRIST_BIAS", "legacy")   # the expected xy below includes the legacy washer bias
    scene = WristScene(monkeypatch)
    # The target is 14 mm from the predicted location and the decoy is 20 mm away.
    # Both get the same 10 mm kit preference and their actual centres are 34 mm apart.
    target = scene.detection(0.586)
    decoy = scene.detection(0.620, confidence=0.70)
    scene.detections = [decoy, target] if reverse else [target, decoy]

    target_xyz = scene.descent_target(monkeypatch)

    assert [d.conf for d in scene.matched] == [0.95, 0.95]
    assert target_xyz[0] == pytest.approx(0.586 + perception.WRIST_BIAS_M["washer"][0])


@pytest.mark.parametrize(("kit", "distance", "eligible"), [
    ("washer_m12", 0.089, True), ("washer_m12", 0.091, False),
    ("washer_m16", 0.079, True), ("washer_m16", 0.081, False),
])
def test_distance_gate_keeps_the_same_kit_allowance(monkeypatch, kit, distance, eligible):
    scene = WristScene(monkeypatch)
    scene.detections = [scene.detection(0.600 + distance, kit=kit)]

    assert scene.est._wrist_relook(scene.obs, 2, "target") is eligible


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("equal_confidence", [False, True])
def test_equal_cost_breaks_ties_deterministically(monkeypatch, reverse, equal_confidence):
    scene = WristScene(monkeypatch)
    narrow = scene.detection(0.600, confidence=0.94, box_left=111)
    wider = scene.detection(0.600, confidence=0.94 if equal_confidence else 0.90, box_left=109)
    scene.detections = [wider, narrow] if reverse else [narrow, wider]

    assert scene.est._wrist_relook(scene.obs, 2, "target")

    assert scene.matched == [wider if equal_confidence else narrow]


def test_nonfinite_world_anchor_from_fallback_camera_is_rejected(monkeypatch):
    scene = WristScene(monkeypatch)
    det = wrist_detector.Detection2D(view="wrist", class_id=0, class_name="washer_m12", kind="washer",
                                     conf=0.95, xyxy=(110.0, 80.0, 130.0, 100.0),
                                     kpts_xy=np.array([[120.0, 90.0]]), kpts_conf=np.array([0.95]))
    scene.detections = [det]
    scene.est.D.make_wrist_camera = wrist_detector.make_wrist_camera
    scene.obs["proprio"] = {"ee_pos": [float("nan"), 0.0, 0.23], "ee_quat": [0.0, 1.0, 0.0, 0.0]}
    initial = scene.est.state.parts["target"].pos.copy()
    assert det.usable_kpt(0, 240, 180)

    assert not scene.est._wrist_relook(scene.obs, 2, "target")

    np.testing.assert_array_equal(scene.est.state.parts["target"].pos, initial)
