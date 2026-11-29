"""Detector-conditioned washer masks and the packaged pregrasp integration."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submission" / "teacher"
sys.path.insert(0, str(SUB))
sys.path.insert(0, str(SUB / "ghost" / "perception"))

from ghost import fastener_state as FS  # noqa: E402
from ghost import perception as P  # noqa: E402
from ghost.controller import TeacherController  # noqa: E402
from ghost.runtime_view import RuntimeView  # noqa: E402
from ghost.perception import sam3_washer as SAM  # noqa: E402
from vlm_local.classical.vision import Camera  # noqa: E402


def _camera(tilt=0.42):
    fwd = np.array([0, np.sin(tilt), -np.cos(tilt)])
    right = np.array([1, 0, 0])
    up = np.cross(-fwd, right)
    return Camera("wrist", np.array([0.6, -0.08, 0.23]), np.column_stack([right, up, -fwd]), 55.0, 240, 180)


def _ring(camera, center, radius=0.026, z=0.005):
    mask = np.zeros((camera.height, camera.width), np.uint8)
    t = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    for r, color in [(radius, 1), (0.56 * radius, 0)]:
        xy = center + r * np.column_stack((np.cos(t), np.sin(t)))
        uv = np.column_stack(camera.project(np.column_stack((xy, np.full(len(xy), z))))[:2])
        cv2.fillPoly(mask, [np.rint(uv).astype(np.int32)], color)
    return mask


def _crop_predictions(rgb, bbox, *masks):
    seen = []
    rgb[:] = 0
    rgb[:, :, 0] = np.arange(rgb.shape[1])
    rgb[:, :, 1] = np.arange(rgb.shape[0])[:, None]

    def segment(crop, local_box):
        x, y = crop[0, 0, :2].astype(int)
        np.testing.assert_allclose(local_box, bbox - [x, y, x, y])
        h, w = crop.shape[:2]
        seen.append((x, y, x + w, y + h))
        return [(m[y:y + h, x:x + w], 0.9) for m in masks]

    return seen, segment


def test_mask_projection_blends_half_the_unbiased_displacement():
    camera = _camera()
    truth_xy = np.array([0.61, 0.02])
    detector_xy = truth_xy + [0.008, -0.005]
    mask = _ring(camera, truth_xy)
    x, y, w, h = cv2.boundingRect(mask)
    bbox = np.array([x, y, x + w, y + h])
    rgb = np.zeros((*mask.shape, 3), np.uint8)
    seen, segment = _crop_predictions(rgb, bbox, mask)

    corrected, detail = SAM.refine_washer_xy(rgb, bbox, camera, 0.005, detector_xy, segment)
    assert detail["reason"] == "accepted"
    assert list(seen[0]) == detail["crop_xyxy"]
    np.testing.assert_allclose(corrected, (detector_xy + truth_xy) / 2, atol=0.0006)
    np.testing.assert_allclose(detail["mask_xy"], truth_xy, atol=0.0012)
    assert 0 < detail["applied_mm"] <= 6.0


def test_competing_masks_and_excessive_residual_fall_back():
    camera = _camera()
    xy = np.array([0.61, 0.02])
    mask = _ring(camera, xy)
    x, y, w, h = cv2.boundingRect(mask)
    bbox = np.array([x, y, x + w, y + h])
    rgb = np.zeros((*mask.shape, 3), np.uint8)
    _, segment = _crop_predictions(rgb, bbox, _ring(camera, xy + [0.005, 0]), _ring(camera, xy - [0.005, 0]))
    corrected, detail = SAM.refine_washer_xy(rgb, bbox, camera, 0.005, xy, segment)
    assert detail["reason"] == "ambiguous_masks"
    np.testing.assert_array_equal(corrected, xy)

    detector_xy = xy + [0.024, 0]
    _, segment = _crop_predictions(rgb, bbox, mask)
    corrected, detail = SAM.refine_washer_xy(rgb, bbox, camera, 0.005, detector_xy, segment)
    assert detail["reason"] == "outside_gate"
    np.testing.assert_array_equal(corrected, detector_xy)


def test_clipped_detection_skips_inference_and_runtime_error_falls_back():
    camera = _camera()
    xy = [0.61, 0.02]
    rgb = np.zeros((180, 240, 3), np.uint8)
    calls = []

    def broken(crop, bbox):
        calls.append(bbox)
        raise RuntimeError("backend unavailable")

    corrected, detail = SAM.refine_washer_xy(rgb, [1, 20, 43, 65], camera, 0.005, xy, broken)
    assert detail["reason"] == "invalid_box"
    assert not calls
    np.testing.assert_array_equal(corrected, xy)

    corrected, detail = SAM.refine_washer_xy(rgb, [50, 20, 93, 65], camera, 0.005, xy, broken)
    assert detail["reason"] == "inference_error"
    assert "backend unavailable" in detail["error"]
    assert len(calls) == 1
    np.testing.assert_array_equal(corrected, xy)


def test_loader_uses_local_pretrained_files_and_caches_model(monkeypatch, tmp_path):
    calls = []
    model = SimpleNamespace(to=lambda device: (calls.append(("device", device)) or model),
                            eval=lambda: (calls.append(("eval",)) or model))
    processor = object()

    def load_processor(path, **kwargs):
        calls.append(("processor", path, kwargs))
        return processor

    def load_model(path, **kwargs):
        calls.append(("model", path, kwargs))
        return model

    fake = SimpleNamespace(Sam3Processor=SimpleNamespace(from_pretrained=load_processor),
                           Sam3Model=SimpleNamespace(from_pretrained=load_model))
    monkeypatch.setitem(sys.modules, "transformers", fake)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float32="fp32", float16="fp16"))
    SAM.load_washer_segmenter.cache_clear()
    try:
        with pytest.raises(FileNotFoundError):
            SAM.load_washer_segmenter(tmp_path / "missing", device="cpu")
        loaded = SAM.load_washer_segmenter(tmp_path, device="cpu")
        assert SAM.load_washer_segmenter(tmp_path, device="cpu") is loaded
        assert loaded.model is model and loaded.processor is processor
        assert calls == [
            ("processor", str(tmp_path), {"local_files_only": True}),
            ("model", str(tmp_path), {"dtype": "fp32", "local_files_only": True}),
            ("device", "cpu"), ("eval",),
        ]
    finally:
        SAM.load_washer_segmenter.cache_clear()


def _estimator(monkeypatch, enabled=None):
    if enabled is None:
        monkeypatch.delenv("RC_SAM3_WASHER", raising=False)
    else:
        monkeypatch.setenv("RC_SAM3_WASHER", str(int(enabled)))
    cam = _camera()
    xyz = np.array([0.60, 0.02, 0.0025])
    u, v, _ = cam.project(xyz)
    det = SimpleNamespace(kind="washer", class_name="washer_m33", conf=0.9, xyxy=(u - 30, v - 26, u + 30, v + 26),
                          kpts_xy=np.array([[u, v]]), usable_kpt=lambda k, *_: k == 0)
    model = SimpleNamespace(predict_views=lambda images: {"wrist": [det]})
    detector = SimpleNamespace(get_detector=lambda: model, make_wrist_camera=lambda **_: cam)
    monkeypatch.setattr(P, "_imports", lambda: (FS, None, None, detector))
    est = P.Estimator()
    part = FS.PartState("target", "washer_m33", xyz, np.eye(3), pose_class=FS.FLAT)
    decoy = replace(part, name="decoy", pos=xyz + [0.04, 0, 0])
    est.state = FS.FastenerState(1, "test", {"target": part, "decoy": decoy}, {}, None,
                                 [FS.GoalState("target", "tray")])
    est.last_full = 1
    monkeypatch.setattr(est, "_out", lambda st: st)
    monkeypatch.setattr(est, "_measure_kit", lambda *_: None)
    monkeypatch.setattr(est, "_full", lambda _obs, step, first: setattr(est, "last_full", step))
    obs = {"images": {"wrist": np.zeros((cam.height, cam.width, 3), np.uint8)}}
    return est, cam, det, obs


@pytest.mark.parametrize("detector_motion_m,retains", [(0.003, True), (0.027, False)])
def test_packaged_hover_runs_once_and_followup_handles_motion(monkeypatch, detector_motion_m, retains):
    est, cam, det, obs = _estimator(monkeypatch)
    est._sam3_washer_segmenter = object()
    corrections = []

    def measure(rgb, bbox, camera, top_z, detector_xy, segmenter):
        assert camera is cam and top_z == pytest.approx(0.005) and tuple(bbox) == det.xyxy
        corrected = detector_xy + [0.004, 0.0]
        corrections.append(corrected)
        return corrected, {"reason": "accepted"}

    monkeypatch.setattr(P, "refine_washer_xy", measure)
    est.hint("verify", "target", 4)
    stock_xy = est.update(obs, 5).parts["target"].pos[:2]
    est.hint("grasp_hover", "decoy", 6)
    est.update(obs, 7)
    assert not corrections

    est.hint("grasp_hover", "target", 9)
    first = est.update(obs, 10).parts["target"].pos
    np.testing.assert_allclose(first[:2], stock_xy + [0.004, 0.0])
    assert first[2] == 0.0025

    det.kpts_xy[0] = cam.project(np.array([0.60 + detector_motion_m, 0.02, 0.0025]))[:2]
    later_xy = est.update(obs, 18).parts["target"].pos[:2]
    followup = next(x for x in est.log if x["kind"] == "sam3_washer_followup")
    assert followup["retained"] is retains
    np.testing.assert_allclose(later_xy, first[:2] if retains else stock_xy + [detector_motion_m, 0.0])

    est.hint("grasp_hover", "target", 19)
    est.update(obs, 20)
    assert len(corrections) == 1


@pytest.mark.parametrize("enabled", [False, True])
def test_packaged_flag_off_or_missing_weights_uses_stock_detector(monkeypatch, enabled):
    est, _cam, _det, obs = _estimator(monkeypatch, enabled=enabled)
    loads = []

    def missing(path, device):
        loads.append((path, device))
        raise FileNotFoundError("SAM weights missing")

    monkeypatch.setenv("RC_WEIGHTS_DIR", "/weights")
    monkeypatch.setattr(P, "load_washer_segmenter", missing)
    est.hint("verify", "target", 4)
    stock = est.update(obs, 5).parts["target"].pos.copy()
    est.hint("grasp_hover", "target", 9)
    np.testing.assert_array_equal(est.update(obs, 10).parts["target"].pos, stock)
    entries = [row for row in est.log if row["kind"] == "sam3_washer"]
    if enabled:
        assert loads == [(Path("/weights/sam3"), "auto")]
        assert len(entries) == 1 and entries[0]["reason"] == "unavailable"
    else:
        assert not loads and not entries


@pytest.mark.parametrize("warmup_error", [None, "boxed runtime unavailable"])
def test_packaged_startup_proves_default_on_and_reports_failed_warmup(monkeypatch, capsys, warmup_error):
    est, _, _, _ = _estimator(monkeypatch)
    events = []

    def warmup():
        events.append("warmup")
        if warmup_error:
            raise RuntimeError(warmup_error)

    segmenter = SimpleNamespace(warmup=warmup, device="cpu")

    def load(path, device):
        events.append(("load", path, device))
        return segmenter

    monkeypatch.setattr(P, "load_washer_segmenter", load)
    monkeypatch.setattr(P, "Estimator", lambda: est)
    monkeypatch.setattr(est.D, "warmup_detector", lambda: events.append("detect"), raising=False)
    monkeypatch.setattr(P, "_EST", None)
    monkeypatch.setenv("RC_WEIGHTS_DIR", "/weights")
    monkeypatch.setenv("RC_SAM3_WASHER_DEVICE", "cpu")
    P.load()

    assert events == [("load", Path("/weights/sam3"), "cpu"), "warmup", "detect"]
    printed = capsys.readouterr().out
    if warmup_error:
        assert "sam3_washer=unavailable" in printed and warmup_error in printed
        assert est._sam3_washer_segmenter is False
    else:
        assert "sam3_washer=ready device=cpu" in printed
        assert est._sam3_washer_segmenter is segmenter


def test_warmup_does_one_cached_boxed_forward(monkeypatch):
    calls = []

    def forward(self, rgb, bbox):
        calls.append((rgb.shape, bbox))

    monkeypatch.setattr(SAM.WasherSegmenter, "__call__", forward)
    segmenter = SAM.WasherSegmenter(None, None, "cpu", None)
    segmenter.warmup()
    segmenter.warmup()
    assert calls == [((64, 64, 3), (16.0, 16.0, 48.0, 48.0))]


def test_teacher_distinguishes_washer_pick_from_generic_relook(monkeypatch):
    est, _, _, _ = _estimator(monkeypatch)
    controller = TeacherController(RuntimeView(), est.state, hint_fn=est.hint)
    teacher = controller.teacher
    teacher.s = est.state
    teacher.platform = "sim"
    for method in ("go_high", "move", "gripper", "hold"):
        monkeypatch.setattr(teacher, method, lambda *_, **__: iter(()))

    list(teacher.relook("target", force=True))
    list(teacher.pick_washer("target"))

    assert [ev for _, ev, _ in controller.hints] == ["hover", "grasp_hover"]


def test_generic_hover_or_verify_cannot_start_washer_segmentation(monkeypatch):
    est, _, _, obs = _estimator(monkeypatch)
    calls = []
    est._sam3_washer_segmenter = lambda *_: calls.append(True) or []

    est.hint("hover", "target", 2)
    est.update(obs, 3)
    est.update(obs, 11)
    est.hint("verify", "target", 12)
    est.update(obs, 13)

    assert calls == []


@pytest.mark.parametrize("interrupt", [False, True])
def test_scheduled_valid_washer_view_requires_live_grasp_authority(monkeypatch, interrupt):
    est, camera, det, obs = _estimator(monkeypatch)
    xy = np.array([0.60, 0.02])
    mask = _ring(camera, xy)
    x, y, w, h = cv2.boundingRect(mask)
    valid = np.array([x, y, x + w, y + h])
    calls, est._sam3_washer_segmenter = _crop_predictions(obs["images"]["wrist"], valid, mask)
    det.xyxy = (1, *valid[1:])
    est.hint("grasp_hover", "target", 9)
    initial = est.update(obs, 10).parts["target"].pos[:2]
    assert est.log[-2]["reason"] == "invalid_box" and calls == []

    det.xyxy = valid
    if interrupt:
        est.hint("verify", "target", 13)
        est.update(obs, 14)
    followup = est.update(obs, 18).parts["target"].pos[:2]
    assert len(calls) == int(not interrupt)
    if interrupt:
        np.testing.assert_array_equal(followup, initial)
    else:
        assert est.log[-2]["reason"] == "accepted"
        assert np.linalg.norm(followup - xy) < np.linalg.norm(initial - xy)

    est.hint("grasp_hover", "target", 19)
    est.update(obs, 20)
    est.update(obs, 28)
    assert len(calls) == int(not interrupt)


def test_two_invalid_views_are_not_retried_for_the_same_target(monkeypatch):
    est, _, det, obs = _estimator(monkeypatch)
    valid = det.xyxy
    det.xyxy = (1, *valid[1:])
    calls = []
    est._sam3_washer_segmenter = lambda *_: calls.append(True) or []
    est.hint("grasp_hover", "target", 9)
    est.update(obs, 10)
    est.update(obs, 18)
    assert [row["reason"] for row in est.log if row["kind"] == "sam3_washer"] == ["invalid_box", "invalid_box"]

    det.xyxy = valid
    est.hint("grasp_hover", "target", 19)
    est.update(obs, 20)
    est.update(obs, 28)
    assert calls == []


def test_scheduled_second_views_share_the_two_forward_episode_cap(monkeypatch):
    est, _, det, obs = _estimator(monkeypatch)
    for name in ("second", "third"):
        est.state.parts[name] = replace(est.state.parts["target"], name=name)
        est.state.goals.append(FS.GoalState(name, "tray"))
    calls = []
    est._sam3_washer_segmenter = lambda *_: calls.append(True) or []
    valid = det.xyxy

    for name, step in zip(("target", "second", "third"), (5, 15, 25)):
        det.xyxy = (1, *valid[1:])
        est.hint("grasp_hover", name, step - 1)
        est.update(obs, step)
        det.xyxy = valid
        est.update(obs, step + 8)

    assert len(calls) == 2
    assert [(row["step"], row["part"]) for row in est.log if row.get("reason") == "no_usable_mask"] == [
        (13, "target"), (23, "second")]
