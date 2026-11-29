from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from rc.oracle import fastener_state as fs
from rc.perception import fastener_source
from rc.perception.wrist_support import fit_support
from submission.fastener_v3.vlm_local.classical import detector as wrist_detector, vision


def scene(kit_id="washer_m16", pose="flat", surface="table"):
    fixture = fs.FixtureState(0.57, 0.02, -1.2, 0.115, (-0.026, 0.125), (0.125, 0.115))
    tray = fs.SeatState("tray", fs.TRAY, fixture.to_world(-0.0735, 0), 0.022, 0.004,
                        fixture.yaw, half=(0.0475, 0.111))
    pocket = fs.SeatState("hex_m24", fs.POCKET, fixture.to_world(0.074, -0.06), 0.115, 0.105,
                          fixture.yaw, chamfer=0.004, across_flats=0.041, flat_normal_yaw=fixture.yaw + np.pi / 2)
    floor, xy = {
        "table": (0.0, np.array([0.22, -0.04])),
        "block": (0.115, fixture.to_world(0.065, 0.052)),
        "tray": (tray.floor_z, tray.xy),
        "pocket": (pocket.floor_z, pocket.xy),
    }[surface]
    model = vision.KIT_PARTS[kit_id]
    yaw = pocket.flat_normal_yaw if surface == "pocket" else 0.23
    _, rotation, _ = vision._part_pose_world(model, "lying" if pose == "flat" else pose, 0, 0, yaw)
    solids = np.concatenate(vision._PART_PRIMS_CACHE[kit_id]["solids"]) @ rotation.T
    target = np.array([*xy, floor - solids[:, 2].min()])
    camera = vision.Camera("wrist", np.array([*(xy - [0.058, 0.013]), floor + 0.32]), np.eye(3), 50, 640, 360)
    extent, mask, hole = vision._rasterize_part_in_crop(model, target, rotation, camera, None)
    x0, y0, x1, y1 = extent
    img = np.full((360, 640, 3), 37, dtype=np.uint8)
    img[y0:y1, x0:x1][mask] = 221
    rows, cols = np.nonzero(mask | hole)
    box = (x0 + min(cols), y0 + min(rows), x0 + max(cols) + 1, y0 + max(rows) + 1)

    kit = fs.KIT[kit_id]
    if model.shape == "bolt":
        local = np.array([[-0.75 * kit.head_height, 0, 0], [kit.head_x, 0, 0], [kit.tip_x, 0, 0]])
    else:
        radius = (kit.outer_diameter if model.shape == "washer" else kit.across_flats) / 2
        local = np.array([[0, 0, 0], [radius, 0, 0], [0, radius, 0]])
    u, v, _ = camera.project(target + local @ rotation.T)
    keypoints = np.column_stack((u, v))
    det = SimpleNamespace(kind=model.shape, class_name=kit_id, conf=0.97, xyxy=box, kpts_xy=keypoints,
                          kpts_conf=np.ones(3), usable_kpt=lambda *_: True)
    track = fs.PartState("p0", kit_id, target + [0, 0, 0.054], rotation, pose)
    state = fs.FastenerState(0, "test", {"p0": track}, {tray.seat_id: tray, pocket.seat_id: pocket}, fixture, [])
    return img, det, camera, state, track, target


def estimate(img, det, camera, state, track, *, held=None):
    return fit_support(img, det, camera, state, track, track.cls(), track.R, vision, held=held)


@pytest.mark.parametrize(("kit_id", "pose", "surface", "support"), [
    ("washer_m16", "flat", "table", "table"),
    ("washer_m16", "flat", "block", "block"),
    ("washer_m16", "flat", "tray", "tray:tray"),
    ("nut_m24", "flat", "pocket", "pocket:hex_m24"),
    ("bolt_m16x50", "lying", "table", "table"),
    ("bolt_m16x50", "standing", "table", "table"),
])
def test_supported_surface_requires_matching_image_outline(kit_id, pose, surface, support):
    img, det, camera, state, track, target = scene(kit_id, pose, surface)
    result = estimate(img, det, camera, state, track)
    assert result.decision == "applied", result
    np.testing.assert_allclose(result.position, target, atol=1e-8)
    assert any(candidate["support"] == support for candidate in result.candidates)


@pytest.mark.parametrize("case", ["held", "noise", "unknown_pose", "invalid_keypoints", "wrong_kit", "nearby", "clipped"])
def test_ambiguous_evidence_keeps_legacy(case):
    img, det, camera, state, track, target = scene()
    if case == "noise":
        img[:] = 37
    elif case == "unknown_pose":
        track = replace(track, pose_class="tilted")
    elif case == "invalid_keypoints":
        det.usable_kpt = lambda k, *_: k != 0
    elif case == "wrong_kit":
        det.class_name = "washer_m20"
    elif case == "nearby":
        state.parts["p1"] = fs.PartState("p1", "bolt_m16x50", target + [0.01, 0, 0.03], np.eye(3), "standing")
    elif case == "clipped":
        det.xyxy = (1, *det.xyxy[1:])
    result = estimate(img, det, camera, state, track, held="p0" if case == "held" else None)
    assert result.position is None


def test_current_supported_height_keeps_legacy_xy():
    img, det, camera, state, track, target = scene(surface="block")
    track = replace(track, pos=target + [0.004, 0.002, 0])
    state.parts["p0"] = track
    result = estimate(img, det, camera, state, track)
    assert result.decision == "keep_current"
    assert result.position is None


def test_clear_outline_can_raise_part_to_block():
    img, det, camera, state, track, target = scene(surface="block")
    track = replace(track, pos=target - [0, 0, 0.06])
    state.parts["p0"] = track
    result = estimate(img, det, camera, state, track)
    assert result.decision == "applied"
    np.testing.assert_allclose(result.position, target, atol=1e-8)


def test_cell_adapter_renames_wrist_receipts_without_mutating_state():
    _, _, _, state, _, _ = scene()
    state.extra["wrist_stamps"] = {"p0": 21}
    adapter = fastener_source.CellPerceptionSource.__new__(fastener_source.CellPerceptionSource)
    adapter.to_engine = {"p0": "washer_m16"}
    assert adapter._rename(state).extra["wrist_stamps"] == {"washer_m16": 21}
    assert state.extra["wrist_stamps"] == {"p0": 21}


@pytest.mark.parametrize(("flag", "valid_center", "receipt"), [
    (None, True, False), ("RC_HOVER_LOOK_CORRECT", True, True), ("RC_HOVER_LOOK_CORRECT", False, False),
    ("RC_WRIST_SUPPORT_FIT", True, True),
])
def test_per_part_receipt_only_for_valid_associated_wrist(monkeypatch, flag, valid_center, receipt):
    img, det, camera, state, track, _ = scene()
    prior = {"p7": 2}
    state.extra["wrist_stamps"] = prior
    for option in ("RC_HOVER_LOOK_CORRECT", "RC_WRIST_SUPPORT_FIT"):
        monkeypatch.delenv(option, raising=False)
    if flag:
        monkeypatch.setenv(flag, "1")
    det.usable_kpt = lambda k, *_: valid_center or k != 0
    detector = SimpleNamespace(predict_views=lambda _: {"wrist": [det]})
    api = SimpleNamespace(get_detector=lambda: detector, make_wrist_camera=lambda **_: camera)
    monkeypatch.setattr(fastener_source, "_imports", lambda: (fs, None, vision, api))
    monkeypatch.setattr(fastener_source, "_decode", lambda _: img)
    estimator = fastener_source.Estimator()
    estimator.state = state
    assert estimator._wrist_relook({}, 12, track.name)
    assert prior == {"p7": 2}
    stamps = estimator.state.extra["wrist_stamps"]
    assert stamps == ({"p7": 2, "p0": 12} if receipt else {"p7": 2})
    assert any(row["kind"] == "wrist_support_fit" for row in estimator.log) == (flag == "RC_WRIST_SUPPORT_FIT")


@pytest.mark.parametrize(("raw_kit", "confidence", "keypoint_conf", "measured_kit", "receipt"), [
    ("washer_m16", 0.97, 0.98, None, True),
    ("washer_m12", 0.97, 0.98, None, False),
    ("washer_m12", 0.35, 0.98, "washer_m12", False),
    ("washer_m16", 0.35, 0.98, None, False),
    ("washer_m16", float("nan"), 0.98, None, False),
    ("washer_m16", 0.97, 0.35, None, False),
    ("washer_m16", 0.97, float("nan"), None, False),
    ("washer_m16", 0.97, 0.98, "washer_m12", False),
])
def test_actionable_receipt_requires_raw_kit_and_confident_evidence(
    monkeypatch, raw_kit, confidence, keypoint_conf, measured_kit, receipt,
):
    img, det, camera, state, track, target = scene()
    state.parts[track.name] = replace(track, pos=target)
    state.extra["wrist_stamps"] = {track.name: 5}
    det = wrist_detector.Detection2D("wrist", 0, raw_kit, det.kind, confidence, det.xyxy,
                                     det.kpts_xy, np.array([keypoint_conf, 0.98, 0.98]))
    detector = SimpleNamespace(predict_views=lambda _: {"wrist": [det]})
    api = SimpleNamespace(get_detector=lambda: detector, make_wrist_camera=lambda **_: camera)
    monkeypatch.setenv("RC_HOVER_LOOK_CORRECT", "1")
    monkeypatch.delenv("RC_WRIST_SUPPORT_FIT", raising=False)
    monkeypatch.setattr(fastener_source, "_imports", lambda: (fs, None, vision, api))
    monkeypatch.setattr(fastener_source, "_decode", lambda _: img)
    estimator = fastener_source.Estimator()
    estimator.state = state
    monkeypatch.setattr(estimator, "_measure_kit", lambda *_: measured_kit)

    assert estimator._wrist_relook({}, 12, track.name)
    assert estimator.state.parts[track.name].stamp == 12
    assert estimator.state.parts[track.name].kit_id == (measured_kit or track.kit_id)
    assert estimator.state.extra["wrist_stamps"][track.name] == (12 if receipt else 5)
