"""Perception compute fixes (audit #5): cameras-only classical, per-episode tripod cache, step-0 detection reuse,
world-frame robot capsules. Needs the contestant engine (RC_ENGINE); detector checks also need RC_WEIGHTS_DIR."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ENGINE = os.environ.get("RC_ENGINE", "")
pytestmark = pytest.mark.skipif(not ENGINE or not Path(ENGINE).is_dir(), reason="needs RC_ENGINE")
for p in (str(ROOT), str(ROOT / "submission" / "teacher" / "ghost" / "perception")):
    if p not in sys.path:
        sys.path.insert(0, p)


@pytest.fixture(scope="module")
def scene():
    from rc.common.types import obs_to_envelope
    from rc.sim.tabletop_env import TabletopCell
    cell = TabletopCell(render=True)
    obs = cell.reset("bolt_and_nut_to_fixture", 7001)
    env = obs_to_envelope(obs, "speedtest-0", cameras=("wrist", "left", "right"), goal_camera="goal")
    return cell, env


def _mjdata(cell):
    import mujoco
    for k in dir(cell.env):
        try:
            v = getattr(cell.env, k)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(v, mujoco.MjData):
            return v
    pytest.skip("no MjData on the cell")


def test_capsules_in_world_frame(scene, monkeypatch):
    import mujoco
    from vlm_local.classical import vision as V
    cell, env = scene
    d = _mjdata(cell)
    wrist3 = d.xpos[mujoco.mj_name2id(d.model, mujoco.mjtObj.mjOBJ_BODY, "wrist_3_link")]
    base = d.xpos[mujoco.mj_name2id(d.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")]
    monkeypatch.setenv("RC_CAPSULE_WORLD", "1")
    caps = V._ur12e_capsules(env["proprio"])
    assert np.allclose(caps[0][0], base, atol=1e-3)
    assert min(np.linalg.norm(c[0] - wrist3) for c in caps) < 0.005
    monkeypatch.setenv("RC_CAPSULE_WORLD", "0")
    old = V._ur12e_capsules(env["proprio"])
    assert np.allclose(caps[3][0] - old[3][0], V._cell.BASE_WORLD)


def test_cameras_only_matches_full_classical(scene):
    from vlm_local.classical import vision as V
    _, env = scene
    hint = V._wrist_fixture_hint(env)
    full = V._estimate_scene_classical(env, fixture_hint=hint)
    cams = V._estimate_scene_classical(env, fixture_hint=hint, cameras_only=True)
    assert cams["parts"] == []
    for k in ("seats", "fixture_position", "fixture_yaw", "fixture_confidence", "camera_calibration"):
        assert cams[k] == full[k], k
    for v in ("left", "right"):
        assert np.array_equal(cams["cameras"][v].pos, full["cameras"][v].pos)
        assert np.array_equal(cams["cameras"][v].mat, full["cameras"][v].mat)


def test_tripod_cache_per_episode(scene, monkeypatch):
    from vlm_local.classical import vision as V
    _, env = scene
    monkeypatch.setenv("RC_TRIPOD_CACHE", "1")
    a = V._tripod_cameras(env, None)
    later = dict(env, step=40)
    assert V._tripod_cameras(later, None) is a
    assert V._tripod_cameras(env, None) is not a                 # a step-0 request recalibrates
    other = dict(env, episode_id="speedtest-1", step=40)
    assert V._tripod_cameras(other, None) is not V._TRIPOD_CACHE.get("speedtest-0")


def test_step0_detection_reuse_is_identical(scene, monkeypatch):
    from vlm_local.classical import detector as D
    from vlm_local.classical import vision as V
    if not (D.detector_enabled() and D.detector_weights_path().is_file()):
        pytest.skip("no detector weights")
    _, env = scene
    monkeypatch.setenv("RC_STEP0_DET_REUSE", "0")
    D._PRED_MEMO = None
    ref = V.estimate_scene(env)
    monkeypatch.setenv("RC_STEP0_DET_REUSE", "1")
    calls = []
    pv = D._YOLOPartDetector.predict_views
    monkeypatch.setattr(D._YOLOPartDetector, "predict_views", lambda self, imgs: calls.append(1) or pv(self, imgs))
    new = V.estimate_scene(env)
    assert V._at_home(env) and len(calls) == 1          # one batched YOLO call instead of wrist + batch
    assert [p["kind"] for p in new["parts"]] == [p["kind"] for p in ref["parts"]]
    for a, b in zip(new["parts"], ref["parts"]):
        assert np.allclose(a["position"], b["position"], atol=1e-4)
