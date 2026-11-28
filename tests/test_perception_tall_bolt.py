"""Issue #73: standing / leaning bolt reconstruction behind RC_TALL_BOLT_FIX (default off).

Two real step-0 cases (det_real_v3 detections and self-calibrated tripod cameras, captured from the camera path on
engine 60b22ac), replayed through `reconstruct_parts`:
* a standing M30 at the far front corner, the right tripod's box cut by the frame (head keypoint unusable): the old
  single-view fill put the head at the shank's height, reading it 'lying' at z 0.10, 10+ cm off;
* a standing M24 that the left tripod sizes M30 and the right M24: two single-view parts, both 'lying'.
Plus the Estimator's leaning-from-tilt rule on a synthetic 'standing' estimate in front of the lean face.
"""
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "submission" / "teacher", ROOT / "submission" / "teacher" / "ghost" / "perception"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

D = pytest.importorskip("vlm_local.classical.detector")
from vlm_local.classical.vision import Camera  # noqa: E402

_CAM = {"fovy_deg": 54.9, "width": 640, "height": 360}
LEFT_A = Camera("left", np.array([1.0268, 0.3027, 0.1913]), np.array(
    [[-0.5938279959650454, -0.09825362636957115, 0.798570307558055],
     [0.8040828632656191, -0.03716640876071932, 0.5933543688744483],
     [-0.028619227989266704, 0.9944671351860048, 0.10107451124907071]]), **_CAM)
RIGHT_A = Camera("right", np.array([1.1237, -0.1966, 0.5601]), np.array(
    [[0.4485705786586461, -0.5638111057233376, 0.6934705999715308],
     [0.8915495033612938, 0.33666252448766126, -0.30298156323747716],
     [-0.06264119266168126, 0.7541719841446131, 0.6536824147193344]]), **_CAM)
LEFT_B = Camera("left", np.array([1.0268, 0.3027, 0.1913]), np.array(
    [[-0.5856209267616816, -0.08594947037438927, 0.8060153960571417],
     [0.8103860119176568, -0.08411507228336025, 0.5798268416544377],
     [0.017962233351793908, 0.9927423347259483, 0.11891179510834342]]), **_CAM)
RIGHT_B = Camera("right", np.array([1.1312, -0.2011, 0.5751]), np.array(
    [[0.43029522330205927, -0.6022224459602216, 0.6724389536494141],
     [0.9011041823023321, 0.3306764918799232, -0.2804715856468039],
     [-0.05345346986563451, 0.7266231370522651, 0.6849536796453091]]), **_CAM)


def _det(view, cls, conf, box, kp, kc):
    kpts = np.zeros((6, 2))
    kpts[:3] = kp
    kconf = np.zeros(6)
    kconf[:3] = kc
    return D.Detection2D(view, 0, cls, "bolt", conf, tuple(box), kpts, kconf)


def _fixture(x, y, yaw):
    return {"fixture_position": [x, y, 0.0], "fixture_yaw": yaw, "seats": {}, "seat_meta": {}}


CASE_A = dict(  # c_bore_st_b30, seed 3006, public: true standing M30 origin (0.8242, -0.3252, 0.0593)
    dets={"left": [_det("left", "bolt_m30x100", 0.95, (60.54, 195.36, 97.32, 277.33),
                        [[76.42, 224.69], [79.90, 264.77], [75.59, 194.28]], [1.0, 1.0, 0.999])],
          "right": [_det("right", "bolt_m30x100", 0.94, (142.93, 326.39, 195.11, 359.65),
                         [[167.24, 351.49], [180.39, 360.0], [150.46, 333.89]], [0.958, 0.150, 0.995])],
          "wrist": []},
    cams={"left": LEFT_A, "right": RIGHT_A}, fixture=(0.5711, -0.0237, -1.7880), truth=(0.8242, -0.3252),
    kit="bolt_m30x100")
CASE_B = dict(  # c_thru_st_b24w33, seed 3002, public: true standing M24 origin (0.7693, -0.3436, 0.0424)
    dets={"left": [_det("left", "bolt_m30x100", 0.940, (91.5, 198.0, 119.4, 249.7),
                        [[104.2, 216.5], [106.8, 243.6], [102.7, 197.9]], [1.0, 0.999, 0.999])],
          "right": [_det("right", "bolt_m24x70", 0.958, (148.0, 293.2, 184.8, 335.9),
                         [[162.8, 309.2], [173.3, 324.3], [155.4, 297.9]], [1.0, 0.999, 1.0])],
          "wrist": []},
    cams={"left": LEFT_B, "right": RIGHT_B}, fixture=(0.6030, -0.0189, -1.7144), truth=(0.7693, -0.3436),
    kit="bolt_m24x70")


def _bolts(case, flag, monkeypatch):
    monkeypatch.setenv("RC_TALL_BOLT_FIX", "1" if flag else "0")
    fx, fy, fyaw = case["fixture"]
    parts = D.reconstruct_parts(case["dets"], case["cams"], {}, _fixture(fx, fy, fyaw))
    return [p for p in parts if p["kind"] == "bolt"]


def _nearest(bolts, xy):
    return min(bolts, key=lambda p: math.dist(p["position"][:2], xy))


@pytest.mark.parametrize("case", [CASE_A, CASE_B], ids=["cut_box_m30", "cross_size_m24"])
def test_flag_off_keeps_old_behaviour(case, monkeypatch):
    b = _nearest(_bolts(case, False, monkeypatch), case["truth"])
    assert b["pose"] == "lying"                       # the failure the fix addresses (unchanged with the flag off)


@pytest.mark.parametrize("case", [CASE_A, CASE_B], ids=["cut_box_m30", "cross_size_m24"])
def test_tall_bolt_fix_stands_it_up(case, monkeypatch):
    bolts = _bolts(case, True, monkeypatch)
    assert len(bolts) == 1                            # one part, not one per tripod
    b = bolts[0]
    assert b["pose"] == "standing"
    assert b["class_name"] == case["kit"]
    assert math.dist(b["position"][:2], case["truth"]) < 0.012


def test_leaning_from_tilt(monkeypatch):
    """A 'standing' bolt estimate tilted 32 deg in front of the lean face becomes TILTED (then snapped onto the lean
    model); the same estimate upright, or tilted far from the block, stays as it was."""
    import ghost.perception as GP
    est = GP.Estimator()
    FS = est.FS
    fix, _seats = est._fixture(0.60, -0.02, -math.pi / 2)
    out, depth, span = est._lean_face()
    c, s = math.cos(fix.yaw), math.sin(fix.yaw)
    loc = depth * out + 0.03 * np.abs(out[::-1]) + 0.02 * out          # 2 cm out from the face, 3 cm along it
    pos = np.array([fix.x + c * loc[0] - s * loc[1], fix.y + s * loc[0] + c * loc[1], 0.03])
    th = math.radians(32)
    axis = np.array([math.sin(th), 0.0, -math.cos(th)])                 # tip -> head, head down
    kit = FS.KIT["bolt_m16x50"]

    def part(p, a):
        return FS.PartState("p0", kit.kit_id, p, est._rot("bolt", a), FS.STANDING, 0.9, 0, "")

    monkeypatch.setenv("RC_TALL_BOLT_FIX", "1")
    assert est._lean_from_tilt(part(pos, axis), fix).cls() == FS.TILTED
    assert est._lean_from_tilt(part(pos, np.array([0.0, 0.0, -1.0])), fix).cls() == FS.STANDING
    far = pos + np.array([0.0, -0.30, 0.0]) if abs(out[0]) > 0.5 else pos + np.array([0.30, 0.0, 0.0])
    assert est._lean_from_tilt(part(far, axis), fix).cls() == FS.STANDING
