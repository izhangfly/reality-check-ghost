"""Tests for Issue #220 (RC_ORDINAL_SURVEY / TeacherConfig.ordinal_survey):
resolve missing size evidence before grasping an underdetermined middle-ranked part
without breaking goal-photo-rescued or 3-size controls.
"""
from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submission" / "teacher"
PERC = SUB / "ghost" / "perception"
for p in (str(ROOT), str(SUB), str(PERC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rc.oracle import fastener_state as FS  # noqa: E402
from rc.oracle.fastener_teacher import Teacher, TeacherConfig  # noqa: E402
from rc.perception.fastener_source import Estimator  # noqa: E402
from rc.planner.fastener_planner import plan  # noqa: E402
from ghost import goal_views as GV  # noqa: E402
from ghost.arm import NumpyArm  # noqa: E402
from ghost.robot import JudgeRobot  # noqa: E402
from ghost.runtime_view import RuntimeView  # noqa: E402

SEATS = {
    "tray": (0.59, 0.15, 0.022),
    "bore_m16": (0.667, 0.154, 0.115),
    "bore_m24": (0.667, 0.236, 0.115),
    "bore_m30": (0.667, 0.068, 0.115),
    "hex_m24": (0.737, 0.068, 0.115),
    "hex_m30": (0.737, 0.228, 0.115),
    "hex_m36": (0.737, 0.145, 0.115),
}


def _P(kit: str, x: float, y: float, z: float = 0.002, conf: float = 0.9, pose: str = "flat") -> dict:
    return {"kit": kit, "shape": kit.split("_")[0], "pos": (x, y, z), "material": None, "confidence": conf, "pose": pose}


def _make_state(parts_spec: list[tuple[str, str, tuple[float, float, float], float]],
                goals: list[FS.GoalState], ordered: bool = False, extra: dict | None = None,
                table_z: float = -0.187) -> FS.FastenerState:
    fx = FS.FixtureState(0.60, 0.01, -math.pi / 2, table_z + 0.115, (-0.026, 0.125), (0.125, 0.115))
    seats = {
        "tray": FS.SeatState("tray", FS.TRAY, np.array([0.60, 0.08]), table_z + 0.022, table_z + 0.004,
                             fx.yaw, half=(0.0475, 0.111)),
        "bore_m16": FS.SeatState("bore_m16", FS.HOLE, np.array([0.60, 0.00]), table_z + 0.115, table_z + 0.060,
                                 fx.yaw, diameter=0.020, chamfer=0.008),
        "bore_m24": FS.SeatState("bore_m24", FS.HOLE, np.array([0.68, 0.00]), table_z + 0.115, table_z + 0.040,
                                 fx.yaw, diameter=0.028, chamfer=0.008),
        "bore_m30": FS.SeatState("bore_m30", FS.HOLE, np.array([0.52, 0.00]), table_z + 0.115, table_z + 0.010,
                                 fx.yaw, diameter=0.035, chamfer=0.008),
        "hex_m24": FS.SeatState("hex_m24", FS.POCKET, np.array([0.52, -0.07]), table_z + 0.115, table_z + 0.105,
                                fx.yaw, across_flats=0.041, chamfer=0.004),
        "hex_m30": FS.SeatState("hex_m30", FS.POCKET, np.array([0.68, -0.07]), table_z + 0.115, table_z + 0.102,
                                fx.yaw, across_flats=0.051, chamfer=0.004),
        "hex_m36": FS.SeatState("hex_m36", FS.POCKET, np.array([0.60, -0.07]), table_z + 0.115, table_z + 0.100,
                                fx.yaw, across_flats=0.060, chamfer=0.004),
    }
    parts = {}
    for name, kit, pos, conf in parts_spec:
        shape = FS.KIT[kit].shape
        cls = FS.LYING if shape == "bolt" else FS.FLAT
        R = np.eye(3)
        parts[name] = FS.PartState(name, kit, np.asarray(pos, float), R, cls, conf, 0)
    return FS.FastenerState(0, "test_220", parts, seats, fx, list(goals), ordered, table_z=table_z,
                            extra=dict(extra or {}))


# --------------------------------------------------------------------------- 1. Planner metadata tests
class TestPlannerOrdinalUncertainty:
    @pytest.mark.parametrize("instr", [
        "Put the middle-sized washer in the tray.",
        "Pick up the medium washer and put it in the tray.",
        "Put the second-smallest washer in the tray.",
        "Put the second-largest washer in the tray.",
        "Put the middle of the three washers in the tray.",
        "Drop the washer of middle size into the tray.",
    ])
    def test_underdetermined_middle_washer_flagged_without_dropping_goal(self, instr: str):
        parts = [_P("washer_m33", 0.88, -0.20), _P("washer_m16", 0.59, -0.31), _P("nut_m12", 0.60, -0.25)]
        p = plan(instr, parts, SEATS)
        # Initial inspectable goal binding is preserved (identical to flag-off)
        assert len(p.goals) == 1
        assert p.goals[0].part == 0 and p.goals[0].dest == "tray"
        assert len(p.ordinal_uncertain) == 1
        u = p.ordinal_uncertain[0]
        assert u["part"] == 0 and u["kind"] == "washer" and u["rel_size"] == "mid"
        assert u["seen_sizes"] == [16, 33]

    def test_size_agnostic_nuts_and_bolts(self):
        # Missing middle nut M30 (with clutter M12/M16 nuts that have no hex pocket)
        nuts = [_P("nut_m24", 0.70, -0.20), _P("nut_m36", 0.85, -0.25),
                _P("nut_m12", 0.60, -0.30), _P("nut_m16", 0.65, -0.35)]
        pn = plan("Seat the middle-sized nut in its pocket.", nuts, SEATS)
        assert len(pn.goals) == 1 and pn.goals[0].part == 0 and pn.goals[0].dest == "hex_m24"
        assert len(pn.ordinal_uncertain) == 1
        assert pn.ordinal_uncertain[0]["part"] == 0
        assert pn.ordinal_uncertain[0]["kind"] == "nut"
        assert pn.ordinal_uncertain[0]["seen_sizes"] == [24, 36]

        # Missing middle bolt M24
        bolts = [_P("bolt_m16x50", 0.62, -0.20, pose="lying"), _P("bolt_m30x100", 0.82, -0.25, pose="lying")]
        pb = plan("Put the middle-sized bolt in the hole that matches its size.", bolts, SEATS)
        assert len(pb.goals) == 1 and pb.goals[0].part == 1 and pb.goals[0].dest == "bore_m30"
        assert len(pb.ordinal_uncertain) == 1
        assert pb.ordinal_uncertain[0]["kind"] == "bolt"
        assert pb.ordinal_uncertain[0]["seen_sizes"] == [16, 30]

    def test_three_sizes_control_not_uncertain(self):
        washers3 = [_P("washer_m16", 0.59, -0.31), _P("washer_m20", 0.84, -0.50), _P("washer_m33", 0.88, -0.20)]
        p = plan("Put the middle-sized washer in the tray.", washers3, SEATS)
        assert len(p.goals) == 1 and p.goals[0].part == 1 and p.goals[0].dest == "tray"
        assert p.ordinal_uncertain == []

        bolts3 = [_P("bolt_m16x50", 0.62, -0.20), _P("bolt_m24x70", 0.72, -0.25), _P("bolt_m30x100", 0.82, -0.30)]
        pb = plan("Put the middle-sized bolt in its hole.", bolts3, SEATS)
        assert len(pb.goals) == 1 and pb.goals[0].part == 1 and pb.goals[0].dest == "bore_m24"
        assert pb.ordinal_uncertain == []

    def test_extreme_ordinals_and_explicit_sizes_not_uncertain(self):
        washers2 = [_P("washer_m16", 0.59, -0.31), _P("washer_m33", 0.88, -0.20)]
        assert plan("Put the smallest washer in the tray.", washers2, SEATS).ordinal_uncertain == []
        assert plan("Put the largest washer in the tray.", washers2, SEATS).ordinal_uncertain == []
        assert plan("Put the 16 mm washer in the tray.", washers2, SEATS).ordinal_uncertain == []


# --------------------------------------------------------------------------- 2. Goal-views confirmation tests
class TestGoalViewsOrdinalConfirmation:
    def test_goal_photo_rescue_marks_confirmed_and_preserves_swap(self):
        st = _make_state(
            [("p0", "washer_m33", (0.88, -0.20, 0.002), 0.95),
             ("p1", "washer_m16", (0.59, -0.31, 0.002), 0.95)],
            [FS.GoalState("p0", "tray")],
            extra={"ordinal_uncertain": [{"part": "p0", "kind": "washer", "rel_size": "mid", "seen_sizes": [16, 33]}]},
            table_z=0.0,
        )
        # Goal views show p0 stationary, p1 moved -> cross_check swaps p0 -> p1!
        gv = {
            "parts": {
                "p0": {"views": {"left": {"frac": 0.0}}, "moved": False, "changed": False, "still": True, "kit": "washer_m33", "shape": "washer"},
                "p1": {"views": {"left": {"frac": 0.82}}, "moved": True, "changed": True, "still": False, "kit": "washer_m16", "shape": "washer"},
            },
            "seats": {},
        }
        goals, kits, notes = GV.cross_check(list(st.goals), False, st.parts, st.seats, gv, FS)
        assert len(goals) == 1 and goals[0].part == "p1"
        extra = GV._annotate_extra(st.extra, list(st.goals), goals, gv)
        assert extra["ordinal_uncertain"][0]["part"] == "p1"
        assert extra["ordinal_uncertain"][0]["gv_confirmed"] is True
        assert extra["ordinal_uncertain"][0]["gv_still"] is False

    def test_both_stationary_leaves_unconfirmed(self):
        st = _make_state(
            [("p0", "washer_m33", (0.88, -0.20, 0.002), 0.95),
             ("p1", "washer_m16", (0.59, -0.31, 0.002), 0.95)],
            [FS.GoalState("p0", "tray")],
            extra={"ordinal_uncertain": [{"part": "p0", "kind": "washer", "rel_size": "mid", "seen_sizes": [16, 33]}]},
            table_z=0.0,
        )
        gv = {
            "parts": {
                "p0": {"views": {"left": {"frac": 0.0}}, "moved": False, "changed": False, "still": True, "kit": "washer_m33", "shape": "washer"},
                "p1": {"views": {"left": {"frac": 0.0}}, "moved": False, "changed": False, "still": True, "kit": "washer_m16", "shape": "washer"},
            },
            "seats": {},
        }
        goals, kits, notes = GV.cross_check(list(st.goals), False, st.parts, st.seats, gv, FS)
        assert len(goals) == 1 and goals[0].part == "p0"
        extra = GV._annotate_extra(st.extra, list(st.goals), goals, gv)
        assert extra["ordinal_uncertain"][0]["part"] == "p0"
        assert extra["ordinal_uncertain"][0]["gv_confirmed"] is False
        assert extra["ordinal_uncertain"][0]["gv_still"] is True


# --------------------------------------------------------------------------- 3. Estimator spot extraction + replan_ordinal
class _FakeCam:
    """Minimal orthographic-like camera for deterministic ray projection tests."""
    def __init__(self, width: int = 640, height: int = 360):
        self.width = width
        self.height = height

    def project(self, pts: np.ndarray):
        # map world (x, y) linearly into pixels: u = (x - 0.5) * 400 + 200, v = (y + 0.5) * 400 + 50
        p = np.asarray(pts, float)
        u = (p[:, 0] - 0.5) * 400.0 + 200.0
        v = (p[:, 1] + 0.5) * 400.0 + 50.0
        d = np.full(len(p), 0.6)
        return u, v, d

    def intersect_z(self, u: float, v: float, z: float):
        x = (u - 200.0) / 400.0 + 0.5
        y = (v - 50.0) / 400.0 - 0.5
        return np.array([x, y, z], float)


class _FakeDet2D:
    def __init__(self, kind: str, class_name: str, conf: float, uv: tuple[float, float]):
        self.kind = kind
        self.class_name = class_name
        self.conf = conf
        self._uv = uv

    def anchor_uv(self, w: int, h: int):
        return self._uv


def _make_stub_estimator(vision_fn, det2d_map=None) -> Estimator:
    est = Estimator.__new__(Estimator)
    est.FS = FS
    from rc.planner import fastener_planner as PL
    est.PL = PL
    est.V = SimpleNamespace(estimate_scene=vision_fn)
    fake_det = SimpleNamespace(predict_views=lambda imgs: det2d_map or {})
    est.D = SimpleNamespace(
        get_detector=lambda: fake_det,
        build_nominal_cameras=lambda obs, imgs: {"left": _FakeCam()},
        make_wrist_camera=lambda **k: _FakeCam(),
    )
    est.refresh = 60
    est.match_radius = 0.07
    est.state = None
    est.fixture_info = None
    est.last_full = -10**9
    est.pending = []
    est.held = None
    est._last_wrist = None
    est._size_votes = {}
    est._edge_axis = {}
    est._expect = {}
    est._open_claim = None
    est.followup = None
    est.followup_steps = 8
    est.stale_steps = 20
    est.log = []
    est._rest_free = set()
    est._approached = {}
    est._ordinal_uncertain = []
    est._step0_obs = None
    est._step0_cams = {}
    est._gv_cache = None
    est._base_world = lambda: np.zeros(3)
    return est


class TestEstimatorOrdinalReplan:
    def test_unmatched_single_view_2d_ray_and_rebind_to_m20(self):
        cam = _FakeCam()
        # Step 0 sees M16 at (0.59, -0.31) and M33 at (0.88, -0.20). M20 at (0.84, -0.50) is ONLY a 0.257 left 2D det.
        step0_parts = [
            {"kind": "washer_m33", "shape": "washer", "position": [0.88, -0.20, 0.002], "axis": [0, 0, 1], "confidence": 0.95, "pose": "lying", "views": ["left", "right"]},
            {"kind": "washer_m16", "shape": "washer", "position": [0.59, -0.31, 0.002], "axis": [0, 0, 1], "confidence": 0.94, "pose": "lying", "views": ["right", "wrist"]},
        ]
        # After wrist survey look over (0.84, -0.50), M20 is now detected in 3D!
        survey_parts = step0_parts + [
            {"kind": "washer_m20", "shape": "washer", "position": [0.84, -0.50, 0.002], "axis": [0, 0, 1], "confidence": 0.91, "pose": "lying", "views": ["wrist"]},
        ]
        scene_holder = {"parts": step0_parts}

        def fake_estimate_scene(obs):
            return {
                "parts": list(scene_holder["parts"]),
                "fixture_position": [0.60, 0.01, 0.0],
                "fixture_yaw": -math.pi / 2,
                "fixture_confidence": 0.99,
                "cameras": {"left": cam},
            }

        u_m33, v_m33, _ = cam.project(np.array([[0.88, -0.20, 0.002]]))
        u_m20, v_m20, _ = cam.project(np.array([[0.84, -0.50, 0.002]]))
        dets_2d = {
            "left": [
                _FakeDet2D("washer", "washer_m33", 0.93, (float(u_m33[0]), float(v_m33[0]))),  # matched -> ignored
                _FakeDet2D("washer", "washer_m12", 0.257, (float(u_m20[0]), float(v_m20[0]))),  # unmatched >= 0.20!
                _FakeDet2D("washer", "washer_m12", 0.15, (300.0, 100.0)),                      # below 0.20 -> ignored
                _FakeDet2D("nut", "nut_m12", 0.85, (250.0, 100.0)),                            # wrong shape -> ignored
            ]
        }
        est = _make_stub_estimator(fake_estimate_scene, dets_2d)
        img_dummy = np.zeros((360, 640, 3), dtype=np.uint8)
        obs0 = {"instruction": "Put the middle-sized washer in the tray.", "task_id": "s6_36_size_washer",
                "images": {"left": img_dummy}}

        st0 = est.update(obs0, 0)
        assert len(st0.goals) == 1
        assert st0.parts[st0.goals[0].part].kit_id == "washer_m33"
        assert len(st0.extra["ordinal_uncertain"]) == 1

        # Lazy prep extracts the unmatched 0.257 left ray onto table z + 0.003
        est.hint("ordinal_prep", "", 1)
        st1 = est.update(obs0, 1)
        spots = st1.extra["ordinal_spots"]
        assert len(spots) == 1
        assert spots[0]["kind"] == "washer" and spots[0]["conf"] == pytest.approx(0.257, abs=1e-3)
        assert spots[0]["xy"] == pytest.approx([0.84, -0.50], abs=1e-3)

        # Survey look discovers washer_m20 -> replan_ordinal rebinds to washer_m20 and clears uncertainty
        scene_holder["parts"] = survey_parts
        est.hint("replan_ordinal", "", 30)
        st2 = est.update(obs0, 30)
        assert len(st2.goals) == 1
        assert st2.parts[st2.goals[0].part].kit_id == "washer_m20"
        assert st2.goals[0].seat == "tray"
        assert st2.extra["ordinal_uncertain"] == []

    def test_replan_ordinal_bolt_rebinds_part_and_matching_bore(self):
        step0_parts = [
            {"kind": "bolt_m16x50", "shape": "bolt", "position": [0.60, -0.25, 0.012], "axis": [1, 0, 0], "confidence": 0.92, "pose": "lying", "views": ["left", "right"]},
            {"kind": "bolt_m30x100", "shape": "bolt", "position": [0.82, -0.25, 0.023], "axis": [1, 0, 0], "confidence": 0.93, "pose": "lying", "views": ["left", "right"]},
        ]
        survey_parts = step0_parts + [
            {"kind": "bolt_m24x70", "shape": "bolt", "position": [0.75, -0.45, 0.018], "axis": [1, 0, 0], "confidence": 0.90, "pose": "lying", "views": ["wrist"]},
        ]
        holder = {"parts": step0_parts}
        est = _make_stub_estimator(lambda obs: {
            "parts": list(holder["parts"]), "fixture_position": [0.60, 0.01, 0.0],
            "fixture_yaw": -math.pi / 2, "fixture_confidence": 0.99, "cameras": {},
        })
        obs0 = {"instruction": "Put the middle-sized bolt in the hole that matches its size.", "task_id": "size_bolt", "images": {}}
        st0 = est.update(obs0, 0)
        assert st0.parts[st0.goals[0].part].kit_id == "bolt_m30x100"
        assert st0.goals[0].seat == "bore_m30"
        assert len(st0.extra["ordinal_uncertain"]) == 1

        holder["parts"] = survey_parts
        est.hint("replan_ordinal", "", 25)
        st1 = est.update(obs0, 25)
        assert st1.parts[st1.goals[0].part].kit_id == "bolt_m24x70"
        assert st1.goals[0].seat == "bore_m24"
        assert st1.extra["ordinal_uncertain"] == []

    def test_replan_ordinal_keeps_original_binding_when_nothing_new_found(self):
        step0_parts = [
            {"kind": "washer_m33", "shape": "washer", "position": [0.88, -0.20, 0.002], "axis": [0, 0, 1], "confidence": 0.95, "pose": "lying", "views": ["left", "right"]},
            {"kind": "washer_m16", "shape": "washer", "position": [0.59, -0.31, 0.002], "axis": [0, 0, 1], "confidence": 0.94, "pose": "lying", "views": ["right", "wrist"]},
        ]
        est = _make_stub_estimator(lambda obs: {
            "parts": list(step0_parts), "fixture_position": [0.60, 0.01, 0.0],
            "fixture_yaw": -math.pi / 2, "fixture_confidence": 0.99, "cameras": {},
        })
        obs0 = {"instruction": "Put the middle-sized washer in the tray.", "task_id": "s6_36_size_washer", "images": {}}
        st0 = est.update(obs0, 0)
        orig_part = st0.goals[0].part
        est.hint("replan_ordinal", "", 20)
        st1 = est.update(obs0, 20)
        assert len(st1.goals) == 1 and st1.goals[0].part == orig_part
        assert len(st1.extra["ordinal_uncertain"]) == 1

    def test_replan_ordinal_goal_views_recheck_recovers_misread_discovered_part(self):
        cam = _FakeCam()
        step0_parts = [
            {"kind": "washer_m33", "shape": "washer", "position": [0.88, -0.20, 0.002], "axis": [0, 0, 1], "confidence": 0.95, "pose": "lying", "views": ["left", "right"]},
            {"kind": "washer_m16", "shape": "washer", "position": [0.59, -0.31, 0.002], "axis": [0, 0, 1], "confidence": 0.94, "pose": "lying", "views": ["right", "wrist"]},
        ]
        # Survey discovers the physical M20 at (0.84, -0.45), but misreads its class as washer_m12!
        survey_parts = step0_parts + [
            {"kind": "washer_m12", "shape": "washer", "position": [0.84, -0.45, 0.002], "axis": [0, 0, 1], "confidence": 0.88, "pose": "lying", "views": ["wrist"]},
        ]
        holder = {"parts": step0_parts}
        est = _make_stub_estimator(lambda obs: {
            "parts": list(holder["parts"]), "fixture_position": [0.60, 0.01, 0.0],
            "fixture_yaw": -math.pi / 2, "fixture_confidence": 0.99, "cameras": {"left": cam},
        })
        obs0 = {"instruction": "Put the middle-sized washer in the tray.", "task_id": "s6_36_size_washer", "images": {}}
        st0 = est.update(obs0, 0)

        # Build synthetic step-0 goal diff: bright change ONLY around (0.84, -0.45), stationary everywhere else!
        diff = np.zeros((360, 640), dtype=np.float32)
        u_new, v_new, _ = cam.project(np.array([[0.84, -0.45, 0.002]]))
        yy, xx = np.mgrid[0:360, 0:640]
        diff[(xx - float(u_new[0])) ** 2 + (yy - float(v_new[0])) ** 2 <= 18.0 ** 2] = 60.0
        # Add f attribute expected by _disc_change
        cam.f = 400.0
        gv0 = {
            "parts": {n: GV._score_part(p, {"left": diff}, {"left": cam}) for n, p in est.state.parts.items()},
            "seats": {},
        }
        est.state = replace(est.state, extra=GV._annotate_extra(est.state.extra, list(est.state.goals), list(est.state.goals), gv0))
        est._gv_cache = (est.fixture_info, {"left": diff}, {"left": cam}, gv0)

        # Now survey finds the misread part; planner picks M16 (middle of 12,16,33), then goal_views.recheck swaps to the moved part!
        holder["parts"] = survey_parts
        est.hint("replan_ordinal", "", 30)
        st1 = est.update(obs0, 30)
        assert len(st1.goals) == 1
        assert np.allclose(st1.parts[st1.goals[0].part].pos[:2], [0.84, -0.45], atol=1e-3)
        assert st1.extra["goal_views"]["parts"][st1.goals[0].part]["changed"] is True


# --------------------------------------------------------------------------- 4. Teacher end-to-end state-machine tests
class _MockSurveySource:
    """StateSource for testing Teacher's ordinal survey state machine without MuJoCo."""
    inhand_reliable = False

    def __init__(self, state: FS.FastenerState, discover_at: tuple[float, float] | None = None,
                 discover_kit: str = "washer_m20", spots: list[dict] | None = None):
        self.state = state
        self.discover_at = None if discover_at is None else np.asarray(discover_at, float)
        self.discover_kit = discover_kit
        self.spots = list(spots or [])
        self.hints: list[tuple[int, str, str]] = []
        self.look_xy: list[np.ndarray] = []
        self.view: RuntimeView | None = None

    def observe(self, step: int) -> FS.FastenerState:
        return replace(self.state, step=step)

    def hint(self, event: str, part: str, step: int) -> None:
        self.hints.append((step, event, part))
        if event == "ordinal_prep":
            self.state = replace(self.state, extra={**(self.state.extra or {}), "ordinal_spots": list(self.spots)})
        elif event == "replan_ordinal":
            p_site, _ = self.view.site_pose()
            self.look_xy.append(p_site[:2].copy())
            if self.discover_at is not None and float(np.linalg.norm(p_site[:2] - self.discover_at)) < 0.16:
                parts = dict(self.state.parts)
                parts["p_mid"] = FS.PartState(
                    "p_mid", self.discover_kit,
                    np.array([float(self.discover_at[0]), float(self.discover_at[1]), self.state.table_z + 0.002]),
                    np.eye(3), FS.FLAT, 0.92, step,
                )
                extra = {**(self.state.extra or {}), "ordinal_uncertain": []}
                self.state = replace(self.state, parts=parts, goals=[FS.GoalState("p_mid", "tray")], extra=extra)


def _step_teacher_until(src: _MockSurveySource, cfg: TeacherConfig, max_steps: int = 260) -> tuple[Teacher, list[tuple[int, float]]]:
    rv = RuntimeView()
    home_q = [-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307]
    rv.reset({"joint_pos": home_q, "gripper": 1.0})
    src.view = rv
    robot = JudgeRobot(rv, lambda: src.state)
    t = Teacher(src, robot, cfg)
    gen = t.actions()
    grips = []
    for k in range(max_steps):
        dq, g = next(gen)
        rv.commit(dq, g)
        rv.update({"joint_pos": rv.q_cmd.tolist(), "gripper": g})
        grips.append((k, float(g)))
        if t.phase.startswith(("approach:", "hover:", "descend:")):
            break
    return t, grips


class TestTeacherOrdinalSurvey:
    def _base_state(self, gv_parts: dict, unc_confirmed: bool = False, extra_extra: dict | None = None) -> FS.FastenerState:
        return _make_state(
            [("p0", "washer_m33", (0.88, -0.20, -0.185), 0.95),
             ("p1", "washer_m16", (0.59, -0.31, -0.185), 0.95)],
            [FS.GoalState("p0", "tray")],
            extra={
                "ordinal_uncertain": [{"part": "p0", "kind": "washer", "rel_size": "mid",
                                       "seen_sizes": [16, 33], "gv_confirmed": unc_confirmed}],
                "goal_views": {"parts": gv_parts, "seats": {}},
                **(extra_extra or {}),
            },
        )

    def test_flag_off_does_zero_survey(self, monkeypatch):
        monkeypatch.delenv("RC_ORDINAL_SURVEY", raising=False)
        st = self._base_state({"p0": {"moved": False, "changed": False, "still": True},
                               "p1": {"moved": False, "changed": False, "still": True}})
        src = _MockSurveySource(st, discover_at=(0.84, -0.48),
                                spots=[{"xy": [0.84, -0.59], "kind": "washer", "conf": 0.257}])
        t, _ = _step_teacher_until(src, TeacherConfig(ordinal_survey=False))
        assert not any(ev in ("ordinal_prep", "replan_ordinal") for _, ev, _ in src.hints)
        assert t.want_kit == {"p0": "washer_m33"}

    def test_flag_on_prioritizes_unmatched_ray_and_rebinds_open_gripper(self, monkeypatch):
        monkeypatch.delenv("RC_ORDINAL_SURVEY", raising=False)
        st = self._base_state({"p0": {"moved": False, "changed": False, "still": True},
                               "p1": {"moved": False, "changed": False, "still": True}})
        # Unmatched left detection projects to (0.836, -0.598), clamped inside safety box to (0.836, -0.48)
        src = _MockSurveySource(st, discover_at=(0.84, -0.50),
                                spots=[{"xy": [0.836, -0.598], "kind": "washer", "conf": 0.257}])
        t, grips = _step_teacher_until(src, TeacherConfig(ordinal_survey=True))
        hint_names = [ev for _, ev, _ in src.hints]
        assert "ordinal_prep" in hint_names
        assert hint_names.count("replan_ordinal") == 1  # stops after look 1 discovers M20!
        assert len(src.look_xy) == 1
        assert src.look_xy[0][0] == pytest.approx(0.836, abs=0.02)
        assert src.look_xy[0][1] == pytest.approx(-0.48, abs=0.02)
        # Gripper stayed open throughout survey
        survey_step = next(s for s, ev, _ in src.hints if ev == "replan_ordinal")
        assert all(g >= 0.99 for s, g in grips if s <= survey_step)
        assert t.want_kit == {"p_mid": "washer_m20"}
        assert t.phase.endswith(":p_mid")

    def test_env_flag_enables_open_table_fallback_when_no_2d_spot(self, monkeypatch):
        monkeypatch.setenv("RC_ORDINAL_SURVEY", "1")
        st = self._base_state({"p0": {"moved": False, "changed": False, "still": True},
                               "p1": {"moved": False, "changed": False, "still": True}})
        # No unmatched 2D spots (eval profile scenario): fallback open-table sectors find M20 at (0.84, -0.50)
        src = _MockSurveySource(st, discover_at=(0.84, -0.50), spots=[])
        t, _ = _step_teacher_until(src, TeacherConfig(ordinal_survey=False), max_steps=400)
        hint_names = [ev for _, ev, _ in src.hints]
        assert "replan_ordinal" in hint_names
        assert 1 <= hint_names.count("replan_ordinal") <= 4
        assert t.want_kit == {"p_mid": "washer_m20"}
        assert t.phase.endswith(":p_mid")

    def test_goal_photo_rescued_control_preserved_no_survey(self, monkeypatch):
        monkeypatch.setenv("RC_ORDINAL_SURVEY", "1")
        # Goal views rescued p1 (swapped from p0 -> p1 and positively confirmed p1 moved)
        st = _make_state(
            [("p0", "washer_m33", (0.88, -0.20, -0.185), 0.95),
             ("p1", "washer_m16", (0.59, -0.31, -0.185), 0.95)],
            [FS.GoalState("p1", "tray")],
            extra={
                "ordinal_uncertain": [{"part": "p1", "kind": "washer", "rel_size": "mid",
                                       "seen_sizes": [16, 33], "gv_confirmed": True}],
                "goal_views": {
                    "parts": {
                        "p0": {"moved": False, "changed": False, "still": True},
                        "p1": {"moved": True, "changed": True, "still": False},
                    },
                    "seats": {},
                },
            },
        )
        src = _MockSurveySource(st, discover_at=(0.84, -0.50),
                                spots=[{"xy": [0.84, -0.50], "kind": "washer", "conf": 0.257}])
        t, _ = _step_teacher_until(src, TeacherConfig(ordinal_survey=True))
        assert not any(ev in ("ordinal_prep", "replan_ordinal") for _, ev, _ in src.hints)
        assert t.want_kit == {"p1": "washer_m16"}
        assert t.phase.endswith(":p1")

    def test_direct_three_size_control_does_no_survey(self, monkeypatch):
        monkeypatch.setenv("RC_ORDINAL_SURVEY", "1")
        st = _make_state(
            [("p0", "washer_m33", (0.88, -0.20, -0.185), 0.95),
             ("p1", "washer_m16", (0.59, -0.31, -0.185), 0.95),
             ("p2", "washer_m20", (0.74, -0.35, -0.185), 0.95)],
            [FS.GoalState("p2", "tray")],
            extra={"ordinal_uncertain": []},
        )
        src = _MockSurveySource(st, discover_at=(0.84, -0.50))
        t, _ = _step_teacher_until(src, TeacherConfig(ordinal_survey=True))
        assert not any(ev in ("ordinal_prep", "replan_ordinal") for _, ev, _ in src.hints)
        assert t.want_kit == {"p2": "washer_m20"}

    def test_bounded_survey_falls_back_to_original_goal_if_nothing_found(self, monkeypatch):
        monkeypatch.delenv("RC_ORDINAL_SURVEY", raising=False)
        st = self._base_state({"p0": {"moved": False, "changed": False, "still": True},
                               "p1": {"moved": False, "changed": False, "still": True}})
        src = _MockSurveySource(st, discover_at=None, spots=[])
        t, _ = _step_teacher_until(src, TeacherConfig(ordinal_survey=True, ordinal_survey_max=2), max_steps=400)
        hint_names = [ev for _, ev, _ in src.hints]
        assert hint_names.count("replan_ordinal") == 2
        assert t.want_kit == {"p0": "washer_m33"}
        assert t.phase.endswith(":p0")
