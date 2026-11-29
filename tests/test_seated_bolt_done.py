"""Unit and replay tests for default-off TeacherConfig.seated_bolt_done / RC_SEATED_BOLT_DONE=1.

Covers Competitor Watch #7254602323 item 1 and #7254557042:
- Default OFF (flag-off bit-identical, env toggle verified across rc.oracle and vendored ghost).
- Exact MuJoCo bore geometry for bolt_m16x50 / bolt_m24x70 / bolt_m30x100 in bore_m16 / bore_m24 / bore_m30.
- Positive detection when upright (+z within 25 deg), laterally aligned over target bore, origin 8..45 mm below
  seat.top_z (and >= seat.floor_z).
- Negative guards: lying bolts, bolts resting on/near top of fixture block (pos[2] >= top_z - 0.006),
  standing head-down bolts, leaning bolts (>25 deg), bolts outside bore xy or in wrong bore, tray goals.
- Synthetic `seatcheck unsure (p=0.83)` replay avoiding phantom re-attempts, watchdog force-pick skip,
  push_over_bolt / pick_side_bolt physical guards, and stale topple/missed mark clearing on replan.
"""
from __future__ import annotations

import importlib
import math
import os
import types
from pathlib import Path

import numpy as np
import pytest

from rc.oracle.fastener_state import (
    FixtureState,
    GoalState,
    HOLE,
    KIT,
    POCKET,
    PartState,
    SeatState,
    TRAY,
    rotation_from_axis,
)
from rc.oracle.fastener_teacher import Teacher, TeacherConfig

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submission" / "teacher"


def _bores_real() -> dict[str, SeatState]:
    """Exact real-cell MuJoCo bore seats (table_z = -0.187, block_top_z = -0.072)."""
    return {
        "bore_m16": SeatState(
            seat_id="bore_m16", kind=HOLE, xy=np.array([0.60, 0.0035]),
            top_z=-0.072, floor_z=-0.127, yaw=0.0, diameter=0.020, chamfer=0.008, intended="M16x50",
        ),
        "bore_m24": SeatState(
            seat_id="bore_m24", kind=HOLE, xy=np.array([0.60, 0.0860]),
            top_z=-0.072, floor_z=-0.147, yaw=0.0, diameter=0.028, chamfer=0.008, intended="M24x70",
        ),
        "bore_m30": SeatState(
            seat_id="bore_m30", kind=HOLE, xy=np.array([0.60, -0.0825]),
            top_z=-0.072, floor_z=-0.177, yaw=0.0, diameter=0.035, chamfer=0.008, intended="M30x100",
        ),
        "hex_m30": SeatState(
            seat_id="hex_m30", kind=POCKET, xy=np.array([0.66, 0.00]),
            top_z=-0.072, floor_z=-0.095, yaw=0.0, across_flats=0.050, flat_normal_yaw=0.0, intended="M30 nut",
        ),
        "tray": SeatState(
            seat_id="tray", kind=TRAY, xy=np.array([0.52, 0.00]),
            top_z=-0.150, floor_z=-0.185, yaw=0.0, half=(0.0475, 0.111), intended="tray",
        ),
    }


def _bolt_state(
    name: str,
    kit_id: str,
    pos: list[float] | np.ndarray,
    axis: list[float] | np.ndarray,
    pose_class: str = "",
    confidence: float = 0.9,
    stamp: int = 100,
) -> PartState:
    R = rotation_from_axis("bolt", np.asarray(axis, dtype=float))
    return PartState(
        name=name, kit_id=kit_id, pos=np.asarray(pos, dtype=float), R=R,
        pose_class=pose_class, confidence=confidence, stamp=stamp,
    )


def _stub_teacher(parts: dict[str, PartState], seats: dict[str, SeatState], goals: list[GoalState],
                  extra: dict | None = None, **cfg_kw) -> Teacher:
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(**cfg_kw)
    t.s = types.SimpleNamespace(
        parts=parts, seats=seats, goals=goals, ordered=False,
        table_z=-0.187, extra=extra or {},
        fixture=FixtureState(
            x=0.5928, y=0.0, yaw=0.0, block_top_z=-0.072,
            block_x=(-0.026, 0.125), half_footprint=(0.125, 0.115),
        ),
    )
    t.alias = {}
    t.want_kit = {g.part: parts[g.part].kit_id for g in goals if g.part in parts}
    t.touch_kit = {}
    t.placed = {}
    t.pushes = {}
    t.pushed = {}
    t.miss_spots = {}
    t.suspect = {}
    t._suspect_step = {}
    t.head_missed = set()
    t._pred_refuted = set()
    t.force_flat = set()
    t._rescanned = set()
    t._reopened = {}
    t._misread = set()
    t._insert_stalled = {}
    t._probed_at = {}
    t._gave_up = {}
    t._laydowns = {}
    t._order_bailed = set()
    t._oe_grasps = {}
    t._gm = {}
    t._round = 0
    t.step = 100
    t.grip = 1.0
    t.held = None
    t.T_sp = None
    t.trace = types.SimpleNamespace(phases=[], events=[], attempts={})
    t.src = types.SimpleNamespace(hint=lambda *a: None, inhand_reliable=False)
    t.out_of_time = lambda: False
    t.r = types.SimpleNamespace(
        grip_for_gap=lambda w: float(w),
        gap=lambda: 0.10,
        site_live=lambda: (np.zeros(3), np.eye(3)),
    )
    return t


def test_default_off_and_env_toggle(monkeypatch):
    monkeypatch.delenv("RC_SEATED_BOLT_DONE", raising=False)
    assert TeacherConfig().seated_bolt_done is False
    monkeypatch.setenv("RC_SEATED_BOLT_DONE", "0")
    assert TeacherConfig().seated_bolt_done is False
    monkeypatch.setenv("RC_SEATED_BOLT_DONE", "1")
    assert TeacherConfig().seated_bolt_done is True

    monkeypatch.syspath_prepend(str(SUB))
    import ghost.fastener_teacher as gft
    importlib.reload(gft)
    monkeypatch.setenv("RC_SEATED_BOLT_DONE", "0")
    assert gft.TeacherConfig().seated_bolt_done is False
    monkeypatch.setenv("RC_SEATED_BOLT_DONE", "1")
    assert gft.TeacherConfig().seated_bolt_done is True
    monkeypatch.delenv("RC_SEATED_BOLT_DONE", raising=False)


def test_vendored_teacher_in_sync():
    src = (ROOT / "rc" / "oracle" / "fastener_teacher.py").read_text()
    vend = (SUB / "ghost" / "fastener_teacher.py").read_text()
    assert vend.endswith(src)


@pytest.mark.parametrize("kit_id,seat_id,washer_t", [
    ("bolt_m16x50", "bore_m16", 0.0),
    ("bolt_m16x50", "bore_m16", 0.003),
    ("bolt_m24x70", "bore_m24", 0.0),
    ("bolt_m24x70", "bore_m24", 0.003),
    ("bolt_m30x100", "bore_m30", 0.0),
    ("bolt_m30x100", "bore_m30", 0.005),
])
def test_seated_m16_m24_m30_detected_and_skipped(kit_id, seat_id, washer_t):
    seats = _bores_real()
    seat = seats[seat_id]
    k = KIT[kit_id]
    # Exact MuJoCo seated origin depth: under_head_x rests on top_z (+ washer thickness)
    z_seated = seat.top_z - (k.under_head_x - washer_t)
    # 15 deg tilt + 8 mm lateral offset: strict seat_ok (>10 deg) is False, seated_bolt_done is True
    tilt = math.radians(15.0)
    axis = [math.sin(tilt), 0.0, math.cos(tilt)]
    pos = [seat.xy[0] + 0.008, seat.xy[1] - 0.004, z_seated]
    parts = {"b0": _bolt_state("b0", kit_id, pos, axis)}
    goal = GoalState(part="b0", seat=seat_id)

    # Flag OFF: helper returns False and strict seat_ok returns False (15 deg > 10 deg)
    t_off = _stub_teacher(parts, seats, [goal], seated_bolt_done=False)
    assert t_off._bolt_seated_in_bore("b0", seat) is False
    assert t_off._seated_bolt_done(goal) is False
    assert t_off.seat_ok(goal) is False

    # Flag ON: detected as seated, skipped cleanly in do_goal with 0 actions, stale marks cleared
    t_on = _stub_teacher(parts, seats, [goal], seated_bolt_done=True)
    t_on.pushes["b0"] = ["standing"]
    t_on.miss_spots["b0"] = [np.array([0.6, 0.0])]
    t_on.suspect["b0"] = np.array([0.6, 0.0])
    t_on.head_missed.add("b0")
    t_on._reopened["b0"] = (50, np.zeros(3), np.eye(3))
    called = []
    t_on.push_over_bolt = lambda n: (called.append("push"), iter(()))[1]
    t_on.pick_side_bolt = lambda n: (called.append("side"), iter(()))[1]
    t_on.pick_lying_bolt = lambda n, **kw: (called.append("lying"), iter(()))[1]

    assert t_on._bolt_seated_in_bore("b0", seat) is True
    assert t_on._seated_bolt_done(goal) is True
    assert t_on._goal_done(goal) is True
    actions = list(t_on.do_goal(goal))
    assert actions == []
    assert called == []
    assert "b0" not in t_on.pushes
    assert "b0" not in t_on.miss_spots
    assert "b0" not in t_on.suspect
    assert "b0" not in t_on.head_missed
    assert "b0" not in t_on._reopened


def test_pack_cell_frame_invariance():
    """Relative depth seat.top_z - pos[2] works identically on pack cell (table_z=0.0, top_z=0.115)."""
    seat = SeatState(
        seat_id="bore_m24", kind=HOLE, xy=np.array([0.60, 0.086]),
        top_z=0.115, floor_z=0.040, yaw=0.0, diameter=0.028, chamfer=0.008,
    )
    k = KIT["bolt_m24x70"]
    parts = {"b0": _bolt_state("b0", "bolt_m24x70", [0.60, 0.086, 0.115 - k.under_head_x], [0.0, 0.0, 1.0])}
    goal = GoalState(part="b0", seat="bore_m24")
    t = _stub_teacher(parts, {"bore_m24": seat}, [goal], seated_bolt_done=True)
    assert t._seated_bolt_done(goal) is True


def test_negative_cases_never_falsely_marked_seated():
    seats = _bores_real()
    b16 = seats["bore_m16"]
    b24 = seats["bore_m24"]
    cases = [
        # Lying across top of fixture block
        ("lying_on_top", "bolt_m16x50", [b16.xy[0], b16.xy[1], b16.top_z + 0.012], [1.0, 0.0, 0.0], "lying"),
        # Lying pose_class even if noisy z is inside depth band
        ("lying_noisy_z", "bolt_m16x50", [b16.xy[0], b16.xy[1], b16.top_z - 0.020], [1.0, 0.0, 0.0], "lying"),
        # Upright perched on/above block top (pos[2] >= top_z - 0.006 -> dz <= 6 mm < 8 mm)
        ("on_top_perched_6mm", "bolt_m16x50", [b16.xy[0], b16.xy[1], b16.top_z - 0.006], [0.0, 0.0, 1.0], ""),
        ("above_block_top", "bolt_m16x50", [b16.xy[0], b16.xy[1], b16.top_z + 0.020], [0.0, 0.0, 1.0], ""),
        # Standing head-down on block top or upside-down in bore (axis ~ -z)
        ("head_down_in_bore", "bolt_m16x50", [b16.xy[0], b16.xy[1], b16.top_z - 0.020], [0.0, 0.0, -1.0], "standing"),
        # Standing head-down on the table (dz = 90 mm, outside 45 mm & -z)
        ("standing_on_table", "bolt_m16x50", [b16.xy[0], b16.xy[1], -0.187 + 0.025], [0.0, 0.0, -1.0], "standing"),
        # Heavily tilted / leaning (> 25 deg, e.g. 33 deg)
        ("tilted_33deg", "bolt_m16x50", [b16.xy[0], b16.xy[1], b16.top_z - 0.020],
         [math.sin(math.radians(33)), 0.0, math.cos(math.radians(33))], "tilted"),
        # Outside bore xy (25 mm from bore_m16 center)
        ("outside_bore_xy", "bolt_m16x50", [b16.xy[0] + 0.025, b16.xy[1], b16.top_z - 0.020], [0.0, 0.0, 1.0], ""),
        # Seated in a DIFFERENT bore (bore_m24 instead of goal bore_m16)
        ("wrong_bore", "bolt_m16x50", [b24.xy[0], b24.xy[1], b24.top_z - 0.020], [0.0, 0.0, 1.0], ""),
        # Too deep (dz = 50 mm > 45 mm)
        ("too_deep_50mm", "bolt_m30x100", [b16.xy[0], b16.xy[1], b16.top_z - 0.050], [0.0, 0.0, 1.0], ""),
    ]
    for label, kit_id, pos, axis, pcls in cases:
        parts = {"b0": _bolt_state("b0", kit_id, pos, axis, pose_class=pcls)}
        goal = GoalState(part="b0", seat="bore_m16")
        t = _stub_teacher(parts, seats, [goal], seated_bolt_done=True)
        assert t._seated_bolt_done(goal) is False, f"false positive for {label}"

    # Tray goal must never trigger bore-seated guard
    parts_tray = {"b0": _bolt_state("b0", "bolt_m16x50", [seats["tray"].xy[0], seats["tray"].xy[1], seats["tray"].top_z - 0.020], [0.0, 0.0, 1.0])}
    g_tray = GoalState(part="b0", seat="tray")
    t_tray = _stub_teacher(parts_tray, seats, [g_tray], seated_bolt_done=True)
    assert t_tray._seated_bolt_done(g_tray) is False


def test_physical_guards_block_push_and_side_pick_in_bore():
    seats = _bores_real()
    b16 = seats["bore_m16"]
    parts = {"b0": _bolt_state("b0", "bolt_m16x50", [b16.xy[0], b16.xy[1], b16.top_z - 0.020], [0.0, 0.0, 1.0])}
    goal = GoalState(part="b0", seat="bore_m16")
    t = _stub_teacher(parts, seats, [goal], seated_bolt_done=True)
    moved = []
    t.relook = lambda n, **kw: (moved.append("relook"), iter(()))[1]
    t._push = lambda *a, **kw: (moved.append("push"), iter(()))[1]
    t._grasp_at = lambda *a, **kw: (moved.append("grasp"), iter(()))[1]

    assert list(t.push_over_bolt("b0")) == []
    assert list(t.pick_side_bolt("b0")) == []
    assert list(t._gm_strategy("b0", goal)) == []
    assert list(t._gm_nudge("b0")) == []
    assert moved == []


def test_seatcheck_unsure_083_replay_avoids_phantom_reattempts():
    """Synthetic replay of #7254557042: bolt seated upright in bore_m16 (14 deg tilt, dz=13 mm so strict seat_ok
    returns False), verify look returns seatcheck unsure (p=0.83 -> None), and placed was cleared by verify/watchdog.
    Flag OFF executes phantom re-attempts (pick_side_bolt / push_over_bolt); flag ON completes immediately with 0."""
    seats = _bores_real()
    b16 = seats["bore_m16"]
    tilt = math.radians(14.0)
    extra = {"seat_filled": {"bore_m16": {"part": "p0", "step": 120, "p": [0.83, 0.12, 0.05]}}}

    def run_replay(flag_on: bool, pose_class: str) -> list[str]:
        parts = {
            "p0": _bolt_state(
                "p0", "bolt_m16x50",
                [b16.xy[0] + 0.009, b16.xy[1] - 0.004, b16.top_z - 0.013],
                [math.sin(tilt), 0.0, math.cos(tilt)],
                pose_class=pose_class,
                stamp=120,
            )
        }
        goal = GoalState(part="p0", seat="bore_m16")
        t = _stub_teacher(
            parts, seats, [goal], extra=extra,
            seated_bolt_done=flag_on, seatcheck=True, max_attempts=3, grasp_memory=False,
        )
        t.placed["p0"] = (110, parts["p0"].pos.copy(), parts["p0"].R.copy())
        # Watchdog/verify cleared placed; seatcheck p=0.83 is unsure -> None
        t.placed.pop("p0", None)
        calls: list[str] = []
        t.pick_side_bolt = lambda n: (calls.append("pick_side_bolt"), iter(()))[1]
        t.push_over_bolt = lambda n: (calls.append("push_over_bolt"), iter(()))[1]
        t.pick_lying_bolt = lambda n, **kw: (calls.append("pick_lying_bolt"), iter(()))[1]
        t.grasped = lambda n: False
        t.gripper = lambda *a, **kw: iter(())
        t.lift = lambda *a, **kw: iter(())
        t.relook = lambda *a, **kw: iter(())
        t.rescan = lambda *a, **kw: iter(())
        list(t.do_goal(goal))
        return calls

    # Tilted reading (e.g. 14 deg): flag OFF triggers repeated pick_side_bolt; flag ON -> 0
    calls_off_tilted = run_replay(False, "tilted")
    calls_on_tilted = run_replay(True, "tilted")
    assert len(calls_off_tilted) >= 2 and all(c == "pick_side_bolt" for c in calls_off_tilted)
    assert calls_on_tilted == []

    # Standing reading: flag OFF triggers 3 phantom push/pick re-attempts; flag ON -> 0
    calls_off_standing = run_replay(False, "standing")
    calls_on_standing = run_replay(True, "standing")
    assert len(calls_off_standing) == 3
    assert calls_on_standing == []


def test_watchdog_skips_forcing_seated_bolt_in_multigoal():
    """In a 2-goal b&n episode where bolt is seated in bore_m16 and nut is in hex_m30, watchdog must never
    force re-place on the seated bolt when all goals look seated."""
    seats = _bores_real()
    b16, h30 = seats["bore_m16"], seats["hex_m30"]
    parts = {
        "p0": _bolt_state("p0", "bolt_m16x50", [b16.xy[0], b16.xy[1], b16.top_z - 0.020], [0.0, 0.0, 1.0]),
        "p2": PartState(
            name="p2", kit_id="nut_m30",
            pos=np.array([h30.xy[0], h30.xy[1], h30.floor_z + 0.5 * KIT["nut_m30"].thickness]),
            R=np.eye(3), pose_class="flat",
        ),
    }
    g_bolt = GoalState(part="p0", seat="bore_m16")
    g_nut = GoalState(part="p2", seat="hex_m30")

    t = _stub_teacher(parts, seats, [g_bolt, g_nut], seated_bolt_done=True, wd_passes=3, wd_hold=1)
    t.src.inhand_reliable = True  # skip verify_look inside watchdog
    reopened_parts: list[str] = []
    t.hold = lambda n, grip=None: iter(())
    t._park = lambda: iter(())
    t._goal_budgeted = lambda g, b: (reopened_parts.append(g.part), iter(()))[1]

    list(t.watchdog([g_bolt, g_nut]))
    assert "p0" not in reopened_parts, f"watchdog must never force re-pick on seated bolt, got {reopened_parts}"
    assert "p2" in reopened_parts


def test_replan_clears_stale_topple_and_missed_marks():
    seats = _bores_real()
    b16 = seats["bore_m16"]
    g_bolt = GoalState(part="b0", seat="bore_m16")
    g_nut = GoalState(part="n0", seat="hex_m30")
    parts = {
        "b0": _bolt_state("b0", "bolt_m16x50", [b16.xy[0], b16.xy[1], b16.top_z - 0.020], [0.0, 0.0, 1.0]),
        "n0": PartState(name="n0", kit_id="nut_m30", pos=np.array([0.4, 0.0, -0.174]), R=np.eye(3), pose_class="flat"),
    }
    t = _stub_teacher(parts, seats, [g_bolt], extra={"plan_missing": 1},
                      replan_unordered=True, seated_bolt_done=True)
    t.pushes["b0"] = ["standing", "tilted"]
    t.miss_spots["b0"] = [np.array([0.6, 0.0])]
    t.suspect["b0"] = np.array([0.6, 0.0])
    t.head_missed.add("b0")
    t._reopened["b0"] = (20, np.zeros(3), np.eye(3))
    t.hold = lambda n, grip=None: iter(())

    def hint(ev, part, step):
        if ev == "replan":
            t.s.goals = [g_bolt, g_nut]
            t.s.extra = {"plan_missing": 0}

    t.src = types.SimpleNamespace(hint=hint, inhand_reliable=False)
    goals = [g_bolt]
    list(t._replan_unordered(goals))
    assert [g.part for g in goals] == ["b0", "n0"]
    assert "b0" not in t.pushes
    assert "b0" not in t.miss_spots
    assert "b0" not in t.suspect
    assert "b0" not in t.head_missed
    assert "b0" not in t._reopened


ENGINE = os.environ.get("RC_ENGINE", "")
HAS_ENGINE = bool(ENGINE) and Path(ENGINE).is_dir()


@pytest.mark.skipif(not HAS_ENGINE, reason="needs RC_ENGINE")
def test_flag_off_is_bit_identical_in_engine(monkeypatch):
    """Verify RC_SEATED_BOLT_DONE unset vs 0 produces bit-identical truth episode traces."""
    from rc.oracle.fastener_sim import run_episode
    from rc.sim.tabletop_env import TabletopCell

    monkeypatch.delenv("RC_SEATED_BOLT_DONE", raising=False)
    r_unset = run_episode(TabletopCell(render=False), "bolt_and_nut_to_fixture", 0, cfg=TeacherConfig())
    monkeypatch.setenv("RC_SEATED_BOLT_DONE", "0")
    r_zero = run_episode(TabletopCell(render=False), "bolt_and_nut_to_fixture", 0, cfg=TeacherConfig())

    assert r_unset["success"] == r_zero["success"]
    assert r_unset["steps"] == r_zero["steps"]
    assert r_unset["score"] == r_zero["score"]
    assert r_unset["events"] == r_zero["events"]
