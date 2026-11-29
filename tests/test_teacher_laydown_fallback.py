"""Stub tests for the two failure-gated behaviours of #219 (no engine needed):
- TeacherConfig.laydown_fallback: `lay_down` with no reachable heading at its usual spot tries the spot turned
  30 / 60 / 90 deg around the fixture, in that order, before the unchecked heading.
- TeacherConfig.narrow_open_descent: a lying bolt whose pre-shaped pads would come down on the fixture is
  approached with a narrow opening, only when the usual opening has no clear way down and the narrow one has."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from rc.oracle.fastener_teacher import DOWN, Teacher, TeacherConfig, Trace

FX = SimpleNamespace(x=0.60, y=0.0, yaw=0.0, block_top_z=0.05, block_x=(-0.05, 0.05), half_footprint=(0.08, 0.06))
PAD_HALF = np.array([0.010, 0.020, 0.004])       # x width, z length, y thickness
REACH = 0.10
BOLT_D = 0.016
P0 = np.array([0.60, -0.20, 0.03])              # the held bolt; _free_dir is stubbed to +x
LAND = np.array([0.67, -0.20])                  # usual spot


def _teacher(**cfg):
    t = object.__new__(Teacher)
    t.cfg = TeacherConfig(**cfg)
    t.trace, t.step, t.grip = Trace(), 0, 0.0
    kit = SimpleNamespace(lying_radius=0.012, diameter=BOLT_D, shape="bolt")
    t.s = SimpleNamespace(parts={"b0": SimpleNamespace(kit=kit, pos=P0.copy())}, seats={}, fixture=FX, table_z=0.0)
    t.r = SimpleNamespace(pad_half=PAD_HALF, reach_for_gap=lambda gap: REACH,
                          grip_for_gap=lambda gap: round(float(gap), 6))
    t.src = SimpleNamespace(inhand_reliable=True, hint=lambda *a: None)
    t._set_phase = lambda p: None
    return t


def _lay_down(t, reachable):
    """Run lay_down with orient_part stubbed: `reachable(xy)` says whether a checked heading exists at that spot.
    Returns (checked spots asked in order, unchecked spots, the spot it was carried to)."""
    asked, unchecked, carried = [], [], []
    R = np.eye(3)

    def orient_part(axis, opts, pref, p_part, check_ik=True, n_roll=24, check_down=0.0):
        xy = np.asarray(p_part, float)[:2].copy()
        if not check_ik:
            unchecked.append(xy)
            return R, R
        asked.append(xy)
        return (R, R) if reachable(xy) else None

    def carry_to(land, Rp, Rs, approach_up=0.05):
        carried.append(np.asarray(land, float)[:2].copy())
        yield None

    t.orient_part = orient_part
    t.carry_to = carry_to
    t._free_dir = lambda name, reach: np.array([1.0, 0.0, 0.0])
    t.pose = lambda name: (P0.copy(), np.eye(3))
    t.site_for_part = lambda p, Rp: (np.asarray(p, float), Rp)
    t.pad_low_z_free = lambda ps, Rs, w: 1.0
    t.move = lambda *a, **k: iter(())
    t.release = lambda *a, **k: iter(())
    list(t.lay_down("b0"))
    return asked, unchecked, carried[0]


def _turned(deg):
    c = np.array([FX.x, FX.y])
    r, a = LAND - c, math.radians(deg)
    return c + np.array([math.cos(a) * r[0] - math.sin(a) * r[1], math.sin(a) * r[0] + math.cos(a) * r[1]])


def test_flags_default_off():
    c = TeacherConfig()
    assert c.laydown_fallback is False and c.narrow_open_descent is False


@pytest.mark.parametrize("flag", [False, True])
def test_laydown_happy_path_asks_one_spot(flag):
    t = _teacher(laydown_fallback=flag)
    asked, unchecked, carried = _lay_down(t, lambda xy: True)
    assert len(asked) == 1 and np.allclose(asked[0], LAND) and not unchecked
    assert np.allclose(carried, LAND)
    assert not any("out of reach" in e for e in t.trace.events)


def test_laydown_flag_off_no_fallback_spots():
    t = _teacher()
    asked, unchecked, carried = _lay_down(t, lambda xy: False)
    assert len(asked) == 1 and len(unchecked) == 1          # the old sequence: checked once, then unchecked
    assert np.allclose(carried, LAND)


def test_laydown_fallback_spots_in_order():
    t = _teacher(laydown_fallback=True)
    asked, unchecked, carried = _lay_down(t, lambda xy: False)
    want = [LAND] + [_turned(d) for d in (30, -30, 60, -60, 90, -90)]
    want = [w for w in want if w[0] > 0.35 and 0.42 < math.hypot(*w) < 0.95]
    assert len(asked) == len(want) >= 4
    assert all(np.allclose(a, w) for a, w in zip(asked, want))
    assert len(unchecked) == 1 and np.allclose(carried, LAND)      # nothing reachable: the old unchecked heading


def test_laydown_fallback_takes_first_reachable_spot():
    t = _teacher(laydown_fallback=True)
    ok = _turned(-30)
    asked, unchecked, carried = _lay_down(t, lambda xy: bool(np.allclose(xy, ok)))
    assert len(asked) == 3 and not unchecked                      # usual, +30, -30: stops there
    assert np.allclose(carried, ok)
    assert any("spot -30 deg" in e for e in t.trace.events)


def test_laydown_fallback_skips_spots_on_other_parts():
    t = _teacher(laydown_fallback=True)
    t.s.parts["n0"] = SimpleNamespace(pos=np.array([*_turned(30), 0.01]))
    asked, _, _ = _lay_down(t, lambda xy: False)
    assert not any(np.allclose(a, _turned(30)) for a in asked)
    assert any(np.allclose(a, _turned(-30)) for a in asked)


# ---------------------------------------------------------------- narrow_open_descent
def _site(gap_to_block):
    """Top-down site pose over a bolt lying along x beside the block's -y face, its axis `gap_to_block` away."""
    Rs = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])      # site z down, pads either side in y
    y = FX.y - FX.half_footprint[1] - gap_to_block
    return np.array([FX.x, y, 0.012 + REACH]), Rs


def _wide(t):
    return BOLT_D + t.cfg.preshape_margin


def test_narrow_open_only_when_wide_blocked_and_narrow_clear():
    t = _teacher(narrow_open_descent=True)
    hy2 = 2 * PAD_HALF[2]
    # far from the fixture: the usual opening is clear
    assert t._narrow_open("b0", *_site(0.10), BOLT_D) is None and not t.trace.events
    # outer pad face at the usual opening: 8 + 11 + 8 = 27 mm from the axis; at the narrow one: 8 + 4 + 8 = 20 mm
    d = 0.5 * BOLT_D + 0.5 * t.cfg.narrow_open_margin + hy2 + t.cfg.narrow_open_clear + 0.002
    assert d < 0.5 * _wide(t) + hy2
    g = t._narrow_open("b0", *_site(d), BOLT_D)
    assert g == pytest.approx(BOLT_D + t.cfg.narrow_open_margin)
    assert any("narrow opening" in e for e in t.trace.events)
    # too close for the narrow opening as well: keep the usual one
    t.trace.events.clear()
    assert t._narrow_open("b0", *_site(0.012), BOLT_D) is None and not t.trace.events


def test_pads_above_the_block_are_clear():
    t = _teacher(narrow_open_descent=True)
    ps, Rs = _site(0.015)
    ps = ps + np.array([0, 0, FX.block_top_z + 0.02])
    assert t._narrow_open("b0", ps, Rs, BOLT_D) is None


def _grasp_grips(t, ps, Rs, narrow):
    """Run _grasp_at up to the descent with the motions stubbed; the gripper commands it pre-shapes with."""
    grips = []
    t.platform = "sim"
    t.go_high = lambda grip, *a: (grips.append(grip), iter(()))[1]
    t.move = lambda tgt, v, grip=0.0, **k: (grips.append(grip), iter(()))[1]
    t._onedge_abort_now = lambda name: True                       # stop after the hover
    t._edge_abort = {}
    list(t._grasp_at("b0", ps, Rs, width=BOLT_D, approach=DOWN, narrow=narrow))
    return grips


def test_grasp_at_uses_narrow_only_for_flagged_lying_grasp():
    blocked = _site(0.5 * BOLT_D + 0.004 + 0.008 + 0.003 + 0.002)
    for cfg, narrow, ps_Rs, want_narrow in [
        ({}, True, blocked, False),                                  # flag off
        ({"narrow_open_descent": True}, False, blocked, False),      # not a lying-bolt grasp
        ({"narrow_open_descent": True}, True, _site(0.10), False),   # happy path
        ({"narrow_open_descent": True}, True, blocked, True),
    ]:
        t = _teacher(**cfg)
        grips = _grasp_grips(t, *ps_Rs, narrow)
        want = BOLT_D + (t.cfg.narrow_open_margin if want_narrow else t.cfg.preshape_margin)
        assert grips and all(g == pytest.approx(want) for g in grips), (cfg, narrow, grips)
