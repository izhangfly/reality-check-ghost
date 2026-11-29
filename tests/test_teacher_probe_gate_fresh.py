"""Audit #1 (teacher flag probe_gate_fresh, default off): the bore-probe gate compared the probed axis with the seat
captured at do_goal time minus the fixture offset learned since, so an offset learned by this very insertion was
counted twice. No engine: the stale-seat arithmetic on a Teacher built via __new__."""
from __future__ import annotations

import types

import numpy as np

from rc.oracle.fastener_teacher import Teacher, TeacherConfig

RAW = np.array([0.55, 0.12])          # the camera's bore estimate (no correction learned yet)
ERR = np.array([0.0045, 0.0])         # the camera fixture error: the real bore is 4.5 mm off


def _teacher(**cfg) -> Teacher:
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(**cfg)
    t.trace = types.SimpleNamespace(events=[])
    t.step = 100
    t._fix_corr = np.zeros(2)
    seat = types.SimpleNamespace(seat_id="bore_m24", xy=RAW.copy())
    t.s = types.SimpleNamespace(seats={"bore_m24": seat},
                                parts={"b": types.SimpleNamespace(kit=types.SimpleNamespace(shape="bolt", tip_x=0.0))})
    t.pose = lambda name: (np.array([*(RAW + ERR), 0.05]), np.eye(3))   # the bolt dropped into the real bore
    return t, seat


def _learn_then_refresh(t: Teacher, seat):
    """The insertion search found the bore at RAW + ERR: learn the offset; the next observe shifts the seats."""
    t._learn_seat_offset("b", seat)
    assert np.allclose(t._fix_corr, ERR)
    t.s.seats = {"bore_m24": types.SimpleNamespace(seat_id="bore_m24", xy=RAW + t._fix_corr)}   # _apply_fix_corr


def test_flag_default_off():
    c = TeacherConfig()
    assert c.probe_gate_fresh is False and c.probe_gate == 0.0 and c.probe_gate_learned == 0.010


def test_stale_seat_double_counts_the_learned_offset():
    t, seat = _teacher(probe_gate=0.005)
    _learn_then_refresh(t, seat)
    off, lim = t._probe_gate_offset(seat, RAW + ERR, learned_now=True)
    assert abs(off - 2 * 0.0045) < 1e-9 and lim == 0.005      # 9 mm > 5 mm: a seated bolt is laid down
    assert off > lim


def test_fresh_seat_counts_it_once():
    t, seat = _teacher(probe_gate_fresh=True, probe_gate=0.005)
    _learn_then_refresh(t, seat)
    off, lim = t._probe_gate_offset(seat, RAW + ERR, learned_now=True)
    assert off < 1e-9 and lim == 0.010
    # not learned by this insertion (an earlier seat's offset): the fresh seat, the normal gate
    off, lim = t._probe_gate_offset(seat, RAW + ERR + np.array([0.0, 0.003]), learned_now=False)
    assert abs(off - 0.003) < 1e-9 and lim == 0.005


def test_fresh_seat_without_fixture_corr_applies_the_offset_once():
    t, seat = _teacher(probe_gate_fresh=True, fixture_corr=False)
    t._fix_corr = ERR.copy()          # learned, but the state's seats are not shifted by it
    off, _ = t._probe_gate_offset(seat, RAW + ERR)
    assert off < 1e-9


def test_reject_aims_the_retry_at_the_probed_centre():
    t, seat = _teacher(probe_gate_fresh=True)
    ax = RAW + np.array([0.0, 0.007])
    assert np.allclose(t._gate_retry_aim(seat, ax), ax)                 # within fixture_corr_max: the probed centre
    far = RAW + np.array([0.0, 0.030])
    aim = t._gate_retry_aim(seat, far)
    assert abs(float(np.linalg.norm(aim - RAW)) - t.cfg.fixture_corr_max) < 1e-9   # capped, never the same aim
    assert not np.allclose(aim, RAW)


def test_flag_off_formula_unchanged():
    """Flags off: the exact expression the gate used before (bit-identical behaviour)."""
    t, seat = _teacher()
    t._fix_corr = np.array([0.001, -0.002])
    ax = RAW + np.array([0.003, 0.001])
    off, lim = t._probe_gate_offset(seat, ax, learned_now=True)
    assert off == float(np.linalg.norm(ax - (np.asarray(seat.xy, float) - t._fix_corr))) and lim == t.cfg.probe_gate
