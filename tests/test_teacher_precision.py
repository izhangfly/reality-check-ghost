"""RC_PRECISION (default off): per-class site-frame offsets of the held part, applied once per grasp."""
from types import SimpleNamespace

import numpy as np

from rc.oracle.fastener_state import KIT
from rc.oracle.fastener_teacher import Teacher, TeacherConfig


class _Trace:
    events: list = []


def _fake(cfg, kit_id, grasp="", held=True):
    t = SimpleNamespace(cfg=cfg, s=SimpleNamespace(parts={"p": SimpleNamespace(kit=KIT[kit_id])}),
                        src=SimpleNamespace(inhand_reliable=False), grasp_kind=grasp, step=0, trace=_Trace())
    t.inhand_reliable = False
    t.held = "p" if held else None
    t.T_sp = (np.zeros(3), np.eye(3))
    t.prec_offset = lambda n, k, on="": Teacher.prec_offset(t, n, k, on)
    return t


def test_flag_off_by_env(monkeypatch):
    monkeypatch.delenv("RC_PRECISION", raising=False)
    assert TeacherConfig().precision is True        # stack-17: default on
    monkeypatch.setenv("RC_PRECISION", "0")
    c = TeacherConfig()
    assert c.precision is False
    t = _fake(c, "washer_m16")
    assert Teacher.prec_offset(t, "p", "washer") is None
    Teacher.apply_prec(t, "p", "washer")
    assert np.all(t.T_sp[0] == 0)


def test_env_turns_it_on(monkeypatch):
    monkeypatch.setenv("RC_PRECISION", "1")
    assert TeacherConfig().precision is True


def test_offsets_per_class():
    c = TeacherConfig(precision=True)
    assert Teacher.prec_offset(_fake(c, "washer_m33"), "p", "washer") is None      # measured, but off (A/B)
    assert np.allclose(Teacher.prec_offset(_fake(TeacherConfig(precision=True, prec_washer_m33="-0.0004,0,0"),
                                                 "washer_m33"), "p", "washer"), [-0.0004, 0, 0])
    assert np.allclose(Teacher.prec_offset(_fake(c, "washer_m16"), "p", "washer"), [-0.0007, 0, 0])
    assert np.allclose(Teacher.prec_offset(_fake(c, "nut_m24"), "p", "pocket"), [0.0003, 0.0004, 0])
    assert np.allclose(Teacher.prec_offset(_fake(c, "bolt_m30x100", "head"), "p", "hole", on="w"),
                       [0, 0, -0.0008])
    # unlisted classes stay as they are
    assert Teacher.prec_offset(_fake(c, "bolt_m30x100", "head"), "p", "hole") is None     # no washer
    assert Teacher.prec_offset(_fake(c, "bolt_m16x50", "head"), "p", "hole", on="w") is None
    assert Teacher.prec_offset(_fake(c, "nut_m24"), "p", "washer") is None
    assert Teacher.prec_offset(_fake(c, "nut_m36"), "p", "pocket") is None        # unmeasured size: unchanged


def test_applied_once_per_grasp():
    c = TeacherConfig(precision=True)
    t = _fake(c, "nut_m30")
    Teacher.apply_prec(t, "p", "pocket")
    Teacher.apply_prec(t, "p", "pocket")          # a retry of the same placement: no second shift
    assert np.allclose(t.T_sp[0], [0.0003, 0.0004, 0])
    t.T_sp = (np.zeros(3), np.eye(3))              # a new grasp makes a new T_sp
    Teacher.apply_prec(t, "p", "pocket")
    assert np.allclose(t.T_sp[0], [0.0003, 0.0004, 0])


def test_keeps_btw_inhand_z_single():
    c = TeacherConfig(precision=True)
    t = _fake(c, "bolt_m30x100", "head")
    t._btwz_tsp = t.T_sp
    Teacher.apply_prec(t, "p", "hole", on="w")
    assert t._btwz_tsp is t.T_sp


def test_not_held_is_a_no_op():
    c = TeacherConfig(precision=True)
    t = _fake(c, "washer_m16", held=False)
    Teacher.apply_prec(t, "p", "washer")
    assert np.all(t.T_sp[0] == 0)
