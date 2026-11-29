"""rr-team ports from FHL-08/reality_check_brain (datagen/expert.py), all default off: wob_tip_drop, wash_ring_close,
tray_no_settle. Stub tests, no engine."""
import types

import pytest

import numpy as np

from rc.oracle.fastener_teacher import KIT, QUICK_GRASP_PARTS, Teacher, TeacherConfig, Trace


def test_defaults_off():
    c = TeacherConfig()
    assert c.wob_tip_drop < 0 and c.wash_ring_close == 0 and c.tray_no_settle   # stack-18: tray_no_settle on
    assert c.quick_grasp_settle == 0


def test_env_flags(monkeypatch):
    monkeypatch.setenv("RC_WOB_TIP_DROP", "0.008")
    monkeypatch.setenv("RC_WASH_RING_CLOSE", "0.003")
    monkeypatch.setenv("RC_TRAY_NO_SETTLE", "1")
    c = TeacherConfig()
    assert c.wob_tip_drop == 0.008 and c.wash_ring_close == 0.003 and c.tray_no_settle


def _wob(**cfg):
    """A washer (3 mm thick) held over a 70 mm bolt standing on its head at the origin; returns the _place_flat call."""
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(safety=False, wob_press=False, wob_tip_look=False, **cfg)
    t.trace = Trace()
    t.src = types.SimpleNamespace(inhand_reliable=False)
    t._base_look, t._pressed = {}, set()
    t.measure_hold = lambda _n: None
    wk = types.SimpleNamespace(thickness=0.003, shape="washer")
    bk = types.SimpleNamespace(under_head_x=0.0, tip_x=0.07, length=0.07, diameter=0.016)
    bolt = types.SimpleNamespace(kit=bk, shape="bolt", point=lambda x: np.array([0.5, 0.1, 0.010 + x]))
    t.s = types.SimpleNamespace(parts={"w": types.SimpleNamespace(kit=wk), "b": bolt})
    got = {}

    def place_flat(name, c, pre_z=None, **kw):
        got.update(c=np.array(c), pre_z=pre_z, **kw)
        if False:
            yield

    t._place_flat = place_flat
    list(t.place_washer_on_bolt("w", "b"))
    return got


def test_tip_drop_releases_above_the_tip():
    off = _wob()
    on = _wob(wob_tip_drop=0.008)
    tip_z = 0.080
    assert off["c"][2] < tip_z                                    # default: carried down the shank
    assert abs(on["c"][2] - (tip_z + 0.0015 + 0.008)) < 1e-9      # port: let go 8 mm above the tip
    assert on["pre_z"] >= on["c"][2] + 0.005 - 1e-9
    assert np.allclose(on["c"][:2], off["c"][:2]) and on["base"] == "b"


def test_quick_grasp_parts_are_kit_ids(monkeypatch):
    assert all(k in KIT for k in QUICK_GRASP_PARTS)
    monkeypatch.setenv("RC_QUICK_GRASP_SETTLE", "4")
    assert TeacherConfig().quick_grasp_settle == 4


@pytest.fixture(autouse=True)
def _precision_off(monkeypatch):
    # the stub parts have no kit_id; RC_PRECISION (stack default on) is pinned off here
    monkeypatch.setenv("RC_PRECISION", "0")
