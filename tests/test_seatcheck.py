"""seatcheck_v1: crop geometry, model round trip and CPU latency, the teacher's verdict gate, part renaming, and
(opt-in, needs RC_ENGINE) one real VERIFY capture with engine labels."""
from __future__ import annotations

import math
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

from rc.seatcheck import model as M


def _cam_above(xy=(0.5, 0.0), h=0.3, fovy=58.0, w=640, hh=360):
    T = np.eye(4)
    T[:3, 3] = [xy[0], xy[1], h]          # looking straight down (-z): identity rotation, x right, y up
    return {"T": T, "fovy": fovy, "w": w, "h": hh}


def test_crop_box_centres_the_seat_and_scales_with_height():
    cam = _cam_above()
    box = M.crop_box(cam, np.array([0.5, 0.0, 0.0]), 0.06)
    x0, y0, x1, y1 = box
    assert abs(0.5 * (x0 + x1) - 320) < 1e-6 and abs(0.5 * (y0 + y1) - 180) < 1e-6
    f = 0.5 * 360 / math.tan(math.radians(58) / 2)
    assert abs((x1 - x0) - 2 * 0.06 * f / 0.3) < 1e-6
    near = M.crop_box(_cam_above(h=0.15), np.array([0.5, 0.0, 0.0]), 0.06)
    assert (near[2] - near[0]) > 1.9 * (x1 - x0)
    assert M.crop_box(_cam_above(), np.array([0.5, 0.0, 0.5]), 0.06) is None      # behind the camera


def test_crop_img_shapes_and_padding():
    img = np.zeros((360, 640, 3), np.uint8)
    img[170:190, 310:330] = 255                                   # bright square at the centre
    for side in (40.0, 128.0, 300.0):                             # upscale, 1:1, shrink (INTER_AREA path)
        out = M.crop_img(img, (320 - side / 2, 180 - side / 2, 320 + side / 2, 180 + side / 2), 128)
        assert out.shape == (128, 128, 3)
        c = out[61:67, 61:67].mean()
        assert c > 100, side                                      # the centre stays the centre
    edge = M.crop_img(img, (-60, -60, 60, 60), 128)               # off the corner: zero padded, no crash
    assert edge.shape == (128, 128, 3) and edge[:30, :30].max() == 0


def test_model_roundtrip_and_cpu_latency(tmp_path):
    torch = pytest.importorskip("torch")
    net = M.build_net()
    torch.save(net.state_dict(), tmp_path / "seatcheck.pt")
    (tmp_path / "seatcheck.json").write_text('{"width": 32, "input_px": 128}')
    sc = M.SeatChecker.load(tmp_path)
    x = np.random.default_rng(0).integers(0, 255, (128, 128, 3), dtype=np.uint8)
    p = sc.predict(x, "pocket")
    assert p.shape == (3,) and abs(float(p.sum()) - 1) < 1e-5
    torch.set_num_threads(2)
    sc.predict(x, "hole_bolt")
    t0 = time.perf_counter()
    for _ in range(10):
        sc.predict(x, "hole_bolt")
    ms = (time.perf_counter() - t0) / 10 * 1000
    assert ms < 30, ms                         # budget 8 ms on the judge CPU; generous here for CI boxes
    full = np.zeros((360, 640, 3), np.uint8)
    assert sc.check(full, _cam_above(), np.array([0.5, 0.0, 0.0]), "tray").shape == (3,)
    assert sc.check(full, _cam_above(), np.array([3.0, 0.0, 0.0]), "tray") is None      # seat not in view


def test_seat_kind():
    assert M.seat_kind("hole_vertical", "bolt") == "hole_bolt"
    assert M.seat_kind("hole_vertical", "washer") == "hole_washer"
    assert M.seat_kind("hex_pocket", "nut") == "pocket"
    assert M.seat_kind("tray", "bolt") == "tray"
    assert M.seat_kind("", "washer", has_seat=False) == "onbolt"
    assert M.window_half("tray") > M.window_half("pocket")


def _teacher_stub(entry, placed_step=100, on=True):
    from rc.oracle.fastener_teacher import Teacher, TeacherConfig
    cfg = TeacherConfig(seatcheck=on, trust_seated=False)   # stub has no trust_seated state
    s = SimpleNamespace(extra={"seat_filled": {"hex_m30": entry}} if entry else {})
    t = SimpleNamespace(cfg=cfg, inhand_reliable=False, s=s, placed={"nut": (placed_step, None, None)}, step=150,
                        trace=SimpleNamespace(events=[]), _ts_clean_seated=lambda g: False)
    goal = SimpleNamespace(part="nut", seat="hex_m30")
    return lambda: Teacher._seatcheck(t, goal), t


@pytest.mark.parametrize("p,step,part,on,want", [
    (0.97, 120, "nut", True, True),        # confident seated, fresh look -> placed
    (0.02, 120, "nut", True, False),       # confident empty -> not placed (retry)
    (0.50, 120, "nut", True, None),        # unsure -> the old logic decides
    (0.97, 90, "nut", True, None),         # look older than the release: stale
    (0.97, 120, "bolt", True, None),       # verdict about another part
    (0.97, 120, "nut", False, None),       # flag off
])
def test_teacher_verdict_gate(p, step, part, on, want):
    f, t = _teacher_stub({"p": [p, 1 - p, 0.0], "step": step, "part": part}, on=on)
    assert f() is want
    if want is False:
        assert any("seatcheck says not seated" in e for e in t.trace.events)


def test_through_washer_seats_get_no_verdict():
    """seatcheck_through=False (default): a seat shared with a bolt-through-washer goal is left to the old logic."""
    f, t = _teacher_stub({"p": [0.01, 0.0, 0.99], "step": 120, "part": "nut"})
    t.s.goals = [SimpleNamespace(part="nut", seat="hex_m30", on=None),
                 SimpleNamespace(part="bolt", seat="hex_m30", on="nut")]
    assert f() is None
    t.cfg.seatcheck_through = True
    assert f() is False


def test_mouth_washer_rejects_are_ignored():
    """seatcheck_mouth=False (default): 'not seated' on an M20 washer over the M16 bore (20 mm + 2 x 8 mm chamfer)
    is ignored, an M33 washer's is kept; accepts are always kept."""
    from rc.oracle.fastener_state import KIT as KITS
    from rc.oracle.fastener_teacher import HOLE
    for kit, want in (("washer_m20", None), ("washer_m33", False)):
        f, t = _teacher_stub({"p": [0.01, 0.0, 0.99], "step": 120, "part": "nut"})
        t.s.parts = {"nut": SimpleNamespace(kit=KITS[kit])}
        t.s.seats = {"hex_m30": SimpleNamespace(kind=HOLE, diameter=0.020, chamfer=0.008)}
        assert f() is want, kit


def test_teacher_no_entry_and_truth_source():
    f, t = _teacher_stub(None)
    assert f() is None
    f, t = _teacher_stub({"p": [0.99, 0, 0], "step": 120, "part": "nut"})
    t.inhand_reliable = True
    assert f() is None


def test_rename_maps_seatcheck_parts():
    from rc.oracle.fastener_state import FastenerState, FixtureState, GoalState
    from rc.perception.fastener_source import CellPerceptionSource
    st = FastenerState(0, "t", {}, {}, FixtureState(0, 0, 0, 0.1, (0, 0.1), (0.1, 0.1)),
                       [GoalState("p3", "hex_m30")], extra={"seat_filled": {"hex_m30": {"p": [1, 0, 0], "step": 5,
                                                                                         "part": "p3"}}})
    src = SimpleNamespace(to_engine={"p3": "nut_a"})
    out = CellPerceptionSource._rename(src, st)
    assert out.extra["seat_filled"]["hex_m30"]["part"] == "nut_a" and out.goals[0].part == "nut_a"


def test_missing_weights_fall_back_to_no_verdict(tmp_path, monkeypatch):
    """No perception/seatcheck.pt in the weights dir: the loader returns None (no verdict ever, the flag-off path)."""
    import rc.perception.fastener_source as FS
    monkeypatch.setattr(FS, "_SC", None)
    monkeypatch.delenv("RC_SEATCHECK_PATH", raising=False)
    monkeypatch.setenv("RC_WEIGHTS_DIR", str(tmp_path))
    assert FS._seatchecker() is None
    (tmp_path / "perception").mkdir()
    (tmp_path / "perception" / "seatcheck.pt").write_bytes(b"not a checkpoint")     # corrupt file: also None
    monkeypatch.setattr(FS, "_SC", None)
    assert FS._seatchecker() is None


@pytest.mark.skipif(not os.environ.get("RC_SEATCHECK_SIM_TEST"), reason="engine rollout (~20 s): set RC_SEATCHECK_SIM_TEST=1")
def test_capture_on_a_real_rollout():
    from rc.oracle.fastener_sim import run_episode
    from rc.seatcheck.capture import CaptureSource, SeatCapture
    from rc.sim.tabletop_env import TabletopCell
    cell = TabletopCell(render=False)
    got = []
    holder = {}

    def src(c):
        holder["cap"] = SeatCapture(c, got.append, np.random.default_rng(0))
        return CaptureSource(c, holder["cap"])
    r = run_episode(cell, "bolt_and_nut_to_fixture", 3, source=src, max_steps=1200)
    cap = holder["cap"]
    assert cap.n_events >= 2 and not cap.errors
    assert r["success"]                                        # captures restore the state: the rollout is unharmed
    by = {(c.variant, c.label) for c in got}
    assert ("seated", 0) in by and ("removed", 2) in by
    assert all(c.img.shape == (M.STORE_PX, M.STORE_PX, 3) for c in got)


@pytest.mark.skipif(not os.environ.get("RC_SEATCHECK_SIM_TEST"), reason="engine rollout: set RC_SEATCHECK_SIM_TEST=1")
def test_rollout_captures_the_final_placement():
    """The engine ends the episode the step the last goal is met; the generator's rollout runs on to its VERIFY look."""
    from rc.seatcheck.capture import SeatCapture, rollout
    from rc.sim.tabletop_env import TabletopCell
    cell = TabletopCell(render=False)
    got = []
    cap = SeatCapture(cell, got.append, np.random.default_rng(1))
    r = rollout(cell, "bolt_to_tray", 1, cap)
    assert r["success"] and cap.n_events >= 1 and got
    assert r["steps_run"] > r["steps"]
