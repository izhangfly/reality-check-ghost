"""place_sup (#194): the runtime supervisor — after a place, a fresh look says the part rests ON its
seat rather than IN it (nut perched on the pocket rim; washer hung on the shank) gets one corrective
motion per place. Detection logic + once-per-place discipline + sweep choreography, all on stubs."""

import math
import types

import numpy as np

from rc.oracle.fastener_state import KIT, POCKET
from rc.oracle.fastener_teacher import Teacher, TeacherConfig


def _part(name, kit_id, pos, R=None, stamp=100, confidence=0.9, cls="flat"):
    k = KIT[kit_id]
    R = np.eye(3) if R is None else R

    def point(x):
        return pos + x * R[:, 0]

    return types.SimpleNamespace(name=name, kit=k, shape=k.shape, pos=np.asarray(pos, float), R=R,
                                 stamp=stamp, confidence=confidence, cls=lambda: cls, point=point)


def _seat(kind, xy=(0.3, 0.1), top_z=0.428, floor_z=0.4, across_flats=0.04, flat_normal_yaw=0.0):
    return types.SimpleNamespace(kind=kind, xy=np.asarray(xy, float), top_z=top_z, floor_z=floor_z,
                                 across_flats=across_flats, flat_normal_yaw=flat_normal_yaw,
                                 half=(0.02, 0.02), radius=0.01, diameter=0.02, chamfer=0.0)


def _bare_teacher(cfg: TeacherConfig) -> Teacher:
    t = Teacher.__new__(Teacher)
    t.cfg = cfg
    t.step = 500
    t.phase = ""
    t.placed = {}
    t._sup_done = set()
    t._pressed = set()
    t.alias = {}
    t._round = 0
    t.held, t.T_sp = None, None
    t.trace = types.SimpleNamespace(events=[], phases=[])
    t.src = types.SimpleNamespace(hint=lambda *a, **k: None, inhand_reliable=False)
    t.s = types.SimpleNamespace(parts={}, seats={}, step=500, extra={}, table_z=0.4, goals=[], ordered=False)
    t._xy_corr = np.zeros(3)
    # motion primitives as no-op generators; move() records its target for the choreography test
    t.moves = []
    t.lift = lambda *a, **k: iter([])
    t.gripper = lambda *a, **k: iter([])
    t.carry_to = lambda *a, **k: iter([])
    t.release = lambda *a, **k: iter([])
    t.hold = lambda *a, **k: iter([])
    t.pick_flat_nut = lambda *a, **k: iter([])
    t.measure_hold = lambda name: None
    t._reading = lambda: 0.5
    t.preshape = lambda w: 0.5
    t.relook_calls = []
    t.relook = lambda name, force=False, **k: (t.relook_calls.append(name), iter([]))[1]
    t.press_calls = []
    t.press_washer_down = lambda name, base, xy: (t.press_calls.append((name, base)), iter([]))[1]
    return t


def _goal(part, seat=None, on=None, pose=""):
    return types.SimpleNamespace(part=part, seat=seat, on=on, pose=pose)


def test_nut_perched_fires_sweep_once_per_place():
    t = _bare_teacher(TeacherConfig(place_sup=True))
    seat = _seat(POCKET)
    t.s.seats["st"] = seat
    nut = _part("n0", "nut_m24", [0.3, 0.1, 0.438], stamp=600)   # centre above rim (top_z 0.428)
    t.s.parts["n0"] = nut
    t.placed["n0"] = (500, nut.pos.copy(), nut.R.copy())
    swept = []
    t._sup_nut_sweep = lambda name, st: (swept.append(name), iter([]))[1]
    list(t._supervise_place(_goal("n0", seat="st"), "n0", seat))
    assert swept == ["n0"], "perched nut triggers the yaw sweep"
    assert any("perched on the pocket rim" in e for e in t.trace.events)
    list(t._supervise_place(_goal("n0", seat="st"), "n0", seat))
    assert swept == ["n0"], "once per place: the same placed-step is not corrected twice"
    t.placed["n0"] = (700, nut.pos.copy(), nut.R.copy())         # a NEW place...
    nut.stamp = 800                                              # ...with a fresh look after it
    list(t._supervise_place(_goal("n0", seat="st"), "n0", seat))
    assert swept == ["n0", "n0"], "...gets its own one correction"


def test_nut_beside_pocket_or_sunk_does_not_fire():
    t = _bare_teacher(TeacherConfig(place_sup=True))
    seat = _seat(POCKET)
    t.s.seats["st"] = seat
    swept = []
    t._sup_nut_sweep = lambda name, st: (swept.append(name), iter([]))[1]
    far = _part("n0", "nut_m24", [0.34, 0.1, 0.438], stamp=600)  # perched but off the pocket
    t.s.parts["n0"] = far
    t.placed["n0"] = (500, far.pos.copy(), far.R.copy())
    list(t._supervise_place(_goal("n0", seat="st"), "n0", seat))
    assert swept == [], "beside the pocket: the ordinary re-try owns it"
    sunk = _part("n0", "nut_m24", [0.3, 0.1, 0.4108], stamp=600)  # seated depth (floor 0.4 + t/2)
    t.s.parts["n0"] = sunk
    t.placed["n0"] = (500, sunk.pos.copy(), sunk.R.copy())
    list(t._supervise_place(_goal("n0", seat="st"), "n0", seat))
    assert swept == [], "sunk into the block is never pulled back out"


def test_stale_or_low_confidence_look_does_not_fire():
    t = _bare_teacher(TeacherConfig(place_sup=True))
    seat = _seat(POCKET)
    t.s.seats["st"] = seat
    swept = []
    t._sup_nut_sweep = lambda name, st: (swept.append(name), iter([]))[1]
    stale = _part("n0", "nut_m24", [0.3, 0.1, 0.438], stamp=501)  # not > placed step + 2
    t.s.parts["n0"] = stale
    t.placed["n0"] = (500, stale.pos.copy(), stale.R.copy())
    list(t._supervise_place(_goal("n0", seat="st"), "n0", seat))
    assert swept == []
    stale.stamp = 600
    stale.confidence = 0.3
    list(t._supervise_place(_goal("n0", seat="st"), "n0", seat))
    assert swept == [], "low-confidence reads never trigger a correction"


def _standing_bolt(pos_xy=(0.25, 0.05), table_z=0.4, kit_id="bolt_m16x50"):
    bk = KIT[kit_id]
    bearing = table_z + bk.head_height
    R = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # body +x points down
    pos = np.array([pos_xy[0], pos_xy[1], bearing + 0.5 * (bk.length - bk.head_height)])
    return _part("b0", kit_id, pos, R=R, cls="standing"), bearing


def test_washer_hung_on_shank_presses_once():
    t = _bare_teacher(TeacherConfig(place_sup=True))
    bolt, bearing = _standing_bolt()
    t.s.parts["b0"] = bolt
    w = _part("w0", "washer_m16", [0.251, 0.05, bearing + 0.02], stamp=600)  # 20 mm up the shank
    t.s.parts["w0"] = w
    t.placed["w0"] = (500, w.pos.copy(), w.R.copy())
    list(t._supervise_place(_goal("w0", on="b0"), "w0", None))
    assert t.relook_calls == ["w0"], "seat-less goals get their own fresh look first"
    assert t.press_calls == [("w0", "b0")], "hung washer gets the press"
    assert "w0" in t._pressed, "the press is marked once-per-washer like wob_press"
    list(t._supervise_place(_goal("w0", on="b0"), "w0", None))
    assert t.press_calls == [("w0", "b0")], "once per place"


def test_washer_down_or_off_axis_does_not_press():
    t = _bare_teacher(TeacherConfig(place_sup=True))
    bolt, bearing = _standing_bolt()
    t.s.parts["b0"] = bolt
    down = _part("w0", "washer_m16", [0.25, 0.05, bearing + 0.0015], stamp=600)  # on the bearing face
    t.s.parts["w0"] = down
    t.placed["w0"] = (500, down.pos.copy(), down.R.copy())
    list(t._supervise_place(_goal("w0", on="b0"), "w0", None))
    assert t.press_calls == [], "already down: nothing to correct"
    off = _part("w0", "washer_m16", [0.262, 0.05, bearing + 0.02], stamp=600)   # hung but off the axis
    t.s.parts["w0"] = off
    t.placed["w0"] = (500, off.pos.copy(), off.R.copy())
    list(t._supervise_place(_goal("w0", on="b0"), "w0", None))
    assert t.press_calls == [], "not around the shank: pressing would flick it"


def test_washer_long_bolt_press_blocked_by_gate():
    t = _bare_teacher(TeacherConfig(place_sup=True))
    bolt, bearing = _standing_bolt(kit_id="bolt_m30x100")   # 0.1 m > place_sup_wob_len 0.055
    t.s.parts["b0"] = bolt
    w = _part("w0", "washer_m33", [0.25, 0.05, bearing + 0.05], stamp=600)
    t.s.parts["w0"] = w
    t.placed["w0"] = (500, w.pos.copy(), w.R.copy())
    list(t._supervise_place(_goal("w0", on="b0"), "w0", None))
    assert t.press_calls == [], "a press can topple a tall bolt: the gate blocks it"
    assert any("not safe" in e for e in t.trace.events)
    t.cfg.place_sup_wob_len = 0.0                            # 0 = no gate: deliberate override
    w.stamp = 800
    t.placed["w0"] = (700, w.pos.copy(), w.R.copy())
    list(t._supervise_place(_goal("w0", on="b0"), "w0", None))
    assert t.press_calls == [("w0", "b0")]


def test_flag_off_default():
    assert TeacherConfig().place_sup is False


def test_nut_sweep_choreography_runs_and_covers_plus_minus_range():
    t = _bare_teacher(TeacherConfig(place_sup=True))
    seat = _seat(POCKET)
    nut = _part("n0", "nut_m24", [0.3, 0.1, 0.438])
    t.s.parts["n0"] = nut
    t.held = "n0"
    t.T_sp = (np.zeros(3), np.eye(3))
    t.grasped = lambda name: True
    t.pose = lambda name: (nut.pos.copy(), nut.R.copy())
    yaws = []

    def move(tgt, *a, **k):
        yaws.append(tgt() if callable(tgt) else tgt)
        return iter([])

    t.move = move
    t.site_for_part = lambda p, Rp: (np.asarray(p, float), Rp)
    list(t._sup_nut_sweep("n0", seat))
    rot_targets = [Rp for _p, Rp in yaws]
    assert len(rot_targets) >= 7, "carry + descent + 7 sweep waypoints"
    zs = [float(p[2]) for p, _Rp in yaws[-7:]]
    assert zs[0] > zs[-1], "the sweep descends from the mouth to the floor"
    assert math.isclose(zs[-1], seat.floor_z + 0.5 * KIT["nut_m24"].thickness + 0.0008, abs_tol=1e-9)
    first, last = rot_targets[-7], rot_targets[-1]
    dyaw = math.atan2(last[1, 0], last[0, 0]) - math.atan2(first[1, 0], first[0, 0])
    assert math.isclose(dyaw, math.radians(60.0), abs_tol=1e-6), "sweep spans the full +-30 deg"
