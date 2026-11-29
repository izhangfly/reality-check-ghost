"""release_part_gap: placing next to an already placed part, orient_part prefers a heading whose open pads stay the
gap away from it; off (default) and with no placed part nearby the search is unchanged; when no heading keeps the gap
the plain search answers. No engine: a stub arm whose IK always succeeds and never collides."""
import types

import numpy as np

from rc.oracle.fastener_teacher import Teacher, TeacherConfig, release_pad_clearance

PAD_HALF = np.array([0.011, 0.019, 0.004])   # (x width, z length, y thickness) half sizes
GAP, REACH = 0.02, 0.10
AXIS, UP = np.array([1.0, 0, 0]), [np.array([0, 0, 1.0])]
P = np.array([0.5, 0.0, 0.2])


def _teacher(placed=None, **cfg):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(**cfg)
    t.T_sp = (np.zeros(3), np.eye(3))
    t.held = "p0"
    t.pose = lambda name: (np.zeros(3), np.eye(3))
    t.q = np.zeros(6)
    t.step = 10
    t.arm = types.SimpleNamespace(solve=lambda q0, p, R, iters=150: (np.asarray(q0, float), True))
    t.site_for_part = lambda p, R: (np.asarray(p, float), R)
    t._box_ok = lambda q: True
    t.r = types.SimpleNamespace(collisions=lambda q, held=None: [], gap=lambda: GAP,
                                reach_for_gap=lambda g: REACH, pad_half=PAD_HALF)
    t.trace = types.SimpleNamespace(events=[])
    t.placed = dict(placed or {})
    nut = types.SimpleNamespace(shape="nut", across_flats=0.024, thickness=0.013)
    t.s = types.SimpleNamespace(parts={n: types.SimpleNamespace(kit=nut) for n in t.placed})
    return t


def _pad_point(Rs, cfg):
    """Centre of one open pad for the heading Rs at P."""
    return P + Rs @ np.array([0.0, 0.5 * (GAP + cfg.release_margin) + PAD_HALF[2], REACH])


def test_clearance_helper():
    Rs = np.eye(3)
    assert release_pad_clearance(P, Rs, 0.03, REACH, PAD_HALF, []) == float("inf")
    pad = P + np.array([0.0, 0.015 + PAD_HALF[2], REACH])
    inside = [(pad[:2], 0.01, pad[2])]
    assert release_pad_clearance(P, Rs, 0.03, REACH, PAD_HALF, inside) < 0
    below = [(pad[:2], 0.01, pad[2] - PAD_HALF[1] - 0.05)]     # the part's top 5 cm under the pad's lowest point
    assert abs(release_pad_clearance(P, Rs, 0.03, REACH, PAD_HALF, below) - 0.05) < 1e-9


def test_off_is_unchanged_and_on_avoids_the_placed_part():
    base = _teacher().orient_part(AXIS, UP, lambda zs: 0.0, P)
    pad = _pad_point(base[1], TeacherConfig())
    placed = {"n1": (5, np.array([pad[0], pad[1], pad[2]]), np.eye(3))}
    off = _teacher(placed).orient_part(AXIS, UP, lambda zs: 0.0, P)
    assert np.allclose(off[1], base[1])                     # flag off: the placed part changes nothing
    t = _teacher(placed, release_part_gap=0.006)
    on = t.orient_part(AXIS, UP, lambda zs: 0.0, P)
    assert not np.allclose(on[1], base[1])
    others = t._release_others(P)
    assert len(others) == 1
    open_gap = GAP + t.cfg.release_margin
    assert release_pad_clearance(P, base[1], open_gap, REACH, PAD_HALF, others) < 0.006
    assert release_pad_clearance(P, on[1], open_gap, REACH, PAD_HALF, others) >= 0.006
    assert not t.trace.events


def test_far_part_ignored_and_fallback_when_nothing_clears():
    base = _teacher().orient_part(AXIS, UP, lambda zs: 0.0, P)
    far = {"n1": (5, P + np.array([0.3, 0.0, 0.0]), np.eye(3))}
    t = _teacher(far, release_part_gap=0.006)
    assert np.allclose(t.orient_part(AXIS, UP, lambda zs: 0.0, P)[1], base[1])
    # a gap no heading can keep (the pads are ~0.1 m from the hand, the part is at the hand) -> the plain answer
    blocked = {"n1": (5, P + np.array([0.0, 0.0, 0.3]), np.eye(3))}
    t = _teacher(blocked, release_part_gap=0.5)
    got = t.orient_part(AXIS, UP, lambda zs: 0.0, P)
    assert np.allclose(got[1], base[1])
    assert any("release: no heading keeps" in e for e in t.trace.events)
