"""Non-Markov grasp memory with diversified retries (hc-grasp-memory): a failed grasp cell is never executed again, a
miss escalates re-look -> different cell -> different strategy, and nothing changes while no grasp has missed."""
from __future__ import annotations

import pytest
import inspect
from types import SimpleNamespace

import numpy as np

from rc.oracle import fastener_teacher as ft
from rc.oracle.fastener_teacher import GraspMemory


def test_defaults_sub19():
    c = ft.TeacherConfig()
    assert c.grasp_memory and not c.gm_shadow   # sub19: grasp_memory on


def test_memory_blocks_a_repeated_cell():
    m = GraspMemory(cell_xy=0.01, nbr=1)
    xy = np.array([0.500, -0.200])
    assert m.pick(xy) == GraspMemory.BASE
    m.add(xy, GraspMemory.BASE)
    assert m.blocked(xy, GraspMemory.BASE)
    assert m.blocked(xy + [0.012, -0.011], GraspMemory.BASE)           # a neighbouring cell is the same cell
    assert not m.blocked(xy + [0.05, 0.0], GraspMemory.BASE)           # 5 cm away is a new cell
    assert not m.blocked(xy, (0, 1, 0))                                # another variant at the same spot is free
    assert m.pick(xy) != GraspMemory.BASE


def test_pick_walks_the_variants_in_order_and_runs_out():
    m = GraspMemory()
    xy = np.array([0.4, 0.1])
    seen = []
    for _ in range(len(GraspMemory.VARIANTS) + 2):
        v = m.pick(xy)
        if v is None:
            break
        assert v not in seen                                           # never the same variant twice
        seen.append(v)
        m.add(xy, v)
    assert seen == list(GraspMemory.VARIANTS)
    assert m.pick(xy) is None                                          # every variant at the spot is spent
    assert m.pick(xy + [0.2, 0.0]) == GraspMemory.BASE                 # the memory is local to the spot


def test_pick_respects_validity_and_yaw_count():
    m = GraspMemory()
    xy = np.array([0.4, 0.1])
    m.add(xy, GraspMemory.BASE)
    assert m.pick(xy, n_yaw=1) == (0, 1, 0)
    assert m.pick(xy, n_yaw=2, valid=lambda v: v[0] == 1) == (1, 0, 0)
    assert all(v[0] < 2 for v in m.variants(2))
    assert m.pick(xy, valid=lambda v: False) is None


def test_escalation_order():
    m = GraspMemory()
    kinds = []
    for _ in range(6):
        m.n_fail += 1
        kinds.append(m.step_kind())
    assert kinds == ["relook", "cell", "strategy", "relook", "cell", "strategy"]
    assert GraspMemory().step_kind() == "relook"


def _teacher(on=True, shadow=False, reliable=False):
    t = object.__new__(ft.Teacher)
    t.cfg = ft.TeacherConfig(grasp_memory=on, gm_shadow=shadow)
    t.src = SimpleNamespace(inhand_reliable=reliable)
    t.trace = SimpleNamespace(events=[])
    t.step = 0
    t.alias = {}
    t._gm, t._gm_last, t._gm_exhausted, t._gm_var = {}, None, None, {}
    t.gm_stats = {"fails": 0, "grasps": 0, "repeats": 0, "variants": 0, "relooks": 0, "strategies": 0, "exhausted": 0}
    return t


def test_failure_gate_nothing_recorded_without_a_miss():
    t = _teacher()
    t._gm_fail("p1", "grasp missed")                                   # no grasp has closed: nothing to remember
    assert t._gm == {} and t.gm_stats["fails"] == 0
    t._gm_last = ("p1", np.array([0.5, 0.0]), GraspMemory.BASE)        # a grasp closed, and held: no failure call
    assert t._gm == {}


def test_off_and_truth_sources_never_record():
    for t in (_teacher(on=False), _teacher(on=True, reliable=True)):
        assert not t._gm_active() and not t._gm_on()
        t._gm_last = ("p1", np.array([0.5, 0.0]), GraspMemory.BASE)
        t._gm_fail("p1", "grasp missed")
        assert t._gm == {} and t.gm_stats["fails"] == 0


def test_shadow_records_but_does_not_act():
    t = _teacher(on=False, shadow=True)
    assert t._gm_active() and not t._gm_on()
    t._gm_last = ("p1", np.array([0.5, 0.0]), GraspMemory.BASE)
    t._gm_fail("p1", "grasp missed")
    assert t.gm_stats["fails"] == 1 and "p1" in t._gm


def test_a_miss_is_recorded_once_and_blocks_the_cell():
    t = _teacher()
    xy = np.array([0.5, -0.2])
    t._gm_last = ("p1", xy, GraspMemory.BASE)
    t._gm_fail("p1", "grasp missed")
    t._gm_fail("p1", "dropped on the lift")                            # the same grasp reported twice: counted once
    mem = t._gm["p1"]
    assert mem.n_fail == 1 and mem.blocked(xy, GraspMemory.BASE)
    assert t.gm_stats["fails"] == 1


def test_commit_never_executes_a_failed_cell():
    """The look put the grasp back on a failed cell: the commit swaps in the next unblocked variant."""
    t = _teacher()
    xy = np.array([0.5, -0.2])
    t._gm["p1"] = mem = GraspMemory()
    mem.add(xy, GraspMemory.BASE)
    t.pose = lambda name: (np.array([xy[0], xy[1], 0.02]), np.eye(3))
    t._pose_reachable = lambda p, R, hv: True
    tgt0 = lambda: (np.array([xy[0], xy[1], 0.02]), np.eye(3))        # noqa: E731
    gm = {"var": GraspMemory.BASE, "yaws": (0.0, np.pi), "off": 0.008}
    t.move = lambda *a, **k: iter(())                                  # the re-hover is a no-op here
    ok = list(t._gm_commit("p1", gm, tgt0, np.array([0.0, 0.0, -1.0]), 0.1, lambda: tgt0(), 0.05))
    assert gm["var"] != GraspMemory.BASE and not mem.blocked(xy, gm["var"])
    assert t._gm_last[0] == "p1" and t._gm_last[2] == gm["var"]
    assert t.gm_stats["variants"] == 1 and t.gm_stats["repeats"] == 0
    assert ok == []


def test_commit_without_a_prior_miss_is_the_plain_grasp():
    t = _teacher()
    gm = {"var": GraspMemory.BASE, "yaws": (0.0, np.pi), "off": 0.008}
    tgt0 = lambda: (np.array([0.5, -0.2, 0.02]), np.eye(3))            # noqa: E731
    t.pose = lambda name: tgt0()
    list(t._gm_commit("p1", gm, tgt0, np.array([0.0, 0.0, -1.0]), 0.1, tgt0, 0.05))
    assert gm["var"] == GraspMemory.BASE and t.gm_stats["variants"] == 0 and t._gm == {}


def test_commit_exhausted_refuses_the_grasp():
    t = _teacher()
    xy = np.array([0.5, -0.2])
    t._gm["p1"] = mem = GraspMemory()
    for v in GraspMemory.VARIANTS:
        mem.add(xy, v)
    t.pose = lambda name: (np.array([xy[0], xy[1], 0.02]), np.eye(3))
    t._pose_reachable = lambda p, R, hv: True
    gm = {"var": GraspMemory.BASE, "yaws": (0.0, np.pi / 2, np.pi / 4), "off": 0.008}
    tgt0 = lambda: t.pose("p1")                                        # noqa: E731
    gen = t._gm_commit("p1", gm, tgt0, np.array([0.0, 0.0, -1.0]), 0.1, tgt0, 0.05)
    try:
        next(gen)
        refused = False
    except StopIteration as e:
        refused = e.value is False
    assert refused and t._gm_exhausted == "p1" and t.gm_stats["exhausted"] == 1


def test_apply_plain_variant_is_identity_and_others_move():
    pr = (np.array([0.5, 0.0, 0.02]), np.eye(3))
    gm = {"var": GraspMemory.BASE, "yaws": (0.0, np.pi / 2), "off": 0.008}
    p, R = ft.Teacher._gm_apply(pr, gm)
    assert p is pr[0] and R is pr[1]                                   # bit-identical object when no variant is set
    p, R = ft.Teacher._gm_apply(pr, gm, (0, 1, 0))
    assert np.allclose(p - pr[0], [0.008, 0.0, 0.0]) and np.allclose(R, np.eye(3))
    p, R = ft.Teacher._gm_apply(pr, gm, (1, 0, 0))
    assert np.allclose(p, pr[0]) and not np.allclose(R, np.eye(3))
    p, R = ft.Teacher._gm_apply(pr, gm, (1, 1, 0))                     # rotated 90 deg: offset moves along +y (2D!)
    assert np.allclose(p - pr[0], [0.0, 0.008, 0.0], atol=1e-12)


def test_bit_identical_when_no_miss():
    """With no miss recorded, grasp_memory=True and gm_shadow=True emit bit-identical actions to grasp_memory=False."""
    def run_grasp(on: bool, shadow: bool):
        t = _teacher(on=on, shadow=shadow, reliable=False)
        t.platform = "sim"
        t.s = SimpleNamespace(
            parts={"p1": SimpleNamespace(kit=SimpleNamespace(shape="washer", thickness=0.003, length=0.03,
                                                             across_flats=0.03, outer_diameter=0.03))},
            table_z=0.0,
        )
        t.r = SimpleNamespace(grip_for_gap=lambda w: float(w) * 2.0)
        t.phase = "start"
        t._set_phase = lambda ph: setattr(t, "phase", ph)
        t._look_open = lambda name: False
        t._onedge_abort_now = lambda name: False
        t.pose = lambda name: (np.array([0.5, -0.2, 0.02]), np.eye(3))
        t.grasped = lambda name: True

        def go_high(grip, p, R):
            yield (np.concatenate([p, R.ravel()]), float(grip))
            t.step += 1

        def move(tgt, v, grip=None, **kw):
            p, R = tgt() if callable(tgt) else tgt
            yield (np.concatenate([p, R.ravel(), [float(v)]]), float(grip or 0.0))
            t.step += 1

        def gripper(g, **kw):
            yield (np.array([float(g)]), float(g))
            t.step += 1

        def hold(n, g=0.0):
            for _ in range(n):
                yield (np.array([0.0]), float(g))
                t.step += 1

        t.go_high, t.move, t.gripper, t.hold = go_high, move, gripper, hold
        ps, Rs = np.array([0.5, -0.2, 0.02]), np.eye(3)
        return list(t._grasp_at("p1", ps, Rs, width=0.03, approach=np.array([0.0, 0.0, -1.0]),
                                track=lambda: (ps, Rs))), t.trace.events

    a_off, ev_off = run_grasp(False, False)
    a_sh, ev_sh = run_grasp(False, True)
    a_on, ev_on = run_grasp(True, False)
    assert len(a_off) == len(a_sh) == len(a_on) > 0
    for (x0, g0), (x1, g1), (x2, g2) in zip(a_off, a_sh, a_on):
        assert np.array_equal(x0, x1) and np.array_equal(x0, x2)
        assert g0 == g1 == g2
    assert ev_off == ev_sh == ev_on


def test_commit_recheck_blocks_shifted_repeat():
    """If the estimate shifts onto another failed cell during re-hover, _gm_commit refuses instead of repeating."""
    t = _teacher()
    xy0, xy1 = np.array([0.50, -0.20]), np.array([0.60, -0.20])
    t._gm["p1"] = mem = GraspMemory()
    mem.add(xy0, GraspMemory.BASE)
    for v in GraspMemory.VARIANTS:
        mem.add(xy1, v)
    calls = [0]

    def pose(name):
        calls[0] += 1
        xy = xy0 if calls[0] <= 2 else xy1                             # after re-hover, estimate lands on xy1 (all spent)
        return np.array([xy[0], xy[1], 0.02]), np.eye(3)

    t.pose = pose
    t._pose_reachable = lambda p, R, hv: True
    gm = {"var": GraspMemory.BASE, "yaws": (0.0, np.pi), "off": 0.008}
    tgt0 = lambda: t.pose("p1")                                        # noqa: E731
    t.move = lambda *a, **k: iter(())
    gen = t._gm_commit("p1", gm, tgt0, np.array([0.0, 0.0, -1.0]), 0.1, tgt0, 0.05)
    try:
        next(gen)
        refused = False
    except StopIteration as e:
        refused = e.value is False
    assert refused and t._gm_exhausted == "p1" and t.gm_stats["repeats"] == 0


def test_radius_hint_is_failure_gated():
    """Estimator.hint('radius:0.18', ...) stores the inflated search radius; absent, nothing changes."""
    from rc.perception.fastener_source import Estimator
    est = object.__new__(Estimator)
    est.pending, est.held, est._expect, est._relook_r = [], None, {}, {}
    est.hint("radius:0.180", "p1", 42)
    assert est._relook_r == {"p1": 0.18} and est.pending == []
    est.hint("radius:bad", "p2", 43)
    assert "p2" not in est._relook_r


def test_forget_clears_on_success_only():
    t = _teacher()
    t._gm["p1"] = GraspMemory()
    goal = SimpleNamespace(part="p1")
    t._goal_done = lambda g: False
    t._gm_forget(goal)
    assert "p1" in t._gm
    t._goal_done = lambda g: True
    t._gm_forget(goal)
    assert "p1" not in t._gm


def test_mode_separates_grasp_primitives():
    """A failed tilted/head grasp does not block a fresh lying/shank grasp at the same xy."""
    m = GraspMemory()
    xy = np.array([0.90, -0.24])
    m.add(xy, GraspMemory.BASE, mode="tilted:")
    assert m.blocked(xy, GraspMemory.BASE, mode="tilted:")
    assert not m.blocked(xy, GraspMemory.BASE, mode="lying:head")
    assert m.pick(xy, mode="lying:head") == GraspMemory.BASE


def test_free_yaw_does_not_chase_live_wrist_rotation():
    """For free-yaw grasps (washers, coaxial bolts), yaw variants stay anchored to R0 even as live Rs rotates."""
    R0 = np.diag([1.0, -1.0, -1.0])                                    # top-down, y = [0, -1, 0]
    gm = {"var": (1, 0, 0), "yaws": (0.0, np.pi / 2), "off": 0.008, "free_yaw": True, "R0": R0}
    _, Ra = ft.Teacher._gm_apply((np.array([0.5, 0.0, 0.02]), R0), gm)
    # simulate live Rn having turned halfway toward Ra: target rotation must NOT shift further!
    R_mid = R0 @ ft.rot_z(np.pi / 4)
    _, Rb = ft.Teacher._gm_apply((np.array([0.5, 0.0, 0.02]), R_mid), gm)
    assert np.allclose(Ra, Rb, atol=1e-12)


def test_hooks_sit_where_the_retries_are_chosen():
    src = inspect.getsource(ft.Teacher.do_goal)
    assert '_gm_fail(name, "grasp missed")' in src and "_gm_after_miss" in src
    assert 'not (g.shape == "nut" and name not in self.pushed)' in src
    assert '_gm_fail(name, "dropped on the lift")' in src and '_gm_fail(name, "dropped in the carry")' in src
    assert "_gm_commit" in inspect.getsource(ft.Teacher._grasp_at)


@pytest.fixture(autouse=True)
def _fast_contact_off(monkeypatch):
    # these mocks have no q_cmd; RC_FAST_CONTACT (stack default on) is pinned off here
    monkeypatch.setenv("RC_FAST_CONTACT", "0")
