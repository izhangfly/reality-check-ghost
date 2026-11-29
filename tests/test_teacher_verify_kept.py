"""verify_kept_mismatch: a part kept despite a touch size mismatch must not have its verify look skipped.

cov_two_bolts_ordered s0 (camera, stack-12b): bolt_m24x70 misread as bolt_m30x100, kept via the ordered keep
fallback, inserted with a known fixture offset, mg_skip_verify skipped the verify look, rep burned to 1200.
"""
import types

from rc.oracle.fastener_teacher import Teacher, TeacherConfig, HOLE


def _bare(cfg):
    t = Teacher.__new__(Teacher)
    t.cfg = cfg
    t.trace = types.SimpleNamespace(events=[])
    t.src = types.SimpleNamespace(inhand_reliable=False)
    t.placed = {"p0": (900, None)}
    t._insert_stalled = {"p0": False}
    g0 = types.SimpleNamespace(part="p0")
    g1 = types.SimpleNamespace(part="p1")
    t.s = types.SimpleNamespace(goals=[g0, g1])
    t._ep_left = lambda: 200                      # below mg_verify_budget per unmet goal -> skip allowed
    t._goal_done = lambda g2: False
    t.seat_ok = lambda goal: True
    t.trust_own_placement = lambda goal: True
    t._gm_forget = lambda goal: None
    t.step = 1000
    return t, g0


def _seat():
    return types.SimpleNamespace(kind=HOLE)


def test_flag_off_keeps_current_skip():
    t, goal = _bare(TeacherConfig(mg_skip_verify=True, verify_kept_mismatch=False))
    t._kept_mismatch = {"p0"}
    g = types.SimpleNamespace(shape="bolt")
    assert t._mg_verify_skip(goal, "p0", g, _seat()) is True, "flag off: skip unchanged even for a kept mismatch"


def test_flag_on_refuses_skip_for_kept_mismatch():
    t, goal = _bare(TeacherConfig(mg_skip_verify=True, verify_kept_mismatch=True))
    t._kept_mismatch = {"p0"}
    g = types.SimpleNamespace(shape="bolt")
    assert t._mg_verify_skip(goal, "p0", g, _seat()) is False, "kept-mismatch part must still verify"


def test_flag_on_normal_part_unaffected():
    t, goal = _bare(TeacherConfig(mg_skip_verify=True, verify_kept_mismatch=True))
    g = types.SimpleNamespace(shape="bolt")
    assert t._mg_verify_skip(goal, "p0", g, _seat()) is True, "clean normal part still skips the look"


def test_default_off():
    assert TeacherConfig().verify_kept_mismatch is False
