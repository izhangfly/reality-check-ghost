"""Issue #202, look / retry waste on camera sources: `miss_same_aim` (no second descent at an aim the hover look left
where the last grasp missed) and `verify_skip_probed` (no verify look right after a touch-confirmed placement)."""
from types import SimpleNamespace

import numpy as np

from rc.oracle import fastener_teacher as ft


def test_defaults_off():
    c = ft.TeacherConfig()
    assert c.miss_same_aim == 0.0 and c.verify_skip_probed is False


def _miss_teacher(tol=0.001, est=(0.80, -0.20), spots=((0.80, -0.20),), last="p1", reliable=False, reopened=()):
    t = SimpleNamespace(cfg=ft.TeacherConfig(miss_same_aim=tol), inhand_reliable=reliable, _reopened=set(reopened),
                        miss_spots={"p1": [np.array(s) for s in spots]}, _miss_last=last, step=100,
                        trace=SimpleNamespace(events=[]))
    t.pose = lambda name: (np.array([est[0], est[1], 0.01]), np.eye(3))
    return t


def test_same_aim_after_a_miss_skips_the_descent():
    t = _miss_teacher(est=(0.8004, -0.2003))            # 0.5 mm from the spot that missed
    assert ft.Teacher._same_aim_as_miss(t, "p1")
    assert "no second descent" in t.trace.events[-1]


def test_moved_aim_descends_again():
    t = _miss_teacher(est=(0.803, -0.20))               # the look moved the estimate 3 mm
    assert not ft.Teacher._same_aim_as_miss(t, "p1") and not t.trace.events


def test_flag_off_truth_source_and_other_cases_never_skip():
    assert not ft.Teacher._same_aim_as_miss(_miss_teacher(tol=0.0), "p1")           # flag off
    assert not ft.Teacher._same_aim_as_miss(_miss_teacher(reliable=True), "p1")     # truth source
    assert not ft.Teacher._same_aim_as_miss(_miss_teacher(spots=()), "p1")          # no miss yet
    assert not ft.Teacher._same_aim_as_miss(_miss_teacher(last=None), "p1")         # it was held since the miss
    assert not ft.Teacher._same_aim_as_miss(_miss_teacher(last="p2"), "p1")         # another part missed last
    assert not ft.Teacher._same_aim_as_miss(_miss_teacher(reopened=("p1",)), "p1")  # a re-open's miss means 'placed'


def test_skipped_descent_reads_as_not_grasped():
    t = SimpleNamespace(_aim_skip="p1")
    assert ft.Teacher.grasped(t, "p1") is False


def _probed_teacher(on=True, step=120, placed=100, probed=(90, "bore_m16"), reliable=False, window=40):
    cfg = ft.TeacherConfig(verify_skip_probed=on, verify_skip_window=window)
    return SimpleNamespace(cfg=cfg, inhand_reliable=reliable, step=step, _probed_at={"b": probed} if probed else {},
                           placed={"b": (placed, np.zeros(3), np.eye(3))}, trace=SimpleNamespace(events=[]))


SEAT = SimpleNamespace(seat_id="bore_m16", xy=np.array([0.6, 0.0]), top_z=0.1)


def test_probed_release_is_trusted_only_right_after_and_only_in_its_seat():
    f = ft.Teacher._probed_seated
    assert f(_probed_teacher(), "b", SEAT)
    assert not f(_probed_teacher(on=False), "b", SEAT)                     # flag off
    assert not f(_probed_teacher(reliable=True), "b", SEAT)                # truth source
    assert not f(_probed_teacher(probed=None), "b", SEAT)                  # the probe found no wall
    assert not f(_probed_teacher(probed=(90, "bore_m24")), "b", SEAT)      # probed in another seat
    assert not f(_probed_teacher(probed=(20, "bore_m16")), "b", SEAT)      # an old probe (re-grasped since)
    assert not f(_probed_teacher(step=600), "b", SEAT)                     # a watchdog look, long after: never skipped
    assert not f(_probed_teacher(), "x", SEAT)                             # not placed


def test_verify_look_makes_no_motion_when_skipped():
    t = _probed_teacher()
    t._probed_seated = lambda name, seat: ft.Teacher._probed_seated(t, name, seat)
    assert list(ft.Teacher.verify_look(t, "b", SEAT)) == []
    assert "no verify look" in t.trace.events[-1]


def test_verify_seat_does_not_redetect_a_probed_part():
    t = _probed_teacher()
    t._insert_stalled = {"b": True}
    t._probed_seated = lambda name, seat: ft.Teacher._probed_seated(t, name, seat)
    assert list(ft.Teacher._verify_seat(t, SimpleNamespace(part="b", seat="bore_m16"), "b", SEAT)) == []


def test_flags_are_gated_in_the_code_paths():
    import inspect
    assert "self._same_aim_as_miss(name)" in inspect.getsource(ft.Teacher._grasp_at)
    assert "self.cfg.trust_probed or self.cfg.verify_skip_probed" in inspect.getsource(ft.Teacher.trust_own_placement)
