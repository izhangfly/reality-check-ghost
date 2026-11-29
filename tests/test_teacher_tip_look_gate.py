"""wob_tip_look size gate: the empty-hand look at a standing bolt runs for M16/M24, not for an M30 (kit diameter)."""
from types import SimpleNamespace

from rc.oracle.fastener_teacher import KIT, Teacher, TeacherConfig


class _Bolt:
    shape = "bolt"

    def __init__(self, kit_id):
        self.kit = KIT[kit_id]

    def cls(self):
        return "standing"

    def point(self, x):
        import numpy as np
        return np.array([0.5, 0.0, x])


def _run(kit_id):
    calls = []
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig()
    t.src = SimpleNamespace(inhand_reliable=False)
    t._base_look = {}
    t.step = 0
    t.trace = SimpleNamespace(events=[])
    t.s = SimpleNamespace(parts={"b": _Bolt(kit_id)})

    def relook(name, force=False):
        calls.append(name)
        return iter(())
    t.relook = relook
    list(t.look_at_base("b"))
    return calls


def test_tip_look_runs_for_m16_and_m24():
    assert TeacherConfig().wob_tip_look and TeacherConfig().wob_tip_look_max_d == 0.027
    assert _run("bolt_m16x50") == ["b"]
    assert _run("bolt_m24x70") == ["b"]


def test_tip_look_skipped_for_m30():
    assert _run("bolt_m30x100") == []
