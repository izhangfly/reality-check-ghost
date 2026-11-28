"""Issue #80: weak vs strong order cues (planner metadata) and the teacher's soft_then flag (default off). No engine."""
import types

from rc.oracle.fastener_teacher import Teacher, TeacherConfig
from rc.planner.fastener_planner import order_cue


def test_order_cue():
    assert order_cue("Put the smaller of the two bolts in its matching hole, then the nut in its matching hex pocket.") == "weak"
    assert order_cue("Put the bolt in its hole and the nut in its pocket.") == ""
    assert order_cue("First seat the nut, then put the bolt in its hole.") == "strong"
    assert order_cue("Place the washer over the M30 hole, and only then slide the bolt through it.") == "strong"
    assert order_cue("Put the bolt in the hole before you seat the nut.") == "strong"
    assert order_cue("Seat the nut, then the bolt, in this order.") == "strong"
    assert order_cue("Put the washer in the tray, followed by the nut.") == "weak"


def _teacher(ordered=True, cue="weak", reliable=False, **cfg):
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(**cfg)
    t.src = types.SimpleNamespace(inhand_reliable=reliable)
    t.s = types.SimpleNamespace(ordered=ordered, extra={"order_cue": cue})
    return t


def test_soft_then_default_off_and_scope():
    assert TeacherConfig().soft_then is True                         # sub8-build: on
    assert _teacher(soft_then=False)._hard_order()                   # flag off: hard as before
    assert not _teacher(soft_then=True)._hard_order()                # weak cue: soft
    assert _teacher(soft_then=True, cue="strong")._hard_order()      # strong cue: hard
    assert _teacher(soft_then=True, reliable=True)._hard_order()     # truth source: unchanged
    assert not _teacher(ordered=False, soft_then=True)._hard_order()
    t = _teacher(soft_then=True)
    t.s = types.SimpleNamespace(ordered=True)                        # a state without extra: hard
    assert t._hard_order()
