"""RC_NUT_HOVER_LOOK (default off): a short grasp-hover look for a nut on its first clean attempt only."""
import types

import numpy as np

from rc.oracle.fastener_state import PartState
from rc.oracle.fastener_teacher import Teacher


def _teacher(attempts=1, n_fail=0, suspect=(), reliable=False):
    t = Teacher.__new__(Teacher)
    parts = {"nut": PartState("nut", "nut_m30", np.zeros(3), np.eye(3)),
             "bolt": PartState("bolt", "bolt_m16x50", np.zeros(3), np.eye(3))}
    t.s = types.SimpleNamespace(parts=parts)
    t._gm = {"nut": types.SimpleNamespace(n_fail=n_fail)} if n_fail else {}
    t.trace = types.SimpleNamespace(attempts={"nut": attempts, "bolt": attempts})
    t.suspect = set(suspect)
    t.src = types.SimpleNamespace(inhand_reliable=reliable)
    return t


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("RC_NUT_HOVER_LOOK", raising=False)
    assert _teacher()._nut_hover_look("nut") == 0


def test_on_for_a_first_clean_nut_attempt_only(monkeypatch):
    monkeypatch.setenv("RC_NUT_HOVER_LOOK", "4")
    assert _teacher()._nut_hover_look("nut") == 4
    assert _teacher()._nut_hover_look("bolt") == 0               # bolts keep the full look
    assert _teacher(attempts=2)._nut_hover_look("nut") == 0      # a re-try
    assert _teacher(n_fail=1)._nut_hover_look("nut") == 0        # after a failed grasp
    assert _teacher(suspect=("nut",))._nut_hover_look("nut") == 0
    assert _teacher(reliable=True)._nut_hover_look("nut") == 0   # privileged state: no look to shorten


def test_bad_value_is_off(monkeypatch):
    monkeypatch.setenv("RC_NUT_HOVER_LOOK", "x")
    assert _teacher()._nut_hover_look("nut") == 0
