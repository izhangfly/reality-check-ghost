"""On-edge nut recovery flags (sweep b1: on-edge goal nuts): onedge_abort, onedge_tray_keep."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from rc.oracle.fastener_state import PartState
from rc.oracle.fastener_teacher import Teacher, TeacherConfig


def _on_edge_R() -> np.ndarray:
    # nut axis (body z) horizontal along world x
    return np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])


def _teacher(R: np.ndarray, **cfg) -> Teacher:
    t = Teacher.__new__(Teacher)
    t.cfg = TeacherConfig(**cfg)
    t.s = SimpleNamespace(parts={"n": PartState("n", "nut_m30", np.array([0.8, 0.0, 0.023]), R)}, table_z=0.0)
    t.force_flat = set()
    t._edge_abort = {}
    t._picked_state = "flat"
    t.src = SimpleNamespace(inhand_reliable=False)
    return t


def test_flags_sub9_defaults():
    c = TeacherConfig()
    assert c.onedge_abort is True and c.onedge_tray_keep is False          # sub9-build: abort on, tray_keep off


def test_abort_when_the_hover_look_reads_on_edge():
    t = _teacher(_on_edge_R(), onedge_abort=True)
    assert PartState("n", "nut_m30", np.zeros(3), _on_edge_R()).cls() == "on_edge"
    assert t._onedge_abort_now("n")


def test_no_abort_flat_off_capped_forced_or_truth():
    assert not _teacher(np.eye(3), onedge_abort=True)._onedge_abort_now("n")          # still flat
    assert not _teacher(_on_edge_R(), onedge_abort=False)._onedge_abort_now("n")       # flag off
    t = _teacher(_on_edge_R(), onedge_abort=True)
    t._edge_abort["n"] = 1
    assert not t._onedge_abort_now("n")                                                # cap reached
    t = _teacher(_on_edge_R(), onedge_abort=True)
    t.force_flat.add("n")
    assert not t._onedge_abort_now("n")                                                # pushed: grasp as is
    t = _teacher(_on_edge_R(), onedge_abort=True)
    t.src = SimpleNamespace(inhand_reliable=True)
    assert not t._onedge_abort_now("n")                                                # truth source
    t = _teacher(_on_edge_R(), onedge_abort=True)
    t._picked_state = "on_edge"
    assert not t._onedge_abort_now("n")                                                # not a flat grasp
