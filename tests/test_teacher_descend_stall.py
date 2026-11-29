"""descend_stall (RC_DESCEND_STALL): a grasp descent held off its command by a contact ends after n still steps."""
from types import SimpleNamespace

import numpy as np

from rc.oracle import fastener_teacher as ft


def _teacher(n, qerr, vel=0.0, phase="descend:w"):
    q = np.zeros(6)
    t = SimpleNamespace(cfg=ft.TeacherConfig(descend_stall=n), q=q, grip=1.0, phase=phase, step=0,
                        trace=SimpleNamespace(events=[]),
                        arm=SimpleNamespace(step_toward=lambda *a: (np.zeros(6), 0.0, 0.0)),
                        r=SimpleNamespace(joint_pos=lambda: q + qerr, joint_vel=lambda: np.full(6, vel)))

    def emit(dq, g):
        t.step += 1
        yield (dq, g)
    t._emit = emit
    return t


def _steps(t, **k):
    return len(list(ft.Teacher.move(t, (np.zeros(3), np.eye(3)), 0.1, settle=0.002, max_steps=120, **k)))


def test_default_off():
    assert ft.TeacherConfig().descend_stall == 0


def test_off_waits_for_the_cap():
    assert _steps(_teacher(0, 0.03)) == 120


def test_on_leaves_after_n_still_steps():
    t = _teacher(6, 0.03)
    assert _steps(t) == 5       # the 6th still check returns before a 6th action is sent
    assert "descend_stall" in t.trace.events[0]


def test_moving_joints_keep_waiting():
    assert _steps(_teacher(6, 0.03, vel=0.05)) == 120


def test_other_phases_and_unsettled_moves_unchanged():
    assert _steps(_teacher(6, 0.03, phase="insert:w")) == 120
    t = _teacher(6, 0.03)
    assert len(list(ft.Teacher.move(t, (np.zeros(3), np.eye(3)), 0.1, max_steps=120))) == 0


def test_normal_settle_exit_unchanged():
    assert _steps(_teacher(6, 0.001)) == 0 and _steps(_teacher(6, 0.008)) == 0
