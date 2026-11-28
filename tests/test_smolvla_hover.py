import numpy as np
import pytest

from tools.smolvla_hover import (
    HORIZON,
    TabletopCell,
    fit_readout,
    offsets,
    record,
    register_scene,
    replay,
    score_arm,
)


def test_readout_returns_offsets_from_command_not_measured_state():
    cmd = np.full(6, 1.5)
    state = np.zeros(20)
    pred = np.zeros((HORIZON, 6))
    target = np.arange(HORIZON)[:, None] * np.full(6, 0.01)
    samples = [(pred, cmd, state, target)] * 2
    for use_model in (False, True):
        head = fit_readout(samples, use_model)
        np.testing.assert_allclose(offsets(head, pred, cmd, state, use_model), target)


def test_teacher_replay_reports_measured_hover_and_executed_delta():
    from rc.sim.tabletop_env import _import_engine

    _import_engine()
    pytest.importorskip("rc_engine.tasks.tabletop", reason="requires the external contestant engine")
    task = register_scene(16, False)
    cell = TabletopCell(render=False)
    try:
        trace = record(cell, task, 68200)
        start = trace["starts"]["terminal"]
        replay(cell, task, 68200, trace, start)
        before = cell.joint_command()
        arm = score_arm(cell, task, 68200, trace, start)
        assert len(arm["steps"]) == HORIZON
        assert trace["command_reconstruction_error"] < 1e-5
        assert trace["target_decode_error"] < 1e-5
        np.testing.assert_allclose(arm["steps"][0]["applied"], trace["applied"][start], atol=1e-6)
        np.testing.assert_allclose(
            before + np.sum(trace["applied"][start : start + HORIZON], axis=0), cell.joint_command(), atol=1e-6
        )
        assert arm["settled_hit"] and not arm["stop"]
    finally:
        for env in cell._envs.values():
            env.close()
