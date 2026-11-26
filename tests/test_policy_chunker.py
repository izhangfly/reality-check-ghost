"""Chunker (phase horizons, soft inpainting), safety (clip, grasp-confirm, workspace, slip), kinematics."""
from __future__ import annotations

import json

import numpy as np
import pytest

from rc.common.types import HOME_Q, Proprio, validate_action
from rc.policy.chunker import Chunker, gripper_switch_index, phase_from_aux
from rc.policy.config import ChunkConfig, KinConfig, SafetyConfig
from rc.policy.main import EpisodeState
from rc.policy.safety import Safety

Q0 = np.array(HOME_Q)


def _prop(g=1.0, z=0.4, q=Q0):
    return Proprio(np.array(q, float), np.zeros(6), g, np.array([0.6, 0.0, z]), np.array([1.0, 0, 0, 0]))


def _ep(gripper_cmd=1.0):
    ep = EpisodeState("e")
    ep.q_cmd = Q0.copy()
    ep.gripper_cmd = gripper_cmd
    return ep


def _targets(n=20, g=1.0, dq=0.01):
    t = np.tile(np.r_[Q0, g], (n, 1))
    t[:, :6] += dq * np.arange(1, n + 1)[:, None]
    return t


# ------------------------------------------------------------------ chunker
@pytest.mark.parametrize("phase,h", [("transport", 16), ("approach", 12), ("pre_grasp", 4), ("place", 4),
                                     ("release", 4), ("gripper_event", 2), ("lifted", 16), ("reached", 4)])
def test_horizon_by_phase(phase, h):
    ch = Chunker(ChunkConfig())
    p, src = ch.phase(_ep(), _prop(), {"phase": phase}, _targets())
    assert src == "aux"
    assert ch.horizon(p, {}, step=0, available=50) == h


def test_phase_logits():
    assert phase_from_aux({"phase_logits": [0.1, 3.0, 0.2], "phase_names": ["start", "transported", "done"]}) == "place"


def test_gripper_switch_overrides_aux():
    ch = Chunker(ChunkConfig())
    t = _targets(g=1.0)
    t[1:, 6] = 0.0                                      # close on row 1
    assert gripper_switch_index(t, 1.0) == 1
    p, src = ch.phase(_ep(1.0), _prop(), {"phase": "transport"}, t)
    assert (p, src) == ("gripper_event", "cmd")


def test_heuristic_phases():
    ch = Chunker(ChunkConfig())
    ep = _ep(1.0)
    ep.tcp_speed = 0.5
    assert ch.phase(ep, _prop(z=0.4), {}, _targets())[0] == "approach"
    ep.tcp_speed = 0.01
    assert ch.phase(ep, _prop(z=0.1), {}, _targets())[0] == "pre_grasp"
    ep = _ep(0.0)
    ep.tcp_speed = 0.5
    assert ch.phase(ep, _prop(g=0.4, z=0.3), {}, _targets(g=0.0))[0] == "transport"
    ep.tcp_speed = 0.01
    assert ch.phase(ep, _prop(g=0.4, z=0.1), {}, _targets(g=0.0))[0] == "place"
    ep.prev_gripper = 0.9                               # measured opening moving
    assert ch.phase(ep, _prop(g=0.5, z=0.1), {}, _targets(g=0.0))[0] == "gripper_event"


def test_spread_episode_end_and_fixed():
    ch = Chunker(ChunkConfig())
    assert ch.horizon("transport", {"spread": 0.08}, step=0, available=50) == 4      # 16 * 0.02/0.08
    assert ch.horizon("transport", {}, step=295, available=50) == 5
    assert ch.horizon("transport", {}, step=0, available=3) == 3
    assert Chunker(ChunkConfig(mode="fixed", fixed_len=5)).horizon("transport", {}, 0, 50) == 5


def test_soft_inpainting_blend():
    ch = Chunker(ChunkConfig(blend_steps=4, blend_w0=0.75))
    ep = _ep()
    old = np.tile(np.r_[Q0 + 1.0, 1.0], (10, 1))
    ep.tail_start, ep.tail = 100, old
    new = np.tile(np.r_[Q0, 0.0], (8, 1))
    out = ch.merge(ep, 102, new)                         # aligned 2 steps into the tail
    w = 0.75 * (1 - np.arange(4) / 4)
    np.testing.assert_allclose(out[:4, 0], Q0[0] + w)
    np.testing.assert_allclose(out[4:, :6], new[4:, :6])
    np.testing.assert_allclose(out[:, 6], 0.0)          # gripper follows the new prediction
    assert np.array_equal(ch.merge(ep, 200, new), new)  # tail out of range -> untouched
    assert np.array_equal(Chunker(ChunkConfig(overlap="none")).merge(ep, 102, new), new)


# ------------------------------------------------------------------ safety
def test_deltas_clipped_and_integrated():
    s = Safety(SafetyConfig(workspace=False))
    ep = _ep()
    t = np.tile(np.r_[Q0 + 0.3, 1.0], (5, 1))
    plan = s.plan(ep, 0, t)
    vals = np.array([a.values for a in plan.actions])
    assert np.all(np.abs(vals) <= 0.049 + 1e-12) and np.allclose(vals, 0.049)
    np.testing.assert_allclose(plan.q_end, Q0 + 5 * 0.049)


def test_grasp_confirm_truncates_then_holds():
    s = Safety(SafetyConfig(workspace=False, grasp_confirm_max_steps=10))
    ep = _ep(1.0)
    t = _targets(n=8)
    t[3:, 6] = 0.0
    plan = s.plan(ep, 40, t)
    assert len(plan.actions) == 4 and plan.actions[-1].gripper == 0.0 and plan.info["close_at"] == 43
    ep.grasp_wait_step, ep.gripper_cmd = 43, 0.0
    ep.prev_gripper = 1.0
    assert s.grasp_hold(ep, 44, _prop(g=0.75)) == 2          # still closing -> hold
    ep.prev_gripper = 0.75
    assert s.grasp_hold(ep, 46, _prop(g=0.40)) == 2
    ep.prev_gripper = 0.40
    assert s.grasp_hold(ep, 48, _prop(g=0.40)) == 0          # stable -> released
    assert ep.grasp_wait_step is None
    ep.grasp_wait_step, ep.prev_gripper = 43, 1.0
    assert s.grasp_hold(ep, 53, _prop(g=1.0)) == 0           # timed out after 10 steps
    hold = s.hold_plan(_ep(0.0), 2)
    assert all(a.values == (0.0,) * 6 and a.gripper == 0.0 for a in hold.actions)


def test_workspace_blocks_descent_below_floor():
    from rc.policy.kin import Kinematics
    kin = Kinematics(kc=KinConfig())
    s = Safety(SafetyConfig(workspace_lo=[-2, -2, 0.20], workspace_hi=[2, 2, 2]), kin)
    ep = _ep()
    q_goal, _ = kin.ik(Q0, np.array([0.6, 0.0, 0.05]))
    t = np.tile(np.r_[q_goal, 1.0], (16, 1))
    plan = s.plan(ep, 0, t)
    q = Q0.copy()
    for a in plan.actions:
        q = q + np.array(a.values)
        assert kin.fk_pos(q)[2] >= 0.20 - 1e-6
    assert plan.info["clamped"] > 0


def test_slip_flag():
    s = Safety(SafetyConfig(slip_consecutive=2))
    ep = _ep(0.0)
    s.observe(ep, 10, _prop(g=0.01))
    assert not ep.slip
    s.observe(ep, 12, _prop(g=0.0))
    assert ep.slip
    s.observe(ep, 14, _prop(g=0.4))
    assert not ep.slip


def test_resync_command_estimate():
    s = Safety(SafetyConfig(resync_tol=0.15))
    ep = _ep()
    ep.q_cmd = Q0 + 0.05
    s.observe(ep, 1, _prop(q=Q0))
    np.testing.assert_allclose(ep.q_cmd, Q0 + 0.05)          # within tolerance: keep command
    ep.q_cmd = Q0 + 0.5
    s.observe(ep, 2, _prop(q=Q0))
    np.testing.assert_allclose(ep.q_cmd, Q0)                 # drifted: resync to measured


# ------------------------------------------------------------------ kinematics
def test_kin_matches_organiser_home_pose():
    from rc.policy.kin import Kinematics, _mat_to_quat
    p, R = Kinematics(kc=KinConfig()).fk(Q0)
    np.testing.assert_allclose(p, [0.8951, -0.0087, 0.2514], atol=2e-4)
    np.testing.assert_allclose(_mat_to_quat(R), [-0.0289, -0.6302, 0.7751, 0.0355], atol=2e-4)


def test_fit_tcp_recovers_offset():
    from rc.policy.kin import Kinematics, _mat_to_quat, fit_tcp
    kc = KinConfig(base_yaw=0.0, tcp_pos=[0.0, 0.0, 0.156], tcp_rot=np.eye(3).tolist())
    k = Kinematics(kc=kc)
    rng = np.random.default_rng(0)
    qs = Q0 + rng.uniform(-0.5, 0.5, (20, 6))
    pos, quat = zip(*[(k.fk(q)[0], _mat_to_quat(k.fk(q)[1])) for q in qs])
    fit = fit_tcp(qs, np.array(pos), np.array(quat))
    assert fit["base_yaw"] == 0.0 and fit["residual"] < 1e-6
    np.testing.assert_allclose(fit["tcp_pos"], [0, 0, 0.156], atol=1e-6)
    np.testing.assert_allclose(fit["tcp_rot"], np.eye(3), atol=1e-5)


# ------------------------------------------------------------------ end to end through RCPolicy
def test_policy_truncates_chunk_at_close_and_holds(tmp_path, monkeypatch):
    """A backend that closes the gripper mid-chunk: the reply ends at the close, then grasp-confirm holds."""
    from rc.policy.backends.base import Backend, Prediction
    from rc.policy.config import write_example_weights
    from rc.policy.main import RCPolicy

    class Closer(Backend):
        def predict(self, batch):
            t = np.tile(np.r_[batch["q_cmd"], 1.0], (16, 1))
            t[5:, 6] = 0.0
            return Prediction(t, {"phase": "transport"})

    monkeypatch.setenv("RC_WEIGHTS_DIR", str(write_example_weights(tmp_path / "w", "hold", debug=True)))
    p = RCPolicy()
    p.load()
    p.backend = Closer()
    env = {"episode_id": "c", "step": 0, "proprio": {"joint_pos": list(HOME_Q), "gripper": 1.0}}
    a = validate_action(p.act(env))
    assert len(a) == 6 and a[-1].gripper == 0.0 and a[0].gripper == 1.0
    r = p.act({"episode_id": "c", "step": 6, "proprio": {"joint_pos": list(HOME_Q), "gripper": 0.8}})
    assert r["_ghost"]["hold"] is True and len(validate_action(r)) == 2
    json.dumps(r)
