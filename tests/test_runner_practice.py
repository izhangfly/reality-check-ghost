"""Practice runner: contract checks, chunk stepping, retries, budget, report, evaluate_weights."""
from __future__ import annotations

import importlib.util
import threading
import time

import numpy as np
import pytest

from rc.common.types import DRConfig
from rc.policy.config import write_example_weights
from rc.runner.fakes import FakeCell, calibration
from rc.runner.practice import (HTTPClient, InProcessClient, evaluate_weights, gt_grounding_fn, load_policy,
                                parse_seeds, run_episode, run_practice)


class CountingEnv(FakeCell):
    def __init__(self):
        super().__init__()
        self.n_steps = 0

    def step(self, action):
        self.n_steps += 1
        return super().step(action)


@pytest.fixture
def hold_weights(tmp_path):
    return write_example_weights(tmp_path / "hold", "hold")


def test_parse_seeds():
    assert parse_seeds("0-4") == [0, 1, 2, 3, 4]
    assert parse_seeds("1,3,5-6") == [1, 3, 5, 6]


def test_hold_policy_inprocess_report(hold_weights):
    env = CountingEnv()
    client = InProcessClient(load_policy(str(hold_weights)))
    rep = run_practice(env, client, ["cup_lift_v0"], [0, 1], retry_prob=0.3, verbose=False)
    s = rep["summary"]
    assert s["n"] == 2 and s["violations"] == 0 and s["retry_mismatches"] == 0 and s["timeouts"] == 0
    assert s["retries"] > 0
    assert s["success_rate"] == 0.0 and s["mean_steps"] == 300
    assert env.n_steps == 600                                 # every chunk action applied, no extra steps
    assert s["mean_requests"] < 300 / 8                       # chunks advance the step counter
    for k in ("latency_p50_ms", "latency_p95_ms"):
        assert s[k] > 0
    assert rep["per_task"]["cup_lift_v0"]["n"] == 2


def test_unknown_task_is_reported_not_raised(hold_weights):
    rep = run_practice(FakeCell(), InProcessClient(load_policy(str(hold_weights))), ["nope_v0"], [0], verbose=False)
    assert rep["errors"] == 1 and rep["per_task"]["nope_v0"]["errors"] == 1


class BadPolicy:
    def act(self, obs):
        return {"type": "joint_delta", "values": [0.06, 0, 0, 0, 0, 0], "gripper": 1.0}


class FlakyPolicy:
    def __init__(self):
        self.n = 0

    def act(self, obs):
        self.n += 1
        return {"type": "joint_delta", "values": [0.0] * 6, "gripper": float(self.n % 2)}


class SlowPolicy:
    def act(self, obs):
        time.sleep(0.05)
        return {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}


def test_violations_retry_mismatch_and_timeout():
    env = FakeCell()
    ep = run_episode(env, InProcessClient(BadPolicy()), "cup_lift_v0", 0, max_steps=20, retry_prob=0.0)
    assert ep["violations"] == 20 and "outside" in ep["violation_samples"][0]
    ep = run_episode(env, InProcessClient(FlakyPolicy()), "cup_lift_v0", 0, max_steps=20, retry_prob=1.0)
    assert ep["retry_mismatches"] == 20
    ep = run_episode(env, InProcessClient(SlowPolicy()), "cup_lift_v0", 0, budget_s=0.3, retry_prob=0.0)
    assert ep["timeout"] and ep["steps"] < 300


def test_geom_lifts_on_fakecell_with_gt_grounding(tmp_path):
    w = write_example_weights(tmp_path / "geom", "geom", calibration=calibration(), debug=True)
    env = FakeCell()
    eps = evaluate_weights(str(w), ["cup_lift_v0"], [0, 1, 2], lambda s: DRConfig(seed=s), env=env, gt_grounding=True)
    for e in eps:
        for k in ("task_id", "seed", "success", "steps", "latency_p50", "latency_p95", "violations"):
            assert k in e
        assert e["violations"] == 0
    assert sum(e["success"] for e in eps) == 3, eps
    assert gt_grounding_fn(env)({}, {}).source == "gt"


def test_evaluate_weights_caches_policy(hold_weights):
    env = FakeCell()
    a = evaluate_weights(str(hold_weights), ["cup_lift_v0"], [0], lambda s: None, env=env)
    p1 = load_policy(str(hold_weights))
    b = evaluate_weights(str(hold_weights), ["cup_lift_v0"], [1], lambda s: None, env=env)
    assert load_policy(str(hold_weights)) is p1 and len(a) == len(b) == 1


def test_http_runner_against_served_policy(hold_weights, monkeypatch):
    from rc.runner.serve import make_server
    monkeypatch.setenv("RC_WEIGHTS_DIR", str(hold_weights))
    srv, _ = make_server("127.0.0.1", 0, str(hold_weights))
    srv.start_load()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    client = HTTPClient(f"http://127.0.0.1:{srv.server_address[1]}")
    try:
        rep = run_practice(FakeCell(), client, ["cup_lift_v0"], [0], retry_prob=0.2, verbose=False)
    finally:
        client.close()
        srv.shutdown()
        srv.server_close()
    s = rep["summary"]
    assert rep["readyz"]["ready"] and s["violations"] == 0 and s["retry_mismatches"] == 0 and s["mean_steps"] == 300


@pytest.mark.skipif(importlib.util.find_spec("rc.sim.mockcell") is None, reason="rc/sim/mockcell.py not landed yet")
def test_mockcell_integration(hold_weights):
    from rc.runner.practice import make_env
    env = make_env("rc.sim.mockcell:MockCell")
    eps = evaluate_weights(str(hold_weights), ["cup_lift_v0"], [0], lambda s: DRConfig(seed=s), env=env)
    assert eps[0].get("error") is None, eps
    assert eps[0]["violations"] == 0 and eps[0]["steps"] > 0
    assert np.isfinite(eps[0]["latency_p50"])


def test_calibrate_recovers_fakecell_kinematics(tmp_path):
    import json
    from rc.runner.calibrate import write_geom_weights_for_env
    d = write_geom_weights_for_env(tmp_path / "cal", FakeCell(), "cup_lift_v0")
    cfg = json.loads((d / "config.json").read_text())
    assert json.loads((d / "calibration_fit.json").read_text())["residual_m"] < 1e-9
    assert abs(cfg["kin"]["base_yaw"] - np.pi) < 1e-9
    np.testing.assert_allclose(cfg["kin"]["tcp_pos"], [0, 0.107, 0], atol=1e-6)
    assert cfg["kin"]["approach_axis"] == [0.0, 0.0, 1.0]
    assert cfg["calibration"]["overhead"]["convention"] == "opencv"
