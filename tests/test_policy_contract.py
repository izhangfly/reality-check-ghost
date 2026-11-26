"""RCPolicy behind the judged HTTP contract (rc_runtime server when installed, else rc_sdk)."""
from __future__ import annotations

import json
import threading
import time

import httpx
import numpy as np
import pytest

from rc.common.types import HOME_Q, encode_jpeg_b64, validate_action
from rc.policy.config import write_example_weights
from rc.runner.serve import make_server


def _envelope(step=0, episode_id="ep-1", images=True, **over):
    env = {"episode_id": episode_id, "step": step, "task_id": "cup_lift_v0", "schema_version": 2,
           "instruction": "lift the red cup",
           "proprio": {"joint_pos": list(HOME_Q), "joint_vel": [0.0] * 6, "gripper": 1.0,
                       "ee_pos": [0.8951, -0.0087, 0.2514], "ee_quat": [-0.0289, -0.6302, 0.7751, 0.0355]}}
    if images:
        img = encode_jpeg_b64(np.full((480, 640, 3), 120, np.uint8))
        env["images"] = {"overhead": img, "left": img, "right": img, "wrist": img}
        env["goal"] = img
    env.update(over)
    return env


def _serve(weights, monkeypatch):
    monkeypatch.setenv("RC_WEIGHTS_DIR", str(weights))
    srv, kind = make_server("127.0.0.1", 0, str(weights))
    srv.start_load()
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


@pytest.fixture(params=["hold", "geom"])
def server(request, tmp_path, monkeypatch):
    w = write_example_weights(tmp_path / "w", request.param)
    t0 = time.monotonic()
    srv, url = _serve(w, monkeypatch)
    c = httpx.Client(timeout=30)
    first = c.get(url + "/healthz")
    healthz_s = time.monotonic() - t0
    while not c.get(url + "/readyz").json().get("ready"):
        assert time.monotonic() - t0 < 60, "policy never became ready"
        time.sleep(0.05)
    yield c, url, first, healthz_s
    c.close()
    srv.shutdown()
    srv.server_close()


def test_healthz_readyz(server):
    c, url, first, healthz_s = server
    assert first.status_code == 200 and first.json() == {}
    assert healthz_s < 5.0
    r = c.get(url + "/readyz").json()
    assert r["ready"] is True and r["contract"] == "v0" and r["schema_version"] == 2
    assert r["capabilities"]["chunking"] is True


def test_act_valid_and_echo(server):
    c, url, *_ = server
    r = c.post(url + "/act", content=json.dumps(_envelope()).encode())
    assert r.status_code == 200
    body = r.json()
    assert body["episode_id"] == "ep-1" and body["step"] == 0
    assert r.headers["X-RC-Episode-Id"] == "ep-1" and r.headers["X-RC-Step"] == "0"
    acts = validate_action(body["action"])
    assert 1 <= len(acts) <= 16
    assert all(abs(v) <= 0.049 + 1e-12 for a in acts for v in a.values)


def test_byte_identical_retry_identical_reply(server):
    c, url, *_ = server
    raw = json.dumps(_envelope(step=0, episode_id="retry")).encode()
    a = c.post(url + "/act", content=raw)
    b = c.post(url + "/act", content=raw)
    assert a.status_code == b.status_code == 200
    assert a.content == b.content


def test_chunk_steps_advance_and_validate(server):
    c, url, *_ = server
    step = 0
    for _ in range(6):
        body = c.post(url + "/act", content=json.dumps(_envelope(step=step, episode_id="chunks")).encode()).json()
        acts = validate_action(body["action"])
        if len(acts) > 1:
            assert body["action"]["type"] == "action_chunk" and body["action"]["chunk_len"] == len(acts)
        step += len(acts)
    assert step > 6


def test_malformed_requests_400(server):
    c, url, *_ = server
    assert c.post(url + "/act", content=b"{not json").status_code == 400
    assert c.post(url + "/act", content=json.dumps({"step": 0}).encode()).status_code == 400
    assert c.post(url + "/act", content=json.dumps({"episode_id": "x"}).encode()).status_code == 400
    assert c.post(url + "/act", content=b"[1,2]").status_code == 400


@pytest.mark.parametrize("mutate", [
    lambda e: e.pop("images"),
    lambda e: e.update(images={"overhead": "not-base64!!", "wrist": ""}),
    lambda e: e.update(images={"top": encode_jpeg_b64(np.zeros((480, 640, 3), np.uint8))}),
    lambda e: e.update(images=None, goal=12),
    lambda e: e.pop("proprio"),
    lambda e: e.update(proprio={"joint_pos": [float("nan")] * 6}),
    lambda e: e.update(step="seven"),
    lambda e: e.update(instruction=None, task_id=None),
])
def test_degraded_inputs_still_valid_action(server, mutate):
    c, url, *_ = server
    env = _envelope(step=0, episode_id="degraded")
    mutate(env)
    r = c.post(url + "/act", content=json.dumps(env).encode())
    assert r.status_code == 200, r.text
    validate_action(r.json()["action"])


def test_deterministic_across_instances(tmp_path, monkeypatch):
    """Same request sequence -> same replies in two fresh policy processes (pure function)."""
    from rc.policy.main import RCPolicy
    w = write_example_weights(tmp_path / "w", "geom")
    monkeypatch.setenv("RC_WEIGHTS_DIR", str(w))
    outs = []
    for _ in range(2):
        p = RCPolicy()
        p.load()
        seq, step = [], 0
        for _ in range(5):
            a = p.act(_envelope(step=step, episode_id="det"))
            seq.append(json.dumps(a, sort_keys=True))
            step += len(validate_action(a))
        outs.append(seq)
    assert outs[0] == outs[1]


def test_inprocess_flywheel_path(tmp_path, monkeypatch):
    """rc/flywheel builds RCPolicy() with RC_WEIGHTS_DIR set, then load() and act(envelope)."""
    from rc.policy.main import RCPolicy
    w = write_example_weights(tmp_path / "w", "hold", debug=True)
    monkeypatch.setenv("RC_WEIGHTS_DIR", str(w))
    p = RCPolicy()
    p.load()
    a = p.act(_envelope())
    validate_action(a)
    assert a["_ghost"]["phase"]
    assert p.latency_stats()["n"] == 1


def test_bare_lerobot_config_is_recognised(tmp_path):
    from rc.policy.config import load_config
    (tmp_path / "config.json").write_text(json.dumps({"type": "smolvla", "chunk_size": 50}))
    cfg = load_config(tmp_path)
    assert cfg.backend == "smolvla" and cfg.checkpoint == "."
    (tmp_path / "ghost.json").write_text(json.dumps({"backend": "hold", "chunk": {"mode": "fixed"}}))
    cfg = load_config(tmp_path)
    assert cfg.backend == "hold" and cfg.chunk.mode == "fixed" and cfg.chunk.horizons["transport"] == 16
