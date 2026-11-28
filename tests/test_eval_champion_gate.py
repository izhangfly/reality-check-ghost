"""Offline tests for tools/champion_gate.py (no network, no Modal)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("champion_gate", ROOT / "tools" / "champion_gate.py")
G = importlib.util.module_from_spec(spec)
sys.modules["champion_gate"] = G
spec.loader.exec_module(G)

SHA_A = "a" * 40
SHA_B = "b" * 40


def test_parse_pin_requires_full_sha():
    assert G.parse_pin(f"https://github.com/o/r@{SHA_A}", "repo") == ("https://github.com/o/r", SHA_A)
    assert G.parse_pin(f"github.com/o/r@{SHA_A}", "repo")[0] == "https://github.com/o/r"
    assert G.parse_pin(f"https://huggingface.co/o/m@{SHA_B}", "weights") == ("o/m", SHA_B)
    for bad in ("https://github.com/o/r@main", "https://github.com/o/r", f"git@github.com:o/r@{SHA_A}",
                f"https://gitlab.com/o/r@{SHA_A}"):
        with pytest.raises(G.GateError):
            G.parse_pin(bad, "repo")
    with pytest.raises(G.GateError):
        G.parse_pin("o/m@abc123", "weights")


def _pack(root: Path, sha: str, engine: str = "x = 1\n") -> Path:
    (root / "engine").mkdir(parents=True)
    (root / "engine" / "e.py").write_text(engine)
    (root / "runtime").mkdir()
    (root / "runtime" / "release.json").write_text(json.dumps(
        {"release_id": "rc-policy-v13", "image": {"repository": "ghcr.io/x/rc-policy", "manifest_digest": "sha256:" + "1" * 64}}))
    (root / "PUBLISHED_FROM").write_text(sha + "\n")
    return root


def test_stage_pack_fresh_stale_and_network(tmp_path):
    fresh = _pack(tmp_path / "fresh", SHA_A)
    st, use = G.stage_pack(tmp_path / "w1", None, expect_digest=None, download=lambda d: fresh)
    assert st["ok"] and use == fresh and st["release"]["image"].startswith("ghcr.io/x/rc-policy@sha256:")
    stale = _pack(tmp_path / "stale", SHA_B, engine="x = 2\n")
    st, use = G.stage_pack(tmp_path / "w2", stale, expect_digest=None, download=lambda d: fresh)
    assert not st["ok"] and "STALE PACK" in st["reasons"][0] and st["changed_code_dirs"] == ["engine"]

    def boom(d):
        raise G.GateError("network down")
    st, use = G.stage_pack(tmp_path / "w3", None, expect_digest=None, download=boom)
    assert not st["ok"] and use is None and "fail closed" in st["reasons"][0]
    st, _ = G.stage_pack(tmp_path / "w4", None, expect_digest="sha256:" + "2" * 64, download=lambda d: fresh)
    assert not st["ok"] and "IMAGE MISMATCH" in st["reasons"][0]


def test_end_class():
    assert G.end_class({"success": True, "steps": 100}) == "success"
    assert G.end_class({"end_reason": "protective_stop", "protective_stop": {"limit": "speed:tcp"}}) == \
        "protective_stop:speed:tcp"
    assert G.end_class({"end_reason": "act_budget_exceeded"}) == "budget"
    assert G.end_class({"steps": 1200}) == "step_limit"
    assert G.end_class({"failure_code": "policy_timeout"}) == "error:policy_timeout"


def _rep(rows, **kw):
    return {"rows": rows, "errors": [], "selfcheck": {"rc": 0}, "engine_tasks": ["a", "b"], **kw}


def test_evaluate_replica_go_and_no_go():
    ok = [{"task": t, "seed": s, "success": True, "score": 90.0, "steps": 200, "act": {"total_s": 2.0}}
          for t in ("a", "b") for s in (1, 2)]
    ev = G.evaluate_replica(_rep(ok), reps_expected=4, min_success=0.5, act_budget_s=60)
    assert ev["ok"], ev["reasons"]
    bad = ok[:3] + [{"task": "b", "seed": 2, "success": False, "score": 0.0, "steps": 60,
                     "end_reason": "protective_stop", "protective_stop": {"limit": "plane:left", "value": 0.46, "step": 59},
                     "act": {"total_s": 1.0}}]
    ev = G.evaluate_replica(_rep(bad), reps_expected=4, min_success=0.5, act_budget_s=60)
    assert not ev["ok"] and any("protective_stop:plane:left" in r for r in ev["reasons"])
    assert ev["summary"]["end_classes"] == {"success": 3, "protective_stop:plane:left": 1}
    ev = G.evaluate_replica(_rep(ok[:3]), reps_expected=4, min_success=0.5, act_budget_s=60)
    assert not ev["ok"] and "only 3 of 4" in ev["reasons"][0]
    ev = G.evaluate_replica(_rep(ok, selfcheck={"rc": 1, "tail": "x"}), reps_expected=4, min_success=0.5,
                            act_budget_s=60)
    assert not ev["ok"]
    slow = [dict(r, act={"total_s": 40.0}) for r in ok]
    ev = G.evaluate_replica(_rep(slow), reps_expected=4, min_success=0.5, act_budget_s=60)
    assert ev["ok"] and ev["warnings"]


def test_scan_text():
    tok = "hf_" + "A1b2C3d4" * 4
    text = "\n".join([
        "srv = '0.0.0.0'; local = '127.0.0.1'",
        "host = '10.1.2.3'",
        f"token = '{tok}'",
        "# tuned on the event pack f864e36",
        "version = '1.2.3'",
        "see /home/someone/x",
    ])
    found = {(lvl, code) for lvl, code, _, _ in G.scan_text(text, "f.py")}
    assert ("error", "ip_literal") in found and ("error", "hf_token") in found and ("error", "event_word") in found
    assert ("warn", "local_path") in found
    ips = [s for lvl, code, _, s in G.scan_text(text, "f.py") if code == "ip_literal"]
    assert ips == ["10.1.2.3"]
    assert G.scan_text("# event pack", "f.py", allow=("event pack",)) == []


def test_check_manifest(tmp_path):
    (tmp_path / "policy").mkdir()
    (tmp_path / "policy" / "p.py").write_text("")
    (tmp_path / "manifest.json").write_text(json.dumps({"contract": "v0", "schema_version": 3, "entry_point": "policy.p:P"}))
    assert G.check_manifest(tmp_path) == []
    (tmp_path / "manifest.json").write_text(json.dumps({"contract": "v0", "schema_version": 2, "entry_point": "policy.q:P"}))
    r = G.check_manifest(tmp_path)
    assert any("schema_version 3" in x for x in r) and any("not found" in x for x in r)
    (tmp_path / "manifest.json").write_text("{bad")
    assert G.check_manifest(tmp_path)
