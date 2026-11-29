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
    assert use is None and not st["ok"] and "STALE PACK" in st["reasons"][0] and st["changed_code_dirs"] == ["engine"]

    def boom(d):
        raise G.GateError("network down")
    st, use = G.stage_pack(tmp_path / "w3", None, expect_digest=None, download=boom)
    assert not st["ok"] and use is None and "fail closed" in st["reasons"][0]
    st, use = G.stage_pack(tmp_path / "w4", None, expect_digest="sha256:" + "2" * 64, download=lambda d: fresh)
    assert use is None and not st["ok"] and "IMAGE MISMATCH" in st["reasons"][0]


def test_same_stamp_with_a_different_engine_asset(tmp_path):
    fresh, local = (_pack(tmp_path / name, SHA_A) for name in ("fresh", "local"))
    for pack in (fresh, local):
        (pack / "engine/cell.xml").write_text('<joint damping="1"/>')
    (local / "engine/__pycache__").mkdir()
    (local / "engine/__pycache__/helper.pyc").write_bytes(b"cache")
    stage, use = G.stage_pack(tmp_path / "work", local, expect_digest=None, download=lambda _: fresh)
    assert stage["ok"] and use is not None
    (local / "engine/cell.xml").write_text('<joint damping="0.1"/>')
    stage, use = G.stage_pack(tmp_path / "work", local, expect_digest=None, download=lambda _: fresh)
    assert use is None and not stage["ok"] and stage["changed_code_dirs"] == ["engine"]


@pytest.mark.parametrize("failed_stage", ["checks", "sanitise"])
def test_static_rejection_does_not_schedule_gpu(tmp_path, monkeypatch, failed_stage):
    pack = _pack(tmp_path / "pack", SHA_A)
    monkeypatch.setattr(G, "stage_pack", lambda *a, **kw: (
        G._stage(True, release=G.release_info(pack), published_from=SHA_A), pack))
    monkeypatch.setattr(G, "stage_fetch", lambda *a, **kw: (G._stage(True), tmp_path, tmp_path))

    def stage(name):
        return {**G._stage(name != failed_stage), "reasons": ["invalid input"] if name == failed_stage else []}

    monkeypatch.setattr(G, "stage_checks", lambda *a: stage("checks"))
    monkeypatch.setattr(G, "stage_sanitise", lambda *a: stage("sanitise"))
    monkeypatch.setattr(G, "run_replica", lambda *a: pytest.fail("GPU scheduled for a rejected candidate"))
    out = tmp_path / "decision.json"
    assert G.main(["--repo", f"github.com/o/r@{SHA_A}", "--weights", f"o/m@{SHA_B}", "--out", str(out)]) == 1
    decision = json.loads(out.read_text())
    assert decision["verdict"] == "NO-GO"
    assert decision["stages"]["replica"]["skipped"]


def test_end_class():
    assert G.end_class({"success": True, "steps": 100}) == "success"
    assert G.end_class({"end_reason": "protective_stop", "protective_stop": {"limit": "speed:tcp"}}) == \
        "protective_stop:speed:tcp"
    assert G.end_class({"end_reason": "act_budget_exceeded"}) == "budget"
    assert G.end_class({"steps": 1200}) == "step_limit"
    assert G.end_class({"failure_code": "policy_timeout"}) == "error:policy_timeout"


def _rep(rows, **kw):
    return {"rows": rows, "errors": [], "selfcheck": {"rc": 0}, "engine_tasks": ["a", "b"],
            "score": {"total": 90.0}, **kw}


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


@pytest.mark.parametrize("row", [
    {"completed": True, "success": True},
    {"completed": True, "score": None},
    {"completed": True, "score": float("nan")},
    {"completed": True, "score": float("inf")},
    {"completed": True, "score": True},
    {"completed": True, "score": "90"},
])
def test_completed_episode_requires_finite_engine_score(row):
    ev = G.evaluate_replica(_rep([{"task": "a", "seed": 7, **row}]),
                            reps_expected=1, min_success=0.0, act_budget_s=60)
    assert not ev["ok"]
    assert any("a seed 7" in reason and "engine score" in reason for reason in ev["reasons"])
    assert ev["summary"]["per_task"]["a"]["mean_score"] is None


@pytest.mark.parametrize(("aggregate", "message"), [
    ({"score": {"total": 90.0}, "agg_failure": "episode scores incomplete"}, "episode scores incomplete"),
    ({"score": {"error": "ValueError: engine scorer crashed"}}, "ValueError: engine scorer crashed"),
    ({"score": None}, "no finite total"),
    ({"score": {}}, "no finite total"),
    ({"score": {"total": None}}, "no finite total"),
    ({"score": {"total": float("nan")}}, "no finite total"),
    ({"score": {"total": float("-inf")}}, "no finite total"),
    ({"score": {"total": True}}, "no finite total"),
])
def test_replica_requires_official_aggregate(aggregate, message):
    plan = G.build_plan(["a"], 1, 7, 0, [], 0)
    row = {"task": "a", "seed": 7, "profile": "public", "completed": True, "success": True, "score": 90.0}
    rep = {"slices": {"public": _rep([row], **aggregate)}}
    ev = G.evaluate_slices(rep, plan, min_success=0.5, act_budget_s=60)
    assert not ev["ok"]
    assert any("official runner aggregate" in reason and message in reason for reason in ev["reasons"])


@pytest.mark.parametrize("score", [0, 7.5])
def test_score_guard_preserves_finite_scores_and_unscored_team_failures(score):
    rows = [{"task": "a", "seed": 7, "completed": True, "score": score, "end_reason": "step_limit"},
            {"task": "a", "seed": 8, "completed": False, "score": None, "failure_code": "policy_timeout"}]
    ev = G.evaluate_replica(_rep(rows, score={"total": score / 2}),
                            reps_expected=2, min_success=0.0, act_budget_s=60)
    assert ev["reasons"] == ["a seed 8: error:policy_timeout"]
    assert ev["summary"]["per_task"]["a"]["mean_score"] == score / 2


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


def test_build_plan_eval_every_4():
    plan = G.build_plan(["a", "b"], 8, 100, 4, ["s1", "s2"], 2)
    pub = plan["slices"]["public"]
    assert len(pub) == 16 and sum(x["profile"] == "eval" for x in pub) == 4
    assert [x["profile"] for x in pub[:4]] == ["public", "public", "public", "eval"]
    assert len(plan["slices"]["standins"]) == 4
    assert "standins" not in G.build_plan(["a"], 4, 0, 0, [], 2)["slices"]


def test_standins_and_eval_profile_shipped():
    tasks = G.standin_tasks(G.STANDINS)
    assert len(tasks) == 8
    prof = json.loads((G.STANDINS / "profiles" / "eval.json").read_text())
    assert prof["profile"] == "eval" and prof["fixture_pose"] == {"xy_m": 0.06, "yaw_deg": 35}
    assert prof["camera_jitter"]["pos_m"] <= 0.05 and prof["clutter"]["max"] <= 4  # the engine's own bounds


def test_evaluate_slices():
    plan = G.build_plan(["a"], 4, 0, 4, ["s"], 2)

    def row(t, seed, prof, ok=True, score=90.0, **kw):
        return {"task": t, "seed": seed, "profile": prof, "success": ok, "score": score, "steps": 100,
                "act": {"total_s": 1.0}, **kw}
    rep = {"slices": {
        "public": _rep([row("a", 0, "public"), row("a", 1, "public"), row("a", 2, "public"),
                        row("a", 3, "eval", ok=False, score=10.0, steps=1200)], score={"total": 70.0}),
        "standins": _rep([row("s", 0, "public"), row("s", 1, "public", ok=False, score=0.0,
                                                     end_reason="protective_stop",
                                                     protective_stop={"limit": "joint:J3"})], score={"total": 45.0})}}
    ev = G.evaluate_slices(rep, plan, min_success=0.5, act_budget_s=60, eval_drop_warn=20)
    assert ev["summary"]["public"]["task_mean"] == 90.0 and ev["summary"]["eval-like"]["n"] == 1
    assert any("eval-like" in w for w in ev["warnings"])
    assert not ev["ok"] and any("[standins]" in r and "joint:J3" in r for r in ev["reasons"])
    ev = G.evaluate_slices({"slices": {}}, plan, min_success=0.5, act_budget_s=60)
    assert not ev["ok"]


def test_build_plan_shards_whole_tasks():
    plan = G.build_plan(["a"], 4, 0, 4, [f"s{i}" for i in range(8)], 2, standin_shards=3)
    names = [k for k in plan["slices"] if k.startswith("standins")]
    assert names == ["standins1", "standins2", "standins3"]
    seen = [x["task"] for k in names for x in plan["slices"][k]]
    assert len(seen) == 16 and len(set(seen)) == 8
    assert all(len({x["task"] for x in plan["slices"][k]}) <= 3 for k in names)
