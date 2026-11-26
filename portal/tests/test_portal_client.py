"""The real urllib client and worker against the app on a local port."""
import json
import sys

import pytest
from conftest import TOKENS

from rc.portal_client import PortalClient, PortalError
from rc.portal_client.cli import main as cli_main
from rc.portal_client.report import evals_from_report
from rc.portal_client.worker import run_worker


@pytest.fixture
def pc(live_url):
    return PortalClient(live_url, TOKENS["ian"][1])


def test_from_env(tmp_path, monkeypatch, live_url):
    monkeypatch.delenv("RC_PORTAL_URL", raising=False)
    monkeypatch.delenv("RC_PORTAL_TOKEN", raising=False)
    env = tmp_path / "portal.env"
    env.write_text(f"# c\nRC_PORTAL_URL={live_url}\nRC_PORTAL_TOKEN='{TOKENS['sim'][1]}'\n")
    pc = PortalClient.from_env(env)
    assert pc.whoami()["name"] == "sim" and "rcp_" not in repr(pc)
    monkeypatch.setenv("RC_PORTAL_TOKEN", TOKENS["ian"][1])
    monkeypatch.setenv("RC_PORTAL_URL", live_url)
    assert PortalClient.from_env(tmp_path / "missing.env").whoami()["name"] == "ian"
    monkeypatch.delenv("RC_PORTAL_TOKEN")
    with pytest.raises(RuntimeError):
        PortalClient.from_env(tmp_path / "missing.env")


def test_lead_api_surface(pc, tmp_path):
    assert pc.health()["ok"]
    ds = pc.create_dataset("oracle-r0", "hf://team/oracle-r0", "oracle", round=0, episodes=10, frames=3000,
                           tasks=["cup_lift_v0"], view_mode="painted-gt", notes="smoke", dr="default")
    assert ds["id"] and ds["extra"] == {"dr": "default"}
    run = pc.create_run("smolvla", {"steps": 100}, status="running", dataset_ids=[ds["id"]], gpu="H100", lr=1e-4)
    assert run["id"] and run["params"] == {"steps": 100, "lr": 1e-4} and run["started_at"]
    run = pc.update_run(run["id"], status="done", checkpoint_uri="hf://team/ck", metrics={"loss": 0.2},
                        logs_tail="done", cost_usd=1.25, val_success=0.8)
    assert run["status"] == "done" and run["metrics"] == {"loss": 0.2, "val_success": 0.8} and run["cost_usd"] == 1.25
    res = pc.post_evals([{"checkpoint": "hf://team/ck", "suite": "clean", "task_id": "cup_lift_v0", "seeds": "0-19",
                          "success": 0.85, "n": 20, "mean_steps": 180.0, "latency_p50": 40.0, "latency_p95": 90.0,
                          "extra": {"a": 1}, "note": "x"}])
    assert res["count"] == 1 and res["id"] == res["ids"][0]
    ev = pc.list_evals(checkpoint="hf://team/ck")[0]
    assert ev["extra"] == {"a": 1, "note": "x"}
    rnd = pc.create_round(1, {"cup_lift_v0": 0.85}, human_labels=0, success_before={"cup_lift_v0": 0.5},
                          parent_run=run["id"], dataset_delta={"episodes": 50}, notes="r1", beta=0.5)
    assert rnd["id"] and rnd["parent_run_id"] == run["id"] and rnd["extra"] == {"beta": 0.5}
    fc = pc.create_forecast("hf://team/ck", 0.6, 0.45, 0.75, {"latency": 0.7}, registered=True, extra={"m": "v1"},
                            sim_clean=0.85)
    assert fc["id"] and fc["registered"] is True and fc["extra"] == {"m": "v1"} and fc["sim_clean"] == 0.85
    assert pc.set_actual_real(fc["id"], 0.5)["actual_real"] == 0.5
    doc = pc.push_doc("ghost-spec", "# GHOST\n\ntext\n")
    assert doc["id"] == "ghost-spec" and doc["version"] == 1
    p = tmp_path / "report.json"
    p.write_text('{"a": 1}')
    up = pc.upload(p)
    assert up["id"] and up["name"] == "report.json" and up["size"] == 8
    g = pc.set_gate("G0", "passed", evidence="/runs/1")
    assert g["id"] == "G0" and g["status"] == "passed"
    with pytest.raises(PortalError) as e:
        pc.set_gate("G0", "nope")
    assert e.value.status == 422
    s = pc.summary()
    assert s["best"]["clean"]["checkpoint"] == "hf://team/ck" and s["flywheel"]["human_labels"] == 0


def test_worker_runs_dummy_job(pc, tmp_path, capsys):
    job = pc.create_job("eval", {"checkpoint": "hf://x/y z", "suite": "clean"})
    script = tmp_path / "job.py"
    script.write_text("import json, os, sys\ns = json.load(open(sys.argv[1]))\nprint('evaluating', s['spec']['checkpoint'])\n"
                      "json.dump({'mean_success': 0.5}, open(os.environ['RC_JOB_RESULT_FILE'], 'w'))\n")
    cmd = f"{sys.executable} {script} {{spec_file}} && echo ckpt={{spec[checkpoint]}}"
    n = run_worker(pc, ["eval"], cmd, name="test-worker", once=True, heartbeat_s=0.2, workdir=str(tmp_path), echo=False)
    assert n == 1
    j = pc.get_job(job["id"])
    assert j["status"] == "done", j["log_tail"]
    assert j["result"]["mean_success"] == 0.5 and j["result"]["exit_code"] == 0
    assert "evaluating hf://x/y z" in j["log_tail"] and "ckpt=hf://x/y z" in j["log_tail"]
    assert j["worker"] == "test-worker"
    bad = pc.create_job("eval", {})
    run_worker(pc, ["eval"], "echo boom; exit 3", name="w", once=True, workdir=str(tmp_path), echo=False)
    j = pc.get_job(bad["id"])
    assert j["status"] == "failed" and j["result"]["exit_code"] == 3 and "boom" in j["log_tail"]
    assert run_worker(pc, ["eval"], "true", once=True, workdir=str(tmp_path), echo=False) == 0   # queue empty


def test_cli(pc, live_url, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RC_PORTAL_URL", live_url)
    monkeypatch.setenv("RC_PORTAL_TOKEN", TOKENS["ian"][1])
    rep = tmp_path / "practice.json"
    rep.write_text(json.dumps({"policy": "hf://team/ck2", "episodes": [
        {"task_id": "cup_lift_v0", "seed": s, "success": s % 2 == 0, "steps": 100 + s, "latency_ms": [30, 50]}
        for s in range(10)]}))
    assert cli_main(["post-eval", str(rep), "--suite", "practice"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["count"] == 1 and out["mean_success"] == 0.5
    ev = pc.list_evals(suite="practice")[0]
    assert ev["checkpoint"] == "hf://team/ck2" and ev["n"] == 10 and ev["seeds"] == "0-9" and ev["latency_p50"] == 40
    md = tmp_path / "plan.md"
    md.write_text("# Plan\n")
    assert cli_main(["push-doc", "plan", str(md)]) == 0
    assert cli_main(["gate", "G2", "at-risk", "--notes", "pi05 slow"]) == 0
    assert cli_main(["queue-job", "--kind", "train", "--spec", '{"backbone": "act"}']) == 0
    assert cli_main(["list", "jobs", "status=queued"]) == 0
    capsys.readouterr()
    assert cli_main(["health"]) == 0


def test_report_shapes():
    per_task = {"checkpoint": "c", "tasks": {"a": {"success_rate": 0.7, "n": 20}, "b": {"success_rate": 0.3, "n": 20}}}
    recs = evals_from_report(per_task, suite="clean")
    assert [(r["task_id"], r["success"], r["n"]) for r in recs] == [("a", 0.7, 20), ("b", 0.3, 20)]
    eps = [{"task": "a", "succeeded": True}, {"task": "a", "succeeded": False}]
    assert evals_from_report(eps, "ck")[0]["success"] == 0.5
    assert evals_from_report({"a": {"success": 1.0}}, "ck")[0]["success"] == 1.0
    with pytest.raises(ValueError):
        evals_from_report({"nothing": 1}, "ck")
