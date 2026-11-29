import json
import subprocess
import sys
from pathlib import Path

import pytest

from tools.eval_fast import diff_runs

ROOT = Path(__file__).resolve().parents[1]


def row(seed=7, **fields):
    return {"task": "bolt_to_tray", "seed": seed, "nudge": False, "steps": 120,
            "success": True, "points": 100.0, **fields}


def compare_cli(tmp_path, a, b):
    paths = [tmp_path / "a.json", tmp_path / "b.json"]
    for path, rows in zip(paths, (a, b)):
        path.write_text(json.dumps(rows))
    return subprocess.run([sys.executable, str(ROOT / "tools/eval_fast.py"), *map(str, paths)],
                          capture_output=True, text=True)


def test_four_arms_profiles_and_packs_survive_reordering():
    rows = [row(arm=arm, profile=profile, pack=pack, points=float(i))
            for i, arm in enumerate(("base", "a", "b", "c"))
            for profile in ("public", "wide") for pack in ("one", "two")]
    assert diff_runs(rows, rows[::-1])["identical"] == len(rows)
    missing = diff_runs(rows, rows[1:])
    assert (missing["n_a"], missing["n_b"], missing["only_a"]) == (16, 15, 1)
    changed = diff_runs(rows, [dict(rows[0], points=0.5), *rows[1:]])
    assert changed["diffs_not_timing"] == 1


def test_factor_replica_and_played_profile():
    rows = [row(pack_dir="fixture", factor=f) for f in ("public", "gate")]
    assert diff_runs(rows, rows[::-1])["identical"] == 2
    assert diff_runs([row(profile="wide", profile_played="eval")],
                     [row(profile="wide", profile_played="public")])["diffs_not_timing"] == 1


def test_pre_profile_rows_still_compare():
    assert diff_runs([row()], [row(arm="", profile="public")])["identical"] == 1


@pytest.mark.parametrize("a,b", [([row(), row()], [row()]), ([row(), row()], [row(), row()]),
                                   ([], []), ({"complete": False, "episodes": [row()]}, [row()])])
def test_ambiguous_or_incomplete_inputs_fail_cli(tmp_path, a, b):
    assert compare_cli(tmp_path, a, b).returncode != 0


def mock_collector(monkeypatch, packed, outputs):
    modal = pytest.importorskip("modal")
    monkeypatch.setattr(modal, "is_local", lambda: False)
    if packed:
        from tools import modal_eval_packed as m
        stats = dict(n=1, steps=120, busy_s=1, cold=True, host="local", cpu_model="test", gpu_name="test",
                     gpu_util_mean=0, cpu_cores_mean=1, cpu_reserved=1, container_up_s=1)
        results = [r if isinstance(r, Exception) else {"rows": [r], "stats": stats} for r in outputs]
        monkeypatch.setattr(m.batch, "map", lambda *a, **kw: iter(results))
    else:
        from tools import modal_eval as m
        monkeypatch.setattr(m.episode, "map", lambda *a, **kw: iter(outputs))
    return m.main


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("outputs", [[row(), RuntimeError("lost worker")], [row(), row()],
                                     [row(), row(8, error="engine init failed", success=False, points=0)]])
def test_incomplete_collection_replaces_stale_score_with_diagnostics(tmp_path, monkeypatch, packed, outputs):
    path = tmp_path / "result.json"
    path.write_text(json.dumps({"summary": {"stale": 1}}))
    main = mock_collector(monkeypatch, packed, outputs)
    with pytest.raises(SystemExit) as failure:
        main(tasks="bolt_to_tray", seeds="7,8", out=str(path))
    assert failure.value.code
    report = json.loads(path.read_text())
    assert report["complete"] is False and report.get("summary") is None
    assert len(report["episodes"]) == sum(isinstance(r, dict) for r in outputs)
    if isinstance(outputs[1], RuntimeError):
        assert "lost worker" in str(report["collection"])
        assert "8" in str(report["collection"]["missing"])


@pytest.mark.parametrize("packed", [False, True])
def test_complete_collection_keeps_scored_failures(tmp_path, monkeypatch, packed):
    path = tmp_path / "result.json"
    main = mock_collector(monkeypatch, packed, [row(8, success=False, points=0, end_reason="step_limit"), row()])
    main(tasks="bolt_to_tray", seeds="7,8", out=str(path))
    summary = json.loads(path.read_text())["summary"]["bolt_to_tray"]
    assert (summary["success"], summary["n"], summary["mean_points"]) == (1, 2, 50.0)


def test_result_stream_failure_keeps_returned_rows(tmp_path, monkeypatch):
    modal = pytest.importorskip("modal")
    monkeypatch.setattr(modal, "is_local", lambda: False)
    from tools import modal_eval as m

    def interrupted(*args, **kwargs):
        yield row()
        raise RuntimeError("stream lost")

    monkeypatch.setattr(m.episode, "map", interrupted)
    path = tmp_path / "interrupted.json"
    with pytest.raises(SystemExit):
        m.main(tasks="bolt_to_tray", seeds="7,8", out=str(path))
    report = json.loads(path.read_text())
    assert report["episodes"][0]["seed"] == 7 and "stream lost" in str(report["collection"])


def test_timing_marker_cannot_excuse_a_different_scene():
    done = row(profile="wide", profile_played="eval", events=["orient search stopped"])
    assert diff_runs([done], [dict(done, profile_played="public")])["diffs_not_timing"] == 1


def test_worker_error_cannot_certify_a_replay(tmp_path):
    failed = row(success=False, error="worker timed out", points=0)
    assert compare_cli(tmp_path, [failed], [failed]).returncode != 0


@pytest.mark.parametrize("drop_arm", [False, True])
def test_release_sweep_checks_each_arm_at_each_profile(tmp_path, monkeypatch, drop_arm):
    pytest.importorskip("modal")
    from tools import sweep_packed as m

    jobs = tmp_path / "plan.json"
    jobs.write_text(json.dumps([["", p, "bolt_to_tray", 7] for p in ["public", "wide"]]))
    rows = [row(pack="", profile=p, arm=a) for p in ("public", "wide") for a in ("base", "change")]
    if drop_arm:
        rows[-1] = rows[0]
    monkeypatch.setattr(m.batch, "map", lambda *a, **kw: iter([{"rows": rows}]))
    path = tmp_path / "sweep.json"
    if drop_arm:
        with pytest.raises(SystemExit):
            m.main(jobs_file=str(jobs), arms="base:;change:enable=1", out=str(path))
        diag = json.loads(path.read_text())["collection"]
        assert len(diag["missing"]) == len(diag["unexpected"]) == 1
    else:
        m.main(jobs_file=str(jobs), arms="base:;change:enable=1", out=str(path))
        assert len(json.loads(path.read_text())["episodes"]) == 4


@pytest.mark.parametrize("used,want,expected", [(0, 1, 1), (243, 200, 1), (200, 200, 29), (244, 8, None)])
def test_requested_modal_capacity(monkeypatch, used, want, expected):
    modal = pytest.importorskip("modal")
    monkeypatch.setattr(modal, "is_local", lambda: False)
    from tools import modal_eval as m

    monkeypatch.setattr(m.modal, "is_local", lambda: True)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
        [], 0, stdout=json.dumps([{"state": "ephemeral", "tasks": used}, {"state": "stopped", "tasks": 8}])))
    if expected is None:
        with pytest.raises(SystemExit):
            m.fit_containers(want)
    else:
        assert m.fit_containers(want) == expected


@pytest.mark.parametrize("name", ["modal_eval", "modal_eval_packed", "sweep_packed"])
def test_release_image_carries_checkout_engine_marker(tmp_path, monkeypatch, name):
    import runpy
    modal = pytest.importorskip("modal")
    from tools.eval_timing import require_engine
    local = tmp_path / "local" / "engine"
    mounted = tmp_path / "remote" / "engine"
    local.mkdir(parents=True)
    mounted.mkdir(parents=True)
    sha = "b19c5a6" + "0" * 33
    (local.parent / "PUBLISHED_FROM").write_text(sha)
    monkeypatch.setenv("RC_ENGINE", str(local))
    monkeypatch.delenv("RC_ENGINE_PUBLISHED_FROM", raising=False)
    monkeypatch.setattr(modal, "is_local", lambda: False)
    captured = {}
    original = modal.Image.env

    def capture(image, values, **kwargs):
        captured.update(values)
        return original(image, values, **kwargs)

    monkeypatch.setattr(modal.Image, "env", capture)
    runpy.run_path(str(ROOT / "tools" / f"{name}.py"))
    monkeypatch.setenv("RC_ENGINE_PUBLISHED_FROM", captured["RC_ENGINE_PUBLISHED_FROM"])
    assert require_engine(str(mounted)) == sha


def test_requested_eval_profile_reaches_packed_scorer(tmp_path, monkeypatch):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps([["bolt_to_tray", 7, False, "", "wide", "base"]]))
    path = tmp_path / "score.json"
    for actual in ("public", "eval"):
        main = mock_collector(monkeypatch, True, [row(arm="base", profile="wide", profile_played=actual)])
        if actual == "public":
            with pytest.raises(SystemExit):
                main(plan=str(plan), out=str(path))
            assert json.loads(path.read_text())["collection"]["profile_mismatches"][0]["played"] == "public"
        else:
            main(plan=str(plan), out=str(path))
            assert json.loads(path.read_text())["summary"]["bolt_to_tray"]["success"] == 1
