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
    pytest.importorskip("modal")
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
    pytest.importorskip("modal")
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
