import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def _probe_episode(task, seed, profile, pack):
    """Use the vendored threshold and state-head loader paths without a GPU or TorchScript weights."""
    from tools import statehead_ab

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "submission" / "teacher" / "ghost" / "perception"))
    parameter = SimpleNamespace(dtype="torch.float32")
    model = SimpleNamespace(parameters=lambda: iter([parameter]))
    model.eval = lambda: model

    def half():
        parameter.dtype = "torch.float16"
        return model

    model.half = half
    sys.modules["torch"] = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, get_device_name=lambda: "CPU fixture for RTX"),
        device=lambda name: SimpleNamespace(type=name),
        jit=SimpleNamespace(load=lambda *args, **kwargs: model),
        backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
                                 cudnn=SimpleNamespace(allow_tf32=True, benchmark=True, deterministic=False)),
    )
    sys.modules["ultralytics"] = SimpleNamespace(YOLO=lambda *args, **kwargs: SimpleNamespace(names={}), settings={})
    from vlm_local.classical import detector, statehead

    detector._configure_ultralytics_offline = lambda: None
    assert detector.get_detector() is not None
    absent = statehead_ab._effective_settings(detector)
    assert absent["statehead_half"] is None and absent["statehead_dtype"] is None
    assert statehead.get() is not None
    return {"effective": statehead_ab._effective_settings(detector), "sentinel": os.getenv("RC_AB_TEST_SENTINEL")}


def _failed_episode(*_):
    raise SystemExit("failed setup")


@pytest.fixture
def ab(monkeypatch, tmp_path):
    pytest.importorskip("modal")
    monkeypatch.setenv("RC_ENGINE", str(tmp_path))
    monkeypatch.setenv("RC_WEIGHTS_DIR", str(tmp_path))
    from tools import statehead_ab

    return statehead_ab


def test_arms_run_in_fresh_processes_in_both_orders(ab, monkeypatch, tmp_path):
    model = tmp_path / "statehead.ts"
    model.touch()
    monkeypatch.setenv("RC_STATEHEAD_PATH", str(model))
    monkeypatch.setenv("RC_DETECTOR_PATH", str(model))
    monkeypatch.setenv("RC_AB_TEST_SENTINEL", "inherited")
    monkeypatch.setenv("MODAL_TASK_ID", "test-container")
    arms = ab.parse_arms("base=RC_FP32_STRICT=0,RC_STATEHEAD_CLS_MIN=0.7;strict=RC_FP32_STRICT=1,"
                         "RC_STATEHEAD_CLS_MIN=0.95,RC_AB_TEST_SENTINEL=test")
    worker_pids = set()
    for seed, expected_order in [(0, ["base", "strict"]), (1, ["strict", "base"])]:
        rows = ab._run_item(("task", seed, "public", "pack", {"arm": "wrong", "pack_dir": "wrong", "rep": 2}, arms),
                            _probe_episode)
        assert [row["arm"] for row in rows] == expected_order
        assert all(row["task"] == "task" and row["seed"] == seed and row["pack_dir"] == "pack" and row["rep"] == 2
                   for row in rows)
        assert {row["container_id"] for row in rows} == {"test-container"}
        assert len({row["pair_id"] for row in rows}) == 1
        assert len({row["worker_pid"] for row in rows}) == 2
        worker_pids.update(row["worker_pid"] for row in rows)
        by_arm = {row["arm"]: row for row in rows}
        assert by_arm["base"]["effective"]["statehead_half"] is True
        assert by_arm["base"]["effective"]["statehead_dtype"] == "torch.float16"
        assert by_arm["base"]["effective"]["cls_min"] == 0.7
        assert by_arm["base"]["effective"]["matmul_tf32"] is True
        assert by_arm["base"]["effective"]["cudnn_deterministic"] is False
        assert by_arm["base"]["sentinel"] is None
        assert by_arm["strict"]["effective"]["statehead_half"] is False
        assert by_arm["strict"]["effective"]["statehead_dtype"] == "torch.float32"
        assert by_arm["strict"]["effective"]["cls_min"] == 0.95
        assert by_arm["strict"]["effective"]["matmul_tf32"] is False
        assert by_arm["strict"]["effective"]["cudnn_deterministic"] is True
        assert by_arm["strict"]["sentinel"] == "test"
        assert {row["effective"]["gpu_name"] for row in rows} == {"CPU fixture for RTX"}
    assert os.getpid() not in worker_pids
    assert os.environ["RC_AB_TEST_SENTINEL"] == "inherited"


def test_worker_errors_retain_identity_and_rerun_the_pair(ab):
    arms = ab.parse_arms(ab.DEFAULT_ARMS)
    assert arms == [("base", {"RC_STATEHEAD": "0"}), ("sh", {"RC_STATEHEAD": "1"})]
    item = ("task", 0, "eval", "pack", {"rep": 3}, arms)
    rows = ab._run_item(item, _failed_episode)
    assert len(rows) == 2
    assert all(row["pack_dir"] == "pack" and row["rep"] == 3 for row in rows)
    assert all("failed setup" in row["error"] for row in rows)
    assert ab._resume([item], rows) == ([item], [])

    complete = [{key: value for key, value in row.items() if key != "error"} for row in rows]
    assert ab._resume([item], complete[:1]) == ([item], [])
    assert ab._resume([item], complete) == ([], complete)
    complete[0]["arm_env"] = {"RC_STATEHEAD": "1"}
    assert ab._resume([item], complete) == ([item], [])


def _rows(ab, item, *, host="gpu-container"):
    task, seed, profile, pack, extra, arms = item
    return [dict(task=task, seed=seed, profile=profile, profile_played=profile, pack_dir=pack, rep=extra["rep"],
                 arm=name, arm_env=env, worker_pid=100 + i, pair_id="same-pair", container_id=host)
            for i, (name, env) in enumerate(arms)]


def test_resume_rejects_legacy_duplicate_or_mixed_workers(ab):
    item = ("task", 0, "eval", "pack", {"rep": 3}, ab.parse_arms(ab.DEFAULT_ARMS))
    rows = _rows(ab, item)
    assert ab._resume([item], rows) == ([], rows)
    assert ab._resume([item], rows + rows[:1]) == ([item], [])
    for field in ("container_id", "pair_id", "worker_pid"):
        mixed = [rows[0], {**rows[1], field: rows[0][field] if field == "worker_pid" else "different-run"}]
        assert ab._resume([item], mixed) == ([item], [])
    old = [{k: v for k, v in row.items() if k != "pair_id"} for row in rows]
    assert ab._resume([item], old) == ([item], [])


def test_entrypoint_fails_incomplete_and_resumes_exact_arms(ab, monkeypatch, tmp_path):
    arms = ab.parse_arms(ab.DEFAULT_ARMS)
    items = [("task", 0, "eval", pack, {"rep": rep}, arms) for pack, rep in [("p", 2), ("p", 3), ("q", 2)]]
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps([item[:5] for item in items]))
    out = tmp_path / "ab.json"
    partial = tmp_path / "ab.partial.json"
    good, mixed, failed = [_rows(ab, item) for item in items]
    mixed[1]["container_id"] = "other-container"
    failed[0]["error"] = "worker died"
    monkeypatch.setattr(ab, "_iter_batches", lambda fn, chunks: iter([good, mixed, failed[:1], RuntimeError("lost")]))
    with pytest.raises(SystemExit, match="Resume with --skip"):
        ab.main(plan=str(plan), out=str(out))
    assert not out.exists()
    report = json.loads(partial.read_text())
    assert report["complete"] is False
    assert report["collection"] == {
        "expected": 6, "received": 5, "missing": [["task", 0, "eval", "q", 2, "sh"]], "unexpected": [],
        "invalid_pairs": [["task", 0, "eval", "p", 3], ["task", 0, "eval", "q", 2]],
        "failed_rows": [{"key": ["task", 0, "eval", "q", 2, "base"], "error": "worker died"}],
        "container_errors": ["RuntimeError('lost')"],
    }

    def retry(fn, chunks):
        todo = [item for chunk in chunks for item in chunk]
        assert sorted((item[3], item[4]["rep"]) for item in todo) == [("p", 3), ("q", 2)]
        yield from (_rows(ab, item) for item in todo)

    monkeypatch.setattr(ab, "_iter_batches", retry)
    ab.main(plan=str(plan), out=str(out), skip=str(out))
    report = json.loads(out.read_text())
    assert report["complete"] is True and len(report["episodes"]) == 6
    assert not partial.exists()
