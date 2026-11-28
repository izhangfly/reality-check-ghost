import json
from types import SimpleNamespace

import pytest

pytest.importorskip("modal")
from tools import modal_eval_vla as bench


def saved(root, run_id, step):
    path = root / run_id / "checkpoints" / step / "pretrained_model"
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}")
    return path


def test_exact_and_latest_checkpoint(tmp_path):
    older = saved(tmp_path, "b2__01", "003000")
    first = saved(tmp_path, "b2__02", "001000")
    latest = saved(tmp_path, "b2__02", "010000")
    assert bench.find_checkpoint("b2", "", tmp_path) == latest
    assert bench.find_checkpoint("b2", "1000", tmp_path) == first
    assert bench.find_checkpoint("b2__01", "3000", tmp_path) == older
    with pytest.raises(FileNotFoundError, match="3000"):
        bench.find_checkpoint("b2", "3000", tmp_path)


@pytest.mark.parametrize("failure", ["worker", "stream", "short", "mismatched"])
def test_main_writes_all_attempts_before_failing(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(bench, "pin_checkpoint", SimpleNamespace(remote=lambda *a: "/pinned"))
    def responses(jobs, *, order_outputs, return_exceptions):
        assert order_outputs and return_exceptions
        for i, job in enumerate(jobs):
            assert job["checkpoint"] == "/pinned"
            if i == 1:
                if failure == "worker":
                    yield RuntimeError("worker lost")
                    continue
                if failure == "stream":
                    raise RuntimeError("channel lost")
                if failure == "short":
                    return
                job = dict(job, checkpoint="/wrong")
            yield dict(job, success=True, points=80, goals_met=1, goals=1, steps=26, protective_stop="", infer_s=.3)
    monkeypatch.setattr(bench, "episode", SimpleNamespace(map=responses))
    out = tmp_path / "report.json"
    with pytest.raises(RuntimeError, match="incomplete"):
        bench.main("b2", seeds="9000-9000", out=str(out))
    report = json.loads(out.read_text())
    assert report["checkpoint"] == "/pinned"
    assert len(report["rows"]) == 10
    assert report["rows"][1]["task"] == "bolt_and_nut_to_fixture"
    assert report["rows"][1]["error"]
    assert report["summary"]["public"] == {"n": 2, "completed": 1, "errors": 1, "success": 1, "mean_points": None}


def test_warm_worker_reloads_only_for_a_new_checkpoint(tmp_path, monkeypatch):
    from lerobot.policies import factory
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from rc.sim import tabletop_env
    from tools import fastener_pack

    paths = [str(saved(tmp_path, "b2__02", step)) for step in ("001000", "003000")]
    loaded = []
    config = SimpleNamespace(input_features={"observation.images.wrist": SimpleNamespace(shape=(3, 288, 512))})

    def load(path):
        loaded.append(path)
        return SimpleNamespace(eval=lambda: SimpleNamespace(config=config))
    monkeypatch.setattr(SmolVLAPolicy, "from_pretrained", load)
    monkeypatch.setattr(factory, "make_pre_post_processors", lambda *a, **kw: (None, None))
    monkeypatch.setattr(tabletop_env, "TabletopCell", lambda **kw: object())
    monkeypatch.setattr(fastener_pack, "register_pack", lambda p: None)
    bench.load_context.cache_clear()
    try:
        assert bench.load_context(paths[0]) is bench.load_context(paths[0])
        assert bench.load_context(paths[1]) is bench.load_context(paths[1])
        assert loaded == paths
    finally:
        bench.load_context.cache_clear()


def test_complete_run_keeps_benchmark_score(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "pin_checkpoint", SimpleNamespace(remote=lambda *a: "/pinned"))
    def responses(jobs, **kwargs):
        for job in jobs:
            yield dict(job, success=True, points=75, goals_met=1, goals=1, steps=200, protective_stop="", infer_s=0.1)
    monkeypatch.setattr(bench, "episode", SimpleNamespace(map=responses))
    out = tmp_path / "report.json"
    bench.main("b2", seeds="9000-9000", out=str(out))
    report = json.loads(out.read_text())
    assert report["complete"] is True
    assert report["summary"]["standin"] == {"n": 8, "completed": 8, "errors": 0, "success": 8, "mean_points": 75}
