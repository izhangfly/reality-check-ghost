import json
import threading

import pytest

import tools.modal_job as modal_job


def _store(tmp_path):
    store = tmp_path / "store"
    data = store / "det" / "real_test"
    data.mkdir(parents=True)
    (data / "data.yaml").write_text("path: .\ntrain: train\nval: val\n")
    (data / "classes.json").write_text("[]")
    init = store / "weights" / "init_test" / "perception"
    init.mkdir(parents=True)
    (init / "detector.pt").write_bytes(b"weights")
    return store


def _fake_modal(tmp_path):
    exe = tmp_path / "modal"
    exe.write_text("""#!/usr/bin/env python3
import json, pathlib, sys
out = pathlib.Path(sys.argv[sys.argv.index('--out') + 1])
(out / 'train_info.json').write_text(json.dumps({'seconds': 1, 'last_metrics': {}}))
""")
    exe.chmod(0o755)
    return exe


def _spec(out):
    return {"trainer": "detector", "data": "real_test", "init": "init_test", "out": out, "epochs": 1}


def test_detector_output_claim_and_result(tmp_path, monkeypatch, capsys):
    store = _store(tmp_path)
    monkeypatch.setattr(modal_job, "MODAL", str(_fake_modal(tmp_path)))
    res = modal_job.detector(_spec("out_test"), store, tmp_path / "result.json", "job7-key", 7)
    assert res["trainer"] == "detector" and res["job_id"] == 7 and res["modal_run_key"] == "job7-key"
    assert not (store / "weights" / "out_test" / modal_job.LOCK_NAME).exists()
    assert (store / "weights" / "out_test" / "train_info.json").is_file()
    assert "--remote-run-key job7-key" in capsys.readouterr().out


def test_parallel_detector_claims_same_output_once(tmp_path, monkeypatch):
    store = _store(tmp_path)
    monkeypatch.setattr(modal_job, "MODAL", str(_fake_modal(tmp_path)))
    barrier = threading.Barrier(2)
    outcomes = []

    def call(i):
        barrier.wait()
        try:
            outcomes.append(("ok", modal_job.detector(_spec("same_out"), store, tmp_path / f"result{i}.json",
                                                       f"run-{i}", 10 + i)))
        except SystemExit as exc:
            outcomes.append(("exit", exc.code))

    threads = [threading.Thread(target=call, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(x[0] for x in outcomes) == ["exit", "ok"]
    assert ("exit", 2) in outcomes
    assert (store / "weights" / "same_out" / "train_info.json").is_file()


def test_detector_existing_output_rejected(tmp_path):
    store = _store(tmp_path)
    (store / "weights" / "taken").mkdir(parents=True)
    with pytest.raises(SystemExit) as exc:
        modal_job.detector(_spec("taken"), store, tmp_path / "result.json", "run", 1)
    assert exc.value.code == 2
    assert "already exists" in json.loads((tmp_path / "result.json").read_text())["error"]
