"""Overnight runner logic, with the heavy steps mocked: resume after a crash, promotion rule, STOP file, deadline."""
import json
import time

import pytest

from rc.flywheel import overnight as ov


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("RC_STORE", str(tmp_path))
    monkeypatch.setenv("RC_LOGS", str(tmp_path / "logs"))
    calls, scores = [], iter([(2, 4), (1, 4), (3, 4), (4, 4), (4, 4), (4, 4)])

    def fake_eval(self, weights, tag):
        k, n = next(scores)
        m, lo, hi = ov.wilson(k, n)
        return {"k": k, "n": n, "mean": m, "lo80": lo, "hi80": hi, "per_task": {"t": {"k": k, "n": n}}}

    monkeypatch.setattr(ov.Run, "eval_weights", fake_eval)
    monkeypatch.setattr(ov.Run, "_report", lambda self, st: None)
    for step in ("data", "round", "merge"):
        monkeypatch.setattr(ov.Run, f"step_{step}", lambda self, st, c, s=step: calls.append((c, s)))

    def fake_train(self, st, c):
        calls.append((c, "train"))
        st["challenger"] = {"weights": str(self.dir / f"weights_c{c}"), "cycle": c}
    monkeypatch.setattr(ov.Run, "step_train", fake_train)
    cfg = {"name": "t", "tasks": ["t"], "champion": str(tmp_path / "w0"), "max_cycles": 3, "min_free_gb": 0,
           "min_free_system_gb": 0}
    (tmp_path / "w0").mkdir()
    return ov.Run(cfg), calls


def test_cycles_promote_only_on_a_better_lower_bound(run):
    r, calls = run
    assert r.run(resume=False) == 0
    st = json.loads(r.state_path.read_text())
    # champion 2/4; c1 1/4 kept, c2 3/4 promoted, c3 4/4 promoted
    assert [h["promoted"] for h in st["history"]] == [False, True, True]
    assert st["champion"]["cycle"] == 3 and st["champion"]["eval"]["k"] == 4
    assert (r.dir / "champion").is_symlink()


def test_resume_after_a_crash_skips_finished_steps(run, monkeypatch):
    r, calls = run
    boom = {"armed": True}
    orig = ov.Run.step_eval

    def flaky_eval(self, st, c):
        if c == 2 and boom["armed"]:
            boom["armed"] = False
            raise RuntimeError("simulated OOM")
        return orig(self, st, c)
    monkeypatch.setattr(ov.Run, "step_eval", flaky_eval)
    with pytest.raises(RuntimeError):
        r.run(resume=False)
    before = list(calls)
    assert r.run(resume=True) == 0
    resumed = calls[len(before):]
    assert resumed[0] == (3, "data")            # cycle 2 resumed at eval: no data/round/merge/train redone
    assert (2, "train") not in resumed


def test_stop_file_and_deadline(run, monkeypatch):
    r, calls = run
    (r.dir / "STOP").touch()
    assert r.run(resume=False) == 0 and calls == []
    (r.dir / "STOP").unlink()
    r.cfg["deadline"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - 60))
    st = r.load(resume=True)
    assert r.stop_reason(st).startswith("deadline")
