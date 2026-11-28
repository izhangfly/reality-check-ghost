"""Per-call deadline of the judge-time teacher wrapper (#92): a slow call answers a hold within the deadline and its
action goes out on the next call; fast calls return exactly what the inline path returns."""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission" / "teacher"))

import policy.teacher as T  # noqa: E402


class _Fake(T.TeacherPolicy):
    """_act replaced by a scripted one: action value = step / 1000, gripper 0.3; sleeps `slow[step]` seconds."""

    def __init__(self, slow=None):
        super().__init__()
        self.slow = slow or {}
        self.calls = []

    def _act(self, obs):
        step = obs.get("step", 0)
        self.calls.append((obs.get("episode_id"), step))
        time.sleep(self.slow.get(step, 0.0))
        a = self._wire([step / 1000.0] * 6, 0.3)
        self._last = ((obs.get("episode_id"), step), a)
        return a


def _req(ep, step):
    return {"episode_id": ep, "step": step}


def test_fast_calls_match_inline(monkeypatch):
    monkeypatch.setattr(T, "CALL_DEADLINE_S", 0.5)
    pol = _Fake()
    out = [pol.act(_req("e", s)) for s in range(20)]
    monkeypatch.setattr(T, "CALL_DEADLINE_S", 0.0)
    ref = _Fake()
    inline = [ref.act(_req("e", s)) for s in range(20)]
    assert out == inline and pol.overruns == 0 and pol.late == 0


def test_slow_call_holds_then_delivers(monkeypatch):
    monkeypatch.setattr(T, "CALL_DEADLINE_S", 0.2)
    pol = _Fake(slow={3: 0.5})
    for s in range(3):
        pol.act(_req("e", s))
    t0 = time.perf_counter()
    a3 = pol.act(_req("e", 3))
    assert time.perf_counter() - t0 < 0.35
    assert a3["values"] == [0.0] * 6 and a3["gripper"] == 0.3        # hold, the gripper as last sent
    a4 = pol.act(_req("e", 4))                                         # still busy: hold again (bounded)
    assert a4["values"] == [0.0] * 6
    time.sleep(0.2)
    a5 = pol.act(_req("e", 5))                                         # step 3's action goes out now
    assert abs(a5["values"][0] - 0.003) < 1e-9
    a6 = pol.act(_req("e", 6))                                         # back in step
    assert abs(a6["values"][0] - 0.006) < 1e-9
    assert pol.overruns == 2 and pol.late == 1
    assert ("e", 4) not in pol.calls and ("e", 5) not in pol.calls     # held steps are not recomputed


def test_memoised_repeat_and_new_episode_drops_stale(monkeypatch):
    monkeypatch.setattr(T, "CALL_DEADLINE_S", 0.2)
    pol = _Fake(slow={7: 0.3})
    a = pol.act(_req("e", 1))
    assert pol.act(_req("e", 1)) == a and pol.calls.count(("e", 1)) == 1
    h = pol.act(_req("e", 7))
    assert h["values"] == [0.0] * 6
    time.sleep(0.2)
    b = pol.act(_req("f", 0))                                          # new episode: step 7's action is dropped
    assert abs(b["values"][0] - 0.0) < 1e-9 and ("f", 0) in pol.calls
    assert pol.act(_req("f", 0))["gripper"] == 0.3


def test_hold_at_new_episode_opens_gripper(monkeypatch):
    monkeypatch.setattr(T, "CALL_DEADLINE_S", 0.1)
    pol = _Fake(slow={0: 0.3})
    pol.act(_req("e", 5))
    h = pol.act(_req("f", 0))
    assert h["values"] == [0.0] * 6 and h["gripper"] == 1.0


def test_worker_exception_answers_hold(monkeypatch):
    monkeypatch.setattr(T, "CALL_DEADLINE_S", 0.2)

    class _Boom(_Fake):
        def _act(self, obs):
            raise RuntimeError("boom")

    pol = _Boom()
    a = pol.act(_req("e", 0))
    assert a["values"] == [0.0] * 6 and pol.errors == 1
    a = pol.act(_req("e", 1))
    assert a["values"] == [0.0] * 6 and pol.errors == 2
