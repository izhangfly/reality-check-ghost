from rc.common.types import DRConfig
from rc.robust import battery
from rc.robust.forecast import choose, forecast_checkpoint, wilson


def test_axes_change_config():
    for name in battery.AXES:
        cfg = battery.one_axis(name, 1.0, seed=3)
        assert cfg != battery.clean(3), name


def test_reality_sample_deterministic_and_bounded():
    a, b = battery.reality_sample(7), battery.reality_sample(7)
    assert a == b
    assert 60 <= a.jpeg_quality <= 90 and 0 <= a.action_latency_steps <= 2 and 0.5 <= a.gripper_speed <= 1.0


def test_wilson():
    m, lo, hi = wilson(8, 10)
    assert abs(m - 0.8) < 1e-9 and lo < 0.8 < hi and 0 <= lo and hi <= 1
    assert wilson(0, 0) == (0.0, 0.0, 1.0)


def test_forecast_with_fake_evaluator():
    def ev(weights, tasks, seeds, dr_fn):
        out = []
        for t in tasks:
            for s in seeds:
                dr = dr_fn(s)
                ok = (s % 10) < (9 if dr == battery.clean(s) else 6)
                out.append({"task_id": t, "seed": s, "success": ok})
        return out
    f = forecast_checkpoint(ev, "w1", ["cup_lift_v0"], list(range(20)), axes=["latency", "gripper"])
    assert f["clean"]["mean"] > f["forecast_real"]["mean"]
    assert f["forecast_real"]["lo80"] <= f["forecast_real"]["mean"] <= f["forecast_real"]["hi80"]
    g = dict(f, weights="w2", forecast_real=dict(f["forecast_real"], lo80=0.99))
    assert choose([f, g])["weights"] == "w2"


def test_recap_frames_tag_progress_good_and_stalls_bad():
    import numpy as np
    from rc.common.types import JointDelta
    from rc.flywheel.round import recap_frames
    fr = []
    stages = [0] * 10 + [1] * 5 + [1] * 60          # progress at step 10, then a long stall
    for i, s in enumerate(stages):
        fr.append({"stage": s, "_q": np.zeros(6, np.float32), "_exec": JointDelta((0.01,) * 6, 1.0),
                   "images": {}, "state": np.zeros(20), "action": np.zeros(7), "action_delta": np.zeros(7), "task": "t"})
    fr[-1]["_success"] = False
    out = recap_frames(fr, lookahead=40)
    assert out[0]["quality"] == "good" and out[-1]["quality"] == "bad"
    assert np.allclose(out[0]["action"][:6], 0.01)
