"""tools/tune_teacher.py: sets are disjoint and avoid reserved seeds, CMA improves a toy problem, the space
round-trips, the paired bootstrap is centred on the true diff. No engine needed."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import tune_teacher as tt  # noqa: E402


def test_sets_disjoint_and_reserved_seeds():
    s = tt.build_sets("configs/fastener_tasks_v3", "tune-v1", 8, 4, 4, 12, 16, ["truth", "noisy:1.0"])
    assert not set(s["held_tasks"]) & set(s["tune_tasks"])
    seeds = {k: {e[1] for e in s[k]} for k in ("tune", "select", "confirm")}
    assert not seeds["tune"] & seeds["select"] and not seeds["tune"] & seeds["confirm"]
    assert not seeds["select"] & seeds["confirm"]
    for k in seeds:
        assert not seeds[k] & tt.JUDGE_SEEDS
    assert not (seeds["tune"] | seeds["select"]) & tt.BASELINE_SEEDS
    conf_tasks = {e[0] for e in s["confirm"]}
    assert not conf_tasks & set(s["tune_tasks"])
    assert set(tt.PUBLIC) <= {e[0] for e in s["tune"]}


def test_space_roundtrip_and_defaults():
    d = tt.teacher_defaults()
    sp = tt.Space([n for n in tt.SPACE if n in d], d)     # main has no safety-governor fields (flange_vmax)
    assert sp.decode(sp.encode({})) == {}            # the default config decodes to no overrides
    cfg = sp.decode(np.full(sp.n, 0.5))
    assert all(isinstance(cfg[k], int) for k in cfg if tt.SPACE[k][2] == "i")


def test_cma_sphere():
    es = tt.CMA(np.full(5, 0.9), 0.3, seed=1)
    for _ in range(60):
        xs = es.ask()
        es.tell(xs, [float(np.sum((x - 0.2) ** 2)) for x in xs])
    assert np.allclose(es.mean, 0.2, atol=0.05)
    es2 = tt.CMA.from_json(es.to_json())
    assert np.allclose(es2.ask()[0], es.ask()[0])


def test_paired_bootstrap():
    rng = np.random.default_rng(0)
    a, b = [], []
    for i in range(200):
        task = tt.PUBLIC[0] if i < 50 else "cov_x"
        base = rng.normal(50, 20)
        a.append({"task": task, "seed": i, "state": "truth", "points": base})
        b.append({"task": task, "seed": i, "state": "truth", "points": base + 3 + rng.normal(0, 2)})
    pb = tt.paired_bootstrap(a, b, n_boot=2000)
    assert pb["ci"][0] > 0 and 2.0 < pb["diff"] < 4.0
    assert pb["n_public"] == 50 and pb["n_standin"] == 150
