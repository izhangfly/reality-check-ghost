"""Toy check: a biased base controller misses a 1-D target; the residual head learns to fix it."""
import numpy as np

from rc.train.residual import Replay, ResidualConfig, ResidualHead


def _episode(head, rng, learn_buf=None, explore=True, bias=0.02, steps=40):
    x, target = 0.0, rng.uniform(0.3, 0.5)
    obs_dim = 4
    for t in range(steps):
        base = np.clip(target - x, -0.05, 0.05) + bias          # base policy overshoots by `bias`
        o = np.array([x, target, target - x, base], np.float32)
        r_norm = head.explore(o) if explore else head.act(o, seed=t) / head.scale()
        a = base + r_norm[0] * head.cfg.joint_scale
        x2 = x + a
        err = abs(target - x2)
        rew = -err * 10 + (1.0 if err < 0.005 else 0.0)
        o2 = np.array([x2, target, target - x2, np.clip(target - x2, -0.05, 0.05) + bias], np.float32)
        if learn_buf is not None:
            learn_buf.add(o, r_norm.astype(np.float32), rew, o2, 0.0)
        x = x2
    return abs(target - x)


def test_residual_learns_to_cancel_bias():
    cfg = ResidualConfig(obs_dim=4, act_dim=1, joint_scale=0.03, hidden=64, batch=128, reg_lambda=0.1)
    head = ResidualHead(cfg, seed=0)
    head.scale = lambda: np.array([cfg.joint_scale], np.float32)
    rng = np.random.default_rng(0)
    buf = Replay(50_000, 4, 1)
    before = np.mean([_episode(head, np.random.default_rng(100 + i), explore=False) for i in range(10)])
    for ep in range(60):
        _episode(head, rng, learn_buf=buf)
        for _ in range(40):
            if buf.n > 256:
                head.update(buf)
    after = np.mean([_episode(head, np.random.default_rng(100 + i), explore=False) for i in range(10)])
    assert after < before * 0.6, (before, after)
