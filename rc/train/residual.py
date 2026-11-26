"""Residual precision head (stretch W9): DICE-RL-style residual RL on top of a frozen policy.

Following "From Prior to Pro: Distribution Contractive RL Finetuning" (arXiv 2603.10263), which the
challenge designer has been applying to LingBot-VA: keep the pretrained (here: our fine-tuned VLA)
policy frozen and learn a small residual actor + critic ensemble off-policy, with
  - selective behaviour regularisation: pull the residual towards zero UNLESS the critic says the
    corrected action beats the base action at that state, and
  - value-guided action selection at inference: sample K residual candidates (plus zero), keep the one
    with the highest pessimistic Q.
Only active in precision phases (pre-grasp / grasp / place), where VLAs fail most (REPAIR, 2611.02777).
Inputs are things the judged container has: proprio (20), base action (7), phase one-hot (8), GHOST
grounding centroids (target / destination / ghost in 3 cameras, 18). Critic-only augmentation (2610.05994).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

OBS_DIM = 20 + 7 + 8 + 18
ACT_DIM = 7
PRECISION_PHASES = ("reached", "grasped", "transported", "placed")


@dataclass
class ResidualConfig:
    obs_dim: int = OBS_DIM
    act_dim: int = ACT_DIM
    joint_scale: float = 0.01        # max residual per joint per step (rad); base clip is 0.05
    gripper_scale: float = 0.2
    hidden: int = 256
    n_critics: int = 2
    gamma: float = 0.97
    tau: float = 0.005
    lr: float = 3e-4
    reg_lambda: float = 1.0
    reg_temp: float = 0.05
    k_candidates: int = 8
    cand_noise: float = 0.3
    critic_aug_std: float = 0.02     # augmentation on critic inputs only
    batch: int = 256


def _mlp(i, h, o):
    from torch import nn
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class Replay:
    def __init__(self, cap: int, obs_dim: int, act_dim: int):
        self.o = np.zeros((cap, obs_dim), np.float32)
        self.a = np.zeros((cap, act_dim), np.float32)     # residual actually applied (normalised to [-1,1])
        self.r = np.zeros((cap,), np.float32)
        self.o2 = np.zeros((cap, obs_dim), np.float32)
        self.d = np.zeros((cap,), np.float32)
        self.n, self.i, self.cap = 0, 0, cap

    def add(self, o, a, r, o2, d):
        j = self.i
        self.o[j], self.a[j], self.r[j], self.o2[j], self.d[j] = o, a, r, o2, d
        self.i = (self.i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, b, rng):
        idx = rng.integers(0, self.n, size=b)
        return self.o[idx], self.a[idx], self.r[idx], self.o2[idx], self.d[idx]


class ResidualHead:
    def __init__(self, cfg: ResidualConfig | None = None, seed: int = 0):
        import copy

        import torch
        self.cfg = cfg or ResidualConfig()
        torch.manual_seed(seed)
        c = self.cfg
        self.actor = _mlp(c.obs_dim, c.hidden, c.act_dim)
        self.critics = [_mlp(c.obs_dim + c.act_dim, c.hidden, 1) for _ in range(c.n_critics)]
        self.targets = [copy.deepcopy(q) for q in self.critics]
        self.a_opt = torch.optim.Adam(self.actor.parameters(), lr=c.lr)
        self.q_opt = torch.optim.Adam([p for q in self.critics for p in q.parameters()], lr=c.lr)
        self.rng = np.random.default_rng(seed)

    # -- helpers ------------------------------------------------------------------------------------
    def scale(self) -> np.ndarray:
        c = self.cfg
        return np.array([c.joint_scale] * 6 + [c.gripper_scale], np.float32)

    def _q(self, nets, o, a):
        import torch
        x = torch.cat([o, a], -1)
        return torch.stack([q(x).squeeze(-1) for q in nets])          # (n_critics, B)

    # -- acting -------------------------------------------------------------------------------------
    def act(self, obs: np.ndarray, seed: int | None = None) -> np.ndarray:
        """Value-guided selection among K noisy actor proposals and the zero residual. Returns the
        residual in physical units (rad, gripper)."""
        import torch
        c = self.cfg
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        with torch.no_grad():
            o = torch.tensor(obs, dtype=torch.float32)[None]
            mu = torch.tanh(self.actor(o))[0].numpy()
            cands = [np.zeros(c.act_dim, np.float32), mu]
            for _ in range(c.k_candidates - 2):
                cands.append(np.clip(mu + rng.normal(0, c.cand_noise, c.act_dim), -1, 1).astype(np.float32))
            A = torch.tensor(np.stack(cands))
            Q = self._q(self.critics, o.repeat(len(cands), 1), A).min(0).values.numpy()
        return cands[int(np.argmax(Q))] * self.scale()

    def explore(self, obs: np.ndarray, std: float = 0.3) -> np.ndarray:
        import torch
        with torch.no_grad():
            mu = torch.tanh(self.actor(torch.tensor(obs, dtype=torch.float32)[None]))[0].numpy()
        return np.clip(mu + self.rng.normal(0, std, mu.shape), -1, 1).astype(np.float32)

    # -- learning -----------------------------------------------------------------------------------
    def update(self, buf: Replay) -> dict:
        import torch
        c = self.cfg
        o, a, r, o2, d = (torch.tensor(x) for x in buf.sample(c.batch, self.rng))
        aug = lambda x: x + c.critic_aug_std * torch.randn_like(x)     # critic-only augmentation
        with torch.no_grad():
            a2 = torch.tanh(self.actor(o2))
            tq = self._q(self.targets, aug(o2), a2).min(0).values
            y = r + c.gamma * (1 - d) * tq
        q = self._q(self.critics, aug(o), a)
        q_loss = ((q - y[None]) ** 2).mean()
        self.q_opt.zero_grad()
        q_loss.backward()
        self.q_opt.step()

        res = torch.tanh(self.actor(o))
        q_res = self._q(self.critics, o, res).min(0).values
        with torch.no_grad():
            q_zero = self._q(self.critics, o, torch.zeros_like(res)).min(0).values
            w = torch.sigmoid((q_res - q_zero) / c.reg_temp)             # selective regularisation weight
        a_loss = (-q_res + c.reg_lambda * (1 - w) * (res ** 2).sum(-1)).mean()
        self.a_opt.zero_grad()
        a_loss.backward()
        self.a_opt.step()
        with torch.no_grad():
            for q_, t_ in zip(self.critics, self.targets):
                for p, tp in zip(q_.parameters(), t_.parameters()):
                    tp.mul_(1 - c.tau).add_(c.tau * p)
        return {"q_loss": float(q_loss), "a_loss": float(a_loss), "reg_w": float(w.mean())}

    # -- persistence (numpy inference copy goes into /weights/residual) --------------------------------
    def save(self, out: str | Path) -> None:
        import torch
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"actor": self.actor.state_dict(), "critics": [q.state_dict() for q in self.critics]},
                   out / "residual.pt")
        (out / "residual.json").write_text(json.dumps(asdict(self.cfg), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "ResidualHead":
        import torch
        path = Path(path)
        h = cls(ResidualConfig(**json.loads((path / "residual.json").read_text())))
        sd = torch.load(path / "residual.pt", map_location="cpu", weights_only=True)
        h.actor.load_state_dict(sd["actor"])
        for q, s in zip(h.critics, sd["critics"]):
            q.load_state_dict(s)
        return h


def features(state20: np.ndarray, base_action7: np.ndarray, phase_probs8: np.ndarray,
             centroids18: np.ndarray) -> np.ndarray:
    return np.concatenate([state20, base_action7, phase_probs8, centroids18]).astype(np.float32)
