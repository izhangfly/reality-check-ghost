"""Supervised object-centric residual: correct a frozen policy's joint moves with a small MLP.

After "Object-Centric Residual RL for Zero-Shot Sim-to-Real VLA Enhancement" (arXiv 2606.18953): a small residual on
object-centric inputs, trained only in simulation, lifted a frozen VLA from 42% to 76% on a real arm. We train the
residual by supervised learning instead of RL, because our scripted expert can label any state: at every state the
base policy drives into, target = expert move - base move (DAgger-style).

Inputs are things the judged container has, with no camera calibration needed (rc.train.residual.features):
proprio (20), base action (7), phase one-hot (8), and the centroids of the target / destination / ghost masks in the
three outside cameras (18, from GHOST grounding).

    python -m rc.train.residual_bc collect --weights W --seeds 3000-3059 --out D.npz [--residual R]   # DAgger data
    python -m rc.train.residual_bc train --data D.npz [D2.npz ...] --out R
    python -m rc.train.residual_bc eval --weights W --residual R --seeds 50-69 --out report.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from rc.common.types import EPISODE_STEPS, STAGES, JointDelta, obs_to_envelope

CLIP = 0.04            # rad: the residual can move a joint at most this much per step on top of the base move


def _seeds(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


class Residual:
    def __init__(self, path: str | None, clip: float = CLIP, grip: bool = True):
        self.net = None
        self.clip, self.grip = clip, grip
        if path:
            import torch
            blob = torch.load(Path(path) / "residual_bc.pt", map_location="cpu", weights_only=False)
            self.mu, self.sd = blob["mu"], blob["sd"]
            self.net = _mlp(len(self.mu))
            self.net.load_state_dict(blob["state"])
            self.net.eval()

    def __call__(self, feat: np.ndarray) -> np.ndarray:
        if self.net is None:
            return np.zeros(7, np.float32)
        import torch
        with torch.no_grad():
            x = torch.tensor(((feat - self.mu) / self.sd)[None], dtype=torch.float32)
            r = self.net(x)[0].numpy()
        r[:6] = np.clip(r[:6], -self.clip, self.clip)
        if not self.grip:
            r[6] = 0.0
        return r


def _mlp(n_in: int):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(n_in, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 7))


def _centroids(g) -> np.ndarray:
    """18 numbers: (u, v) centre of the target / destination / ghost mask in overhead, left, right, normalised to
    0..1 by image size; (-1, -1) when the mask is empty or missing. Calibration-free, so it works on the real cell."""
    out = []
    for kind in ("target", "destination", "ghost_mask"):
        masks = getattr(g, kind, None) or {} if g is not None else {}
        for cam in ("overhead", "left", "right"):
            m = masks.get(cam)
            if m is None or not np.any(m):
                out += [-1.0, -1.0]
                continue
            ys, xs = np.nonzero(m)
            out += [float(xs.mean()) / m.shape[1], float(ys.mean()) / m.shape[0]]
    return np.asarray(out, np.float32)


def _features(obs, a: JointDelta, grounding) -> np.ndarray:
    """Phase is left as zeros: the judged policy has no simulator stage at run time (a phase head could fill it)."""
    from rc.train.residual import features
    return features(obs.proprio.vector(), np.r_[np.asarray(a.values, np.float32), a.gripper], np.zeros(8, np.float32),
                    _centroids(grounding))


def rollout(env, policy, perc, residual: Residual, task: str, seed: int, oracle=None, collect: list | None = None) -> dict:
    """Base policy chunks; the residual corrects every executed step from that step's own observation."""
    from rc.oracle.oracle import ScriptedOracle
    obs = env.reset(task, seed)
    spec = env.privileged(masks=False).spec
    if oracle is not None:
        oracle.reset(env, spec)
    ep = f"rbc-{seed}-{time.time_ns() % 10**9}"
    perc.reset(ep)
    step, success = 0, False
    while step < EPISODE_STEPS:
        chunk = policy.act(obs_to_envelope(obs, ep))
        from rc.common.types import validate_action
        for a in validate_action(chunk):
            g = perc.ground(obs.images, obs.instruction, obs.goal_images.get("overhead"), obs.proprio, step,
                            privileged=env.privileged())
            feat = _features(obs, a, g)
            r = residual(feat)
            vals = np.clip(np.asarray(a.values) + r[:6], -0.05, 0.05)
            grip = float(np.clip(a.gripper + r[6], 0.0, 1.0)) if residual.net is not None else a.gripper
            if collect is not None and oracle is not None:
                e = oracle.act(env)
                tgt = np.r_[np.clip(np.asarray(e.values) - np.asarray(a.values), -CLIP, CLIP), e.gripper - a.gripper]
                collect.append((feat, tgt.astype(np.float32)))
            res = env.step(JointDelta(tuple(float(v) for v in vals), grip))
            obs, step = res.obs, step + 1
            if res.success:
                success = True
            if res.done or step >= EPISODE_STEPS:
                break
        if success or step >= EPISODE_STEPS:
            break
    return {"task_id": task, "seed": seed, "success": success, "steps": step}


def _setup(weights: str):
    os.environ["RC_WEIGHTS_DIR"] = str(weights)
    from rc.perception.api import GhostPerception, default_cfg
    from rc.policy.main import RCPolicy
    from rc.runner.practice import gt_grounding_fn
    from rc.sim.mockcell import MockCell
    env = MockCell()
    pol = RCPolicy()
    pol.load()
    pol.grounding_override = gt_grounding_fn(env, "ghost")
    cfg = default_cfg()
    cfg["backend"] = "gt"
    return env, pol, GhostPerception(cfg)


def cmd_collect(a) -> None:
    from rc.oracle.oracle import ScriptedOracle
    env, pol, perc = _setup(a.weights)
    res, data, logs = Residual(a.residual), [], []
    for s in _seeds(a.seeds):
        logs.append(rollout(env, pol, perc, res, a.task, s, ScriptedOracle(), data))
    X = np.stack([d[0] for d in data]); Y = np.stack([d[1] for d in data])
    np.savez_compressed(a.out, X=X, Y=Y)
    print(json.dumps({"samples": len(X), "episodes": len(logs), "success": sum(l["success"] for l in logs)}))


def cmd_train(a) -> None:
    import torch
    X = np.concatenate([np.load(p)["X"] for p in a.data]); Y = np.concatenate([np.load(p)["Y"] for p in a.data])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32); Yt = torch.tensor(Y, dtype=torch.float32)
    torch.manual_seed(0)
    net = _mlp(X.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    w = torch.tensor([1.0] * 6 + [0.05])          # joints matter most; the gripper residual is a small nudge
    idx = torch.randperm(len(Xt)); cut = int(0.9 * len(idx)); tr, va = idx[:cut], idx[cut:]
    for ep in range(a.epochs):
        perm = tr[torch.randperm(len(tr))]
        for i in range(0, len(perm), 256):
            bi = perm[i:i + 256]
            loss = (((net(Xt[bi]) - Yt[bi]) ** 2) * w).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        val = float((((net(Xt[va]) - Yt[va]) ** 2) * w).mean())
        base = float(((Yt[va] ** 2) * w).mean())       # error of predicting zero correction
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.save({"mu": mu, "sd": sd, "state": net.state_dict()}, out / "residual_bc.pt")
    print(json.dumps({"samples": len(X), "val_mse": val, "zero_mse": base, "explained": 1 - val / max(base, 1e-12)}))


def cmd_eval(a) -> None:
    env, pol, perc = _setup(a.weights)
    res = Residual(a.residual, clip=a.clip, grip=not a.no_grip)
    eps = [rollout(env, pol, perc, res, a.task, s) for s in _seeds(a.seeds)]
    k = sum(e["success"] for e in eps)
    rep = {"weights": a.weights, "residual": a.residual, "episodes": eps, "success": k, "n": len(eps)}
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({"success": k, "n": len(eps), "wins": [e["seed"] for e in eps if e["success"]]}))


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m rc.train.residual_bc", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("collect"); p.add_argument("--weights", required=True); p.add_argument("--seeds", required=True)
    p.add_argument("--task", default="cup_lift_v0"); p.add_argument("--out", required=True); p.add_argument("--residual")
    p = sub.add_parser("train"); p.add_argument("--data", nargs="+", required=True); p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=60)
    p = sub.add_parser("eval"); p.add_argument("--weights", required=True); p.add_argument("--residual")
    p.add_argument("--seeds", required=True); p.add_argument("--task", default="cup_lift_v0"); p.add_argument("--out", required=True)
    p.add_argument("--clip", type=float, default=CLIP, help="max correction per joint per step (rad)")
    p.add_argument("--no-grip", action="store_true", help="leave the gripper command to the base policy")
    a = ap.parse_args()
    {"collect": cmd_collect, "train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
