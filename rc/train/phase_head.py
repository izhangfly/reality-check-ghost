"""Phase head: predicts the task stage (progress-graph label from the sim) from proprio.

Free supervision: every factory / flywheel frame carries `observation.stage`. The judged policy uses
the predicted phase to pick its action-chunk length (long in free space, short near contact) and to gate
gripper events. Tiny (20 -> 64 -> 64 -> n_stages) so it runs on CPU in microseconds; numpy inference.

    python -m rc.train.phase_head --dataset <root> --out <weights_dir>/phase_head
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rc.common.types import STAGES

FEATURES = 20


def load_xy(root: str, repo_id: str = "local/ghost") -> tuple[np.ndarray, np.ndarray]:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(repo_id, root=root)
    hf = ds.hf_dataset.with_format("numpy")
    x = np.stack(hf["observation.state"]).astype(np.float32)
    y = np.asarray(hf["observation.stage"]).reshape(-1).astype(np.int64)
    return x, y


def train(x: np.ndarray, y: np.ndarray, epochs: int = 30, seed: int = 0) -> dict:
    import torch
    from torch import nn

    torch.manual_seed(seed)
    n_cls = len(STAGES)
    mu, sd = x.mean(0), x.std(0) + 1e-6
    xt = torch.tensor((x - mu) / sd)
    yt = torch.tensor(y)
    idx = torch.randperm(len(xt))
    cut = int(0.9 * len(idx))
    tr, va = idx[:cut], idx[cut:]
    net = nn.Sequential(nn.Linear(FEATURES, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, n_cls))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    counts = np.bincount(y, minlength=n_cls) + 1
    w = torch.tensor((counts.sum() / counts) / (counts.sum() / counts).mean(), dtype=torch.float32)
    lossf = nn.CrossEntropyLoss(weight=w)
    for _ in range(epochs):
        perm = tr[torch.randperm(len(tr))]
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]
            opt.zero_grad()
            lossf(net(xt[b]), yt[b]).backward()
            opt.step()
    with torch.no_grad():
        acc = float((net(xt[va]).argmax(1) == yt[va]).float().mean()) if len(va) else float("nan")
    params = {k: v.detach().numpy().astype(np.float32) for k, v in net.state_dict().items()}
    return {"params": params, "mu": mu.astype(np.float32), "sd": sd.astype(np.float32), "val_acc": acc,
            "n_train": int(len(tr)), "stages": list(STAGES)}


def save(model: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    arrays = {f"p.{k}": v for k, v in model["params"].items()}
    np.savez(out / "phase_head.npz", mu=model["mu"], sd=model["sd"], **arrays)
    (out / "phase_head.json").write_text(json.dumps({k: model[k] for k in ("val_acc", "n_train", "stages")}, indent=2))


class PhaseHead:
    """Numpy-only inference, safe inside the judged container."""

    def __init__(self, path: str | Path):
        z = np.load(Path(path) / "phase_head.npz")
        self.mu, self.sd = z["mu"], z["sd"]
        self.layers = []
        i = 0
        while f"p.{i}.weight" in z:
            self.layers.append((z[f"p.{i}.weight"], z[f"p.{i}.bias"]))
            i += 2
        self.stages = json.loads((Path(path) / "phase_head.json").read_text())["stages"]

    def probs(self, state20: np.ndarray) -> np.ndarray:
        h = (np.asarray(state20, dtype=np.float32) - self.mu) / self.sd
        for j, (wt, b) in enumerate(self.layers):
            h = h @ wt.T + b
            if j < len(self.layers) - 1:
                h = np.maximum(h, 0)
        e = np.exp(h - h.max())
        return e / e.sum()

    def phase(self, state20: np.ndarray) -> str:
        return self.stages[int(np.argmax(self.probs(state20)))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--repo-id", default="local/ghost")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    x, y = load_xy(a.dataset, a.repo_id)
    m = train(x, y, a.epochs)
    save(m, Path(a.out))
    print(json.dumps({"val_acc": m["val_acc"], "n_train": m["n_train"], "out": a.out}))


if __name__ == "__main__":
    main()
