"""Train + offline-gate the learned_grasp scorer on modal_gen_grasp shards (Modal H100).

Model: ResNet-18 (ImageNet init) on the 128 px wrist crop -> 512-d, + context (kit one-hot, camera height, on-edge,
soft close) -> 128-d scene code; per candidate an MLP over [scene code, candidate params] -> logit of P(success).
Aux head: the estimate's xy error in the grasp frame (truth - estimate, cm) from the scene code.

Split: held out by scene seed (seed % 10 == 0 -> val). Offline gate on val: AUC over all trials; per event, the
success rate of the nominal grasp (row 0) vs the argmax over the sampled candidates, and vs a margin rule
(best only when P(best) - P(nominal) > m).

    MODAL_PROFILE=naturefiaqueduct modal run tools/train_grasp.py --data lg_v1 --out lg_v1a --epochs 12
    modal volume get rc-grasp-data weights/lg_v1a ./lg_v1a     # perception/grasp.ts + grasp.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
VOL = modal.Volume.from_name(os.environ.get("RC_GEN_VOLUME", "rc-grasp-data"), create_if_missing=True)
GPU = os.environ.get("RC_LG_TRAIN_GPU", "H100")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.15.0", "torchvision==0.29.2")
    .pip_install("numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0")
    .add_local_file(str(ROOT / "rc" / "oracle" / "grasp_model.py"), "/lg/grasp_model.py")
)
app = modal.App(os.environ.get("RC_LG_TRAIN_APP", "alex-lgrasp-train"), image=image)


def _load(names: str):
    import numpy as np
    sys.path.insert(0, "/lg")
    import grasp_model as GM
    parts = {k: [] for k in ("crops", "ctx", "cands", "label", "sub", "err", "seed")}
    for nm in names.split(","):
        for f in sorted(Path(f"/vol/{nm}").glob("*.npz")):
            z = np.load(f)
            if "label" not in z or z["label"].shape[1] < 2:
                continue
            K = z["label"].shape[1]
            if parts["label"] and parts["label"][0].shape[1] != K:
                continue
            for k in ("crops", "ctx", "cands", "label", "sub", "err"):
                v = z[k]
                if k == "ctx" and v.shape[1] == GM.KITS_V1 + 3:      # lg_v1: 7 kits -> the current kit list
                    w = np.zeros((len(v), GM.NCTX), np.float32)
                    w[:, :GM.KITS_V1] = v[:, :GM.KITS_V1]
                    w[:, len(GM.KITS):] = v[:, GM.KITS_V1:]
                    v = w
                parts[k].append(v)
            parts["seed"].append(np.array([json.loads(m)["seed"] for m in z["meta"]]))
    return {k: np.concatenate(v) for k, v in parts.items()}


def build(pretrained: bool = True):
    import torch
    import torchvision
    from torch import nn
    sys.path.insert(0, "/lg")
    import grasp_model as GM

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            r = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
            self.enc = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
            self.scene = nn.Sequential(nn.Linear(512 + GM.NCTX, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU())
            self.aux = nn.Linear(128, 3)        # correction dx, dy (cm), valid logit (|err| <= 15 mm)
            self.head = nn.Sequential(nn.Linear(128 + GM.NCAND, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                                      nn.Linear(256, 1))

        def code(self, x, ctx):
            f = self.enc(x).mean(dim=(2, 3))
            return self.scene(torch.cat([f, ctx], 1))

        def scores(self, s, cand):
            n = cand.shape[1]
            z = torch.cat([s.unsqueeze(1).expand(-1, n, -1), cand], 2)
            return self.head(z).squeeze(2)

        def forward(self, x, ctx, cand):
            s = self.code(x, ctx)
            return torch.cat([self.scores(s, cand), self.aux(s)], 1)     # [B, N + 3]: logits, corr (cm), valid

    return Net()


def _auc(y, p):
    import numpy as np
    o = np.argsort(p)
    r = np.empty(len(p))
    r[o] = np.arange(1, len(p) + 1)
    npos = y.sum()
    nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def _gate(P, Y, kits) -> dict:
    import numpy as np
    out = {"events": int(len(Y)), "trials": int(Y.size), "auc": round(_auc(Y.ravel(), P.ravel()), 4),
           "pos_rate": round(float(Y.mean()), 4), "nominal": round(float(Y[:, 0].mean()), 4),
           "oracle_any": round(float(Y.max(1).mean()), 4)}
    best = P.argmax(1)
    out["top1"] = round(float(Y[np.arange(len(Y)), best].mean()), 4)
    for m in (0.05, 0.1, 0.15, 0.2, 0.3):
        pick = np.where(P[np.arange(len(Y)), best] - P[:, 0] > m, best, 0)
        out[f"margin_{m}"] = round(float(Y[np.arange(len(Y)), pick].mean()), 4)
        out[f"margin_{m}_switch"] = round(float((pick != 0).mean()), 4)
    per = {}
    for k in sorted(set(kits)):
        s = kits == k
        pick = np.where(P[s][np.arange(s.sum()), best[s]] - P[s][:, 0] > 0.1, best[s], 0)
        per[k] = {"n": int(s.sum()), "nominal": round(float(Y[s][:, 0].mean()), 3),
                  "margin_0.1": round(float(Y[s][np.arange(s.sum()), pick].mean()), 3),
                  "oracle_any": round(float(Y[s].max(1).mean()), 3)}
    out["per_kit"] = per
    return out


@app.function(gpu=GPU, cpu=16, memory=65536, timeout=3 * 3600, volumes={"/vol": VOL})
def train(data: str, out: str, epochs: int = 12, batch: int = 256, lr: float = 3e-4, val_mod: int = 10) -> dict:
    import numpy as np
    import torch
    sys.path.insert(0, "/lg")
    import grasp_model as GM
    t0 = time.time()
    VOL.reload()
    D = _load(data)
    N = len(D["label"])
    va = D["seed"] % val_mod == 0
    tr = ~va
    print(f"[train] events {N} (train {tr.sum()}, val {va.sum()}), K {D['label'].shape[1]}, pos "
          f"{D['label'].mean():.3f}, nominal {D['label'][:, 0].mean():.3f} ({time.time() - t0:.0f}s)", flush=True)
    dev = "cuda"
    o = (GM.STORE_PX - GM.INPUT_PX) // 2
    crops = torch.from_numpy(D["crops"][:, o:o + GM.INPUT_PX, o:o + GM.INPUT_PX]).permute(0, 3, 1, 2).contiguous()
    ctx = torch.from_numpy(D["ctx"].astype(np.float32))
    cv = torch.from_numpy(np.stack([np.stack([GM.cand_vec(c) for c in cs]) for cs in D["cands"]]))
    Y = torch.from_numpy(D["label"].astype(np.float32))
    E = torch.from_numpy(D["err"][:, :2].astype(np.float32) * 100.0)       # cm
    mean = torch.tensor(GM.MEAN).view(1, 3, 1, 1).to(dev)
    std = torch.tensor(GM.STD).view(1, 3, 1, 1).to(dev)
    model = build(True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    idx_tr = np.where(tr)[0]
    steps = epochs * (len(idx_tr) // batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    bce = torch.nn.BCEWithLogitsLoss()

    def prep(ix, aug):
        x = crops[ix].to(dev).float()
        if aug:     # colour / brightness / noise only: a shift would move the part relative to the candidates
            b = x.shape[0]
            x = x * (0.75 + 0.5 * torch.rand(b, 1, 1, 1, device=dev)) * (0.9 + 0.2 * torch.rand(b, 3, 1, 1, device=dev))
            x = x + 12.0 * (torch.rand(b, 1, 1, 1, device=dev) - 0.5) + 3.0 * torch.randn_like(x)
            x = x.clamp(0, 255)
        return (x - mean) / std

    def predict(ix):
        model.eval()
        P, A = [], []
        with torch.inference_mode():
            for i in range(0, len(ix), 1024):
                j = ix[i:i + 1024]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = model(prep(j, False), ctx[j].to(dev), cv[j].to(dev)).float()
                    P.append(torch.sigmoid(o[:, :-3]).cpu())
                    A.append(o[:, -3:].cpu())
        model.train()
        predict.aux = torch.cat(A).numpy()
        return torch.cat(P).numpy()

    kits = np.array([GM.KITS[int(np.argmax(c[:len(GM.KITS)]))] for c in D["ctx"]])
    idx_va = np.where(va)[0]
    step = 0
    hist = []
    for ep in range(epochs):
        np.random.shuffle(idx_tr)
        agg = np.zeros(3)
        for i in range(0, len(idx_tr), batch):
            j = idx_tr[i:i + batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s = model.code(prep(j, True), ctx[j].to(dev))
                logit = model.scores(s, cv[j].to(dev)).float()
                l1 = bce(logit, Y[j].to(dev))
                a = model.aux(s).float()
                e = E[j].to(dev)
                valid = (e.norm(dim=1) <= 1.5).float()
                l2 = (torch.nn.functional.smooth_l1_loss(a[:, :2], e, reduction="none").sum(1) * valid).sum() / \
                    valid.sum().clamp(min=1.0)
                l3 = torch.nn.functional.binary_cross_entropy_with_logits(a[:, 2], valid)
                loss = l1 + 0.2 * l2 + 0.2 * l3
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            agg += [l1.item(), l2.item(), 1]
        g = _gate(predict(idx_va), D["label"][idx_va], kits[idx_va])
        g.pop("per_kit")
        hist.append({"epoch": ep, "bce": round(agg[0] / agg[2], 4), "aux": round(agg[1] / agg[2], 4), **g})
        print(f"[train] {json.dumps(hist[-1])} {time.time() - t0:.0f}s", flush=True)
    Pv = predict(idx_va)
    gate = _gate(Pv, D["label"][idx_va], kits[idx_va])
    ev = D["err"][idx_va, :2] * 100.0
    vm = np.linalg.norm(ev, axis=1) <= 1.5
    ax = predict.aux
    vp = 1 / (1 + np.exp(-ax[:, 2]))
    gate["aux_corr"] = {"valid_events": int(vm.sum()), "invalid_events": int((~vm).sum()),
                        "mae_cm_valid": round(float(np.abs(ax[vm, :2] - ev[vm]).mean()), 3),
                        "err_mean_abs_cm_valid": round(float(np.abs(ev[vm]).mean()), 3),
                        "resid_gt5mm_frac_valid": round(float((np.linalg.norm(ax[vm, :2] - ev[vm], axis=1) > 0.5).mean()), 4),
                        "err_gt5mm_frac_valid": round(float((np.linalg.norm(ev[vm], axis=1) > 0.5).mean()), 4),
                        "valid_auc": round(_auc(vm.astype(int), vp), 4),
                        "invalid_recall_at_0.5": round(float((vp[~vm] < 0.5).mean()), 4) if (~vm).any() else None,
                        "valid_false_reject_at_0.5": round(float((vp[vm] < 0.5).mean()), 4)}
    big = np.linalg.norm(ev, axis=1) > 0.5
    if big.any():
        g2 = _gate(Pv[big], D["label"][idx_va][big], kits[idx_va][big])
        g2.pop("per_kit")
        gate["err_gt5mm"] = g2
    dst = Path(f"/vol/weights/{out}/perception")
    dst.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), dst.parent / "grasp_state.pt")
    model = model.eval().float().cpu()
    ex = (torch.zeros(1, 3, 128, 128), torch.zeros(1, GM.NCTX), torch.zeros(1, 7, GM.NCAND))
    ts = torch.jit.trace(model, ex)
    chk = (torch.randn(1, 3, 128, 128), torch.randn(1, GM.NCTX), torch.randn(1, 31, GM.NCAND))
    diff = float((ts(*chk) - model(*chk)).abs().max())
    assert ts(*chk).shape == (1, 34), ts(*chk).shape
    ts.save(str(dst / "grasp.ts"))
    meta = {"data": data, "epochs": epochs, "batch": batch, "lr": lr, "train_events": int(tr.sum()),
            "val_events": int(va.sum()), "val_rule": f"seed % {val_mod} == 0", "input_px": GM.INPUT_PX,
            "window_half": GM.WINDOW_HALF, "kits": list(GM.KITS), "trace_check_maxdiff_N31": diff,
            "torch": torch.__version__, "seconds": round(time.time() - t0), "gate": gate, "history": hist}
    (dst / "grasp.json").write_text(json.dumps(meta, indent=1))
    VOL.commit()
    return meta


@app.local_entrypoint()
def main(data: str = "", out: str = "", epochs: int = 12, batch: int = 256, lr: float = 3e-4):
    res = train.remote(data, out, epochs, batch, lr)
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=1))
