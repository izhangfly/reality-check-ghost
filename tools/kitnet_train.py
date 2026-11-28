"""Train KitNet v1 (rc/perception/kitnet.py) on metric-rectified wrist crops, evaluate on the held-out a4979fc set.

Data (Modal volume alex-det, workspace jellyfishbound), each dir holding <id>.npz (jpeg buffer + offsets) + <id>.jsonl:
    team-det/data/kitnet_v1/a49v/train    tools/kitnet_gen.py, event engine, seeds 985000-988999
    team-det/data/kitnet_v1/a49v/heldout  tools/kitnet_gen.py, seeds 989000-989999 (NEVER trained on)
    team-det/data/kitnet_v1/ne3v, ne1v    tools/kitnet_alex.py, Alex's pose_ne3 / pose_ne1 wrist frames (with visibility)
Augmentation on the GPU: 360 deg in-plane rotation, flips, +-4 mm (sd) translation, photometric jitter, sensor noise
and blur. No scale augmentation: on the metric grid size IS the label.

    MODAL_PROFILE=jellyfishbound modal run tools/kitnet_train.py --steps 8000
Writes team-det/weights/kitnet_v1/{kitnet.pt, metrics.json, confusion.json} on the volume.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = "team-det/data/kitnet_v1"
OUTW = "team-det/weights/kitnet_v1"


def _decode_file(path: str):
    import cv2
    z = np.load(path)
    b, o = z["jpeg"], z["offsets"]
    meta = [json.loads(line) for line in open(path[:-4] + ".jsonl")]
    ims = np.stack([cv2.imdecode(b[o[i]:o[i + 1]], cv2.IMREAD_COLOR)[:, :, ::-1] for i in range(len(meta))])
    return ims, meta


def load_dirs(dirs: list[Path], workers: int = 16):
    from multiprocessing import Pool
    files = [str(p) for d in dirs if d.is_dir() for p in sorted(d.glob("*.npz"))]
    ims, meta = [], []
    with Pool(workers) as pool:
        for a, m in pool.imap(_decode_file, files, chunksize=4):
            ims.append(a)
            meta += m
    return (np.concatenate(ims) if ims else np.zeros((0, 208, 208, 3), np.uint8)), meta


def geom_baseline(train_meta: list, test_meta: list, KN) -> dict:
    """Outline / keypoint size measurement (raw metres in geom_m), linear calibration per shape fitted on the a49
    TRAIN crops (meas = a * true + b), nearest kit of that shape on the held-out crops."""
    dims = {"nut": lambda k: KN_DIMS[k]["af"], "washer": lambda k: KN_DIMS[k]["od"], "bolt": lambda k: KN_DIMS[k]["len"]}
    cal = {}
    for shape in dims:
        xs = [(dims[shape](m["kit"]), m["geom_m"]) for m in train_meta
              if m.get("geom_m") and not m["none"] and KN.SHAPE[m["kit"]] == shape]
        if len(xs) > 20:
            t, y = np.array(xs).T
            a, b = np.polyfit(t, y, 1)
            cal[shape] = (float(a), float(b))
    res = {}
    for m in test_meta:
        if m["none"] or not m.get("geom_m") or m.get("occluded") or m.get("ambiguous"):
            continue
        shape = KN.SHAPE[m["kit"]]
        if shape not in cal:
            continue
        a, b = cal[shape]
        cands = [k for k in KN.KITS if KN.SHAPE[k] == shape]
        best = min(cands, key=lambda k: abs(a * dims[shape](k) + b - m["geom_m"]))
        res.setdefault(m["kit"], []).append(best == m["kit"])
    return {"calibration": cal, "acc": {k: [float(np.mean(v)), len(v)] for k, v in sorted(res.items())}}


KN_DIMS = {  # kit geometry (rc/oracle/fastener_state.KIT): nut across-flats, washer OD, bolt length incl. head
    "nut_m12": {"af": 0.018}, "nut_m16": {"af": 0.024}, "nut_m20": {"af": 0.030}, "nut_m24": {"af": 0.036},
    "nut_m30": {"af": 0.046}, "nut_m36": {"af": 0.055},
    "washer_m12": {"od": 0.024}, "washer_m16": {"od": 0.030}, "washer_m20": {"od": 0.037}, "washer_m33": {"od": 0.060},
    "bolt_m16x50": {"len": 0.060}, "bolt_m24x70": {"len": 0.085}, "bolt_m30x100": {"len": 0.1187},
}


A49 = os.environ.get("KN_A49", "a49v")
VIS_PART, VIS_NONE = 0.5, 0.2


def _relabel(X, meta, drop_ambiguous: bool):
    keep = []
    for i, m in enumerate(meta):
        v = m.get("vis")
        m["kit_true"] = m["kit"]
        if m["none"] or v is None or v >= VIS_PART:
            keep.append(i)
        elif v < VIS_NONE:
            m["occluded"] = True
            if drop_ambiguous:
                m["kit"], m["none"], m["pose"] = "none", True, ""
            keep.append(i)
        elif not drop_ambiguous:
            m["ambiguous"] = True
            keep.append(i)
    return X[keep], [meta[i] for i in keep]


def train(steps: int, bs: int, lr: float, vol_root: str, seed: int = 0, a49_weight: float = 2.0,
          use_ne: bool = True) -> dict:
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, "/repo")
    from rc.perception import kitnet as KN
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cuda"
    vr = Path(vol_root)
    t0 = time.time()
    tr_dirs = [vr / DATA / A49 / "train"] + ([vr / DATA / "ne3v", vr / DATA / "ne1v"] if use_ne else [])
    X, meta = load_dirs(tr_dirs)
    Xh, meta_h = load_dirs([vr / DATA / A49 / "heldout"])
    # occlusion: a part with < VIS_NONE of its body visible (gripper fingers, fixture, another part in front) is
    # "nothing recognisable centred" (NONE); VIS_NONE..VIS_PART is ambiguous and dropped; held-out keeps everything
    # with a "vis" field so the report can split by it
    X, meta = _relabel(X, meta, drop_ambiguous=True)
    Xh, meta_h = _relabel(Xh, meta_h, drop_ambiguous=False)
    print(f"[kitnet] train {len(meta)} crops, heldout {len(meta_h)}, load {time.time() - t0:.0f}s", flush=True)
    cls_idx = {c: i for i, c in enumerate(KN.CLASSES)}
    pose_idx = {c: i for i, c in enumerate(KN.POSES)}

    def labels(ms):
        y = torch.tensor([cls_idx[m["kit"]] for m in ms])
        yp = torch.tensor([pose_idx.get(m["pose"], -100) if not m["none"] else -100 for m in ms])
        s = torch.tensor([m["sc"] for m in ms], dtype=torch.float32)
        return y, yp, s

    y, yp, S = labels(meta)
    yh, yph, Sh = labels(meta_h)
    # sampling weights: inverse sqrt class frequency, event-engine crops up-weighted
    cnt = torch.bincount(y, minlength=len(KN.CLASSES)).float().clamp(min=1)
    w = (1.0 / cnt.sqrt())[y] * torch.tensor([a49_weight if m["src"] == "a49" else 1.0 for m in meta])
    Xg = torch.from_numpy(X).to(dev).permute(0, 3, 1, 2).contiguous()          # uint8 (N, 3, 208, 208) on GPU
    y, yp, S, w = y.to(dev), yp.to(dev), S.to(dev), w.to(dev)
    model = KN.build_model().to(dev).to(memory_format=torch.channels_last)
    try:
        import torchvision
        sd = torchvision.models.resnet18(weights="IMAGENET1K_V1").state_dict()
        missing = model.load_state_dict({k: v for k, v in sd.items() if not k.startswith("fc.")}, strict=False)
        print("[kitnet] ImageNet init; new params:", len(missing.missing_keys), flush=True)
    except Exception as exc:  # noqa: BLE001
        print("[kitnet] no ImageNet init:", exc, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.08)
    scale = KN.OUT / KN.STORE
    tr_px = 0.004 / KN.RES / (KN.STORE / 2)                                     # 4 mm sd in normalised coords

    def augment(xb, train_mode=True):
        B = xb.shape[0]
        x = xb.float()
        if train_mode:
            th = torch.rand(B, device=dev) * 2 * math.pi
            flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
            t = (torch.randn(B, 2, device=dev) * tr_px).clamp(-2.5 * tr_px, 2.5 * tr_px)
        else:
            th = torch.zeros(B, device=dev)
            flip = torch.ones(B, device=dev)
            t = torch.zeros(B, 2, device=dev)
        c, s = torch.cos(th) * scale, torch.sin(th) * scale
        A = torch.stack([torch.stack([c * flip, -s, t[:, 0]], 1), torch.stack([s * flip, c, t[:, 1]], 1)], 1)
        grid = F.affine_grid(A, (B, 3, KN.OUT, KN.OUT), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        if train_mode:
            g = torch.empty(B, 1, 1, 1, device=dev)
            x = x * g.uniform_(0.65, 1.35) + torch.empty(B, 1, 1, 1, device=dev).uniform_(-25, 25)
            x = x * torch.empty(B, 3, 1, 1, device=dev).uniform_(0.88, 1.12)
            m = x.mean((1, 2, 3), keepdim=True)
            x = (x - m) * torch.empty(B, 1, 1, 1, device=dev).uniform_(0.75, 1.25) + m
            gray = (torch.rand(B, 1, 1, 1, device=dev) < 0.1).float()
            x = gray * x.mean(1, keepdim=True).expand_as(x) + (1 - gray) * x
            # blur (sd 0.5-2.2 source px) on 30 %, sensor noise (sd 0-12) on 50 %
            nb = int(0.3 * B)
            if nb:
                sig = float(np.random.uniform(0.5, 2.2))
                r = int(math.ceil(2.5 * sig))
                k1 = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=dev, dtype=torch.float32) / sig) ** 2)
                k1 = k1 / k1.sum()
                xb_ = x[:nb]
                xb_ = F.conv2d(F.pad(xb_, (r, r, 0, 0), mode="replicate"), k1.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
                xb_ = F.conv2d(F.pad(xb_, (0, 0, r, r), mode="replicate"), k1.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)
                x = torch.cat([xb_, x[nb:]])
            noise = (torch.rand(B, 1, 1, 1, device=dev) < 0.5).float() * torch.empty(B, 1, 1, 1, device=dev).uniform_(0, 12)
            x = x + torch.randn_like(x) * noise
            x = x.clamp(0, 255)
        return x.contiguous(memory_format=torch.channels_last)

    def evaluate(Xe_np, ye, ype, Se, bsz=1024):
        model.eval()
        out_k, out_p = [], []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(Xe_np), bsz):
                xb = torch.from_numpy(Xe_np[i:i + bsz]).to(dev).permute(0, 3, 1, 2)
                kl, pl = model(augment(xb, False), Se[i:i + bsz].to(dev))
                out_k.append(kl.float().softmax(1).cpu())
                out_p.append(pl.float().softmax(1).cpu())
        model.train()
        return torch.cat(out_k), torch.cat(out_p)

    model.train()
    ls = 0.0
    for step in range(steps):
        idx = torch.multinomial(w, bs, replacement=True)
        xb = augment(Xg[idx])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            kl, pl = model(xb, S[idx] * torch.empty(bs, 2, device=dev).uniform_(0.98, 1.02))
            loss = F.cross_entropy(kl.float(), y[idx], label_smoothing=0.03)
            if (yp[idx] >= 0).any():
                loss = loss + 0.5 * F.cross_entropy(pl.float(), yp[idx], ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        ls = 0.98 * ls + 0.02 * float(loss) if step else float(loss)
        if step % 500 == 0 or step == steps - 1:
            print(f"[kitnet] step {step} loss {ls:.4f} {time.time() - t0:.0f}s", flush=True)
    pk, pp = evaluate(Xh, yh, yph, Sh)
    return {"model": model, "pk": pk, "pp": pp, "meta": meta, "meta_h": meta_h, "yh": yh, "yph": yph,
            "n_train": len(meta), "seconds": time.time() - t0}


def report(pk, pp, meta_h, yh, yph, KN) -> dict:
    import torch
    nk = len(KN.KITS)
    pred14 = pk.argmax(1)
    pred13 = pk[:, :nk].argmax(1)
    occl = torch.tensor([bool(m.get("occluded")) for m in meta_h])
    ambi = torch.tensor([bool(m.get("ambiguous")) for m in meta_h])
    vis_ok = ~occl & ~ambi
    part = (yh < nk) & vis_ok                     # main metric: parts with >= VIS_PART of the body visible
    occ_stats = {"n_occluded": int((occl & (yh < nk)).sum()), "n_ambiguous": int((ambi & (yh < nk)).sum()),
                 "occluded_pred_none": float((pred14[occl & (yh < nk)] == nk).float().mean()) if (occl & (yh < nk)).any() else None,
                 "ambiguous_acc13": float((pred13[ambi] == yh[ambi]).float().mean()) if ambi.any() else None,
                 "ambiguous_pred_none": float((pred14[ambi] == nk).float().mean()) if ambi.any() else None,
                 "all_parts_acc13": float((pred13[yh < nk] == yh[yh < nk]).float().mean())}
    per = {}
    for i, k in enumerate(KN.KITS):
        m = (yh == i) & vis_ok
        if m.any():
            per[k] = {"n": int(m.sum()), "acc13": float((pred13[m] == i).float().mean()),
                      "acc14": float((pred14[m] == i).float().mean()),
                      "p_none": float((pred14[m] == nk).float().mean())}
    none = yh == nk
    conf = torch.zeros(nk + 1, nk + 1, dtype=torch.long)
    for a, b in zip(yh.tolist(), pred14.tolist()):
        conf[a, b] += 1
    pose_ok = (yph >= 0)
    strata = {}
    for name, f in (("touch", lambda m: bool(m.get("touch"))), ("eval_profile", lambda m: m.get("profile") == "eval"),
                    ("cam_h 0.15-0.30", lambda m: 0.15 <= m["cam_h"] < 0.30),
                    ("cam_h<0.15", lambda m: m["cam_h"] < 0.15), ("cam_h>=0.30", lambda m: m["cam_h"] >= 0.30),
                    ("seated", lambda m: bool(m.get("seated"))), ("valid<0.8", lambda m: m["valid"] < 0.8)):
        sel = torch.tensor([f(m) for m in meta_h]) & part
        if sel.any():
            strata[name] = {"n": int(sel.sum()), "acc13": float((pred13[sel] == yh[sel]).float().mean())}
    # detector baseline on the same crops: the wrist box class matched to the part ("miss" = wrong)
    det = {}
    for m in meta_h:
        if not m["none"] and not m.get("occluded") and not m.get("ambiguous"):
            det.setdefault(m["kit"], []).append(m.get("det") == m["kit"])
    # the hover / follow-up re-look regime (camera < 0.30 m above the support plane): where the estimator calls it
    hov = torch.tensor([m["cam_h"] < 0.30 for m in meta_h]) & part
    per_hover = {k: {"n": int((hov & (yh == i)).sum()),
                     "acc13": float((pred13[hov & (yh == i)] == i).float().mean())}
                 for i, k in enumerate(KN.KITS) if (hov & (yh == i)).any()}
    # KitNet on exactly the crops where the outline / keypoint measurement produced a reading
    gsel = torch.tensor([bool(m.get("geom_m")) and not m["none"] for m in meta_h]) & vis_ok
    kit_on_geom = {k: [float((pred13[gsel & (yh == i)] == i).float().mean()), int((gsel & (yh == i)).sum())]
                   for i, k in enumerate(KN.KITS) if (gsel & (yh == i)).any()}
    # confident-subset accuracy (what the integration acts on: p > 0.9)
    pmax = pk[:, :nk].max(1).values
    conf_sel = part & (pmax > 0.9)
    return {
        "n_heldout": len(meta_h), "n_part": int(part.sum()), "n_none": int(none.sum()), "occlusion": occ_stats,
        "kit_acc13_all": float((pred13[part] == yh[part]).float().mean()),
        "kit_acc14_all": float((pred14[part] == yh[part]).float().mean()),
        "min_class_acc13": min(v["acc13"] for v in per.values()),
        "none_recall": float((pred14[none] == nk).float().mean()) if none.any() else None,
        "none_false_alarm_on_parts": float((pred14[part] == nk).float().mean()),
        "pose_acc": float((pp.argmax(1)[pose_ok] == yph[pose_ok]).float().mean()),
        "p>0.9": {"coverage": float(conf_sel.float().sum() / part.sum()),
                  "acc": float((pred13[conf_sel] == yh[conf_sel]).float().mean())},
        "per_class": per, "strata": strata,
        "hover_regime": {"n": int(hov.sum()), "acc13": float((pred13[hov] == yh[hov]).float().mean()),
                         "min_class_acc13": min(v["acc13"] for v in per_hover.values()), "per_class": per_hover},
        "kitnet_on_geom_subset": kit_on_geom,
        "det_baseline": {k: [float(np.mean(v)), len(v)] for k, v in sorted(det.items())},
        "confusion_rows_true_cols_pred": {"classes": list(KN.CLASSES), "m": conf.tolist()},
    }


def cpu_latency(model, KN, n=200, threads=2) -> dict:
    import torch
    m = KN.build_model()
    m.load_state_dict({k: v.float().cpu() for k, v in model.state_dict().items()})
    m.eval()
    torch.set_num_threads(threads)
    x = torch.rand(1, 3, KN.OUT, KN.OUT) * 255
    s = torch.rand(1, 2)
    ts = []
    with torch.inference_mode():
        for i in range(n + 20):
            t = time.perf_counter()
            m(x, s)
            if i >= 20:
                ts.append(time.perf_counter() - t)
    return {"threads": threads, "p50_ms": round(1000 * float(np.median(ts)), 2),
            "p95_ms": round(1000 * float(np.percentile(ts, 95)), 2)}


try:
    import modal
except ImportError:
    modal = None

if modal is not None:
    IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4", "**/.cache",
              "submission", "portal", "configs", "docs"]
    image = (modal.Image.debian_slim(python_version="3.12").apt_install("libglib2.0-0", "libgl1")
             .pip_install("torch==2.15.0", "torchvision==0.29.2", "numpy==2.5.5", "opencv-python-headless==5.1.0.95")
             .add_local_dir(str(ROOT / "rc"), "/repo/rc", ignore=IGNORE))
    vol = modal.Volume.from_name(os.environ.get("KN_VOLUME", "alex-det"))
    app = modal.App(os.environ.get("KN_APP", "alex-kitnet-train"), image=image)

    @app.function(gpu="H100", cpu=16.0, memory=98304, timeout=5400, volumes={"/vol": vol})
    def run(steps: int, bs: int, lr: float, tag: str, use_ne: bool, a49_weight: float) -> dict:
        import torch
        sys.path.insert(0, "/repo")
        from rc.perception import kitnet as KN
        r = train(steps, bs, lr, "/vol", use_ne=use_ne, a49_weight=a49_weight)
        rep = report(r["pk"], r["pp"], r["meta_h"], r["yh"], r["yph"], KN)
        tr_a49 = [m for m in r["meta"] if m["src"] == "a49"]
        rep["geom_baseline"] = geom_baseline(tr_a49, r["meta_h"], KN)
        rep["cpu_latency"] = [cpu_latency(r["model"], KN, threads=t) for t in (1, 2, 4)]
        rep.update({"n_train": r["n_train"], "train_seconds": round(r["seconds"]), "steps": steps, "bs": bs, "lr": lr,
                    "use_ne": use_ne, "a49_weight": a49_weight, "res_m_per_px": KN.RES, "input": KN.OUT})
        out = Path("/vol") / OUTW / tag
        out.mkdir(parents=True, exist_ok=True)
        sd = {k: v.float().cpu() for k, v in r["model"].state_dict().items()}
        torch.save({"state_dict": sd, "classes": list(KN.CLASSES), "poses": list(KN.POSES), "res": KN.RES,
                    "input": KN.OUT}, out / "kitnet.pt")
        torch.save({"pk": r["pk"], "pp": r["pp"]}, out / "heldout_probs.pt")
        with open(out / "heldout_meta.jsonl", "w") as f:
            for m in r["meta_h"]:
                f.write(json.dumps(m) + "\n")
        (out / "metrics.json").write_text(json.dumps(rep, indent=1))
        vol.commit()
        return rep

    @app.local_entrypoint()
    def main(steps: int = 8000, bs: int = 512, lr: float = 2e-3, tag: str = "v1", use_ne: bool = True,
             a49_weight: float = 2.0):
        rep = run.remote(steps, bs, lr, tag, use_ne, a49_weight)
        small = {k: v for k, v in rep.items() if k not in ("confusion_rows_true_cols_pred",)}
        print(json.dumps(small, indent=1))
