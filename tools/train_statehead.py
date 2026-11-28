"""Train + offline-gate the part-state head (statehead) on the gen_statehead_data shards (Modal, H100).

Model: ResNet-18 (ImageNet init) + a small FPN to a 32x32 heatmap per keypoint (head, tip, ctr, ax; soft-argmax =
integral regression), and a pooled head (+ 7 box / camera features) for kit (13), bolt class (4), nut / washer class
(3) and per-keypoint visibility. Input: the 128 px crop of a (jittered) mask box, built by
submission/fastener_v3/vlm_local/classical/statehead.py (single source of the crop geometry for training and runtime).

Offline gate (held-out 5 % of scenes, split val): bolt-class confusion (leaning vs standing), nut / washer class,
kit accuracy, and the 3-camera fused head / tip error in mm (true cameras, centre vote with a 6 mm cut).

    MODAL_PROFILE=naturefiaqueduct modal run tools/train_statehead.py::train --data sh_v1 --out sh_v1a --epochs 8
    MODAL_PROFILE=naturefiaqueduct modal run tools/train_statehead.py::gate --data sh_v1 --model sh_v1a
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import tarfile
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
SHP = ROOT / "submission" / "fastener_v3" / "vlm_local" / "classical"
VOL = modal.Volume.from_name("alex-statehead", create_if_missing=True)
GPU = os.environ.get("RC_SH_TRAIN_GPU", "H100")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.15.0", "torchvision==0.29.2")
    .pip_install("numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0", "scipy==1.18.1")
    .add_local_file(str(SHP / "statehead.py"), "/sh/statehead.py")
)
app = modal.App("alex-statehead-train")


# ------------------------------------------------------------------------------------------- data

def _extract(names: str, dst: Path) -> tuple[list, dict]:
    rows, frames = [], {}
    for nm in names.split(","):
        for sh in sorted(Path(f"/vol/shards/{nm}").glob("*.tar")):
            sub = dst / sh.stem
            sub.mkdir(parents=True, exist_ok=True)
            with tarfile.open(sh) as t:
                t.extractall(sub, filter="data")
            for ln in (sub / "rows.jsonl").read_text().splitlines():
                r = json.loads(ln)
                r["path"] = str(sub / "crops" / f"{r['id']}.jpg")
                rows.append(r)
            for ln in (sub / "frames.jsonl").read_text().splitlines():
                f = json.loads(ln)
                frames[f["fid"]] = f
    return rows, frames


def _targets(r: dict, aff_c, aff_t, S):
    """Keypoints in network-crop pixels + mask."""
    import numpy as np
    sc, oxc, oyc = aff_c
    st, oxt, oyt = aff_t
    kp = np.zeros((4, 2), np.float32)
    m = np.zeros(4, np.float32)
    vis = np.zeros(4, np.float32)
    want = (1, 1, 1, 0) if r["shape"] == "bolt" else (0, 0, 1, 1)
    for i, k in enumerate(("head", "tip", "ctr", "ax")):
        u, v = r[f"{k}_uv"]
        iu, iv = u / sc + oxc, v / sc + oyc
        tu, tv = (iu - oxt) * st, (iv - oyt) * st
        kp[i] = (tu, tv)
        vis[i] = 1.0 if r[f"{k}_vis"] == 2 else 0.0
        if want[i] and r[f"{k}_vis"] >= 1 and 0 <= tu < S.IN and 0 <= tv < S.IN:
            m[i] = 1.0
    return kp, m, vis


def degrade(x, rng):
    import cv2
    import numpy as np
    x = x.astype(np.float32)
    ops = [o for o in ("blur", "noise", "color", "exposure", "jpeg") if rng.random() < 0.4]
    if "blur" in ops:
        if rng.random() < 0.6:
            x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.4, 2.0))
        else:
            n = rng.choice([3, 5, 7])
            k = np.zeros((n, n), np.float32)
            k[n // 2, :] = 1.0 / n
            M = cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), rng.uniform(0, 180), 1.0)
            k = cv2.warpAffine(k, M, (n, n))
            x = cv2.filter2D(x, -1, k / max(k.sum(), 1e-6))
    if "exposure" in ops:
        x = 255.0 * np.power(np.clip(x * rng.uniform(0.7, 1.3) / 255.0, 0, 1), rng.uniform(0.7, 1.4))
    if "color" in ops:
        x = x * np.array([rng.uniform(0.88, 1.12) for _ in range(3)], np.float32)[None, None, :]
    if "noise" in ops:
        x = x + np.random.default_rng(rng.randrange(1 << 30)).normal(0.0, rng.uniform(2.0, 12.0), x.shape)
    x = np.clip(x, 0, 255).astype(np.uint8)
    if "jpeg" in ops:
        ok, enc = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(40, 90))])
        x = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)
    return x


class DS:
    def __init__(self, rows, train: bool):
        self.rows, self.train = rows, train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        import cv2
        import numpy as np
        import torch
        sys.path.insert(0, "/sh")
        import statehead as S
        r = self.rows[i]
        rng = random.Random((i * 7919 + int(time.time() * 1000)) if self.train else i)
        img = cv2.cvtColor(cv2.imread(r["path"]), cv2.COLOR_BGR2RGB)
        x0, y0, x1, y1 = r["box"]
        if self.train:                      # detector-box noise: shift +-10 %, per-side scale 0.85-1.2
            bw, bh = x1 - x0, y1 - y0
            cx = 0.5 * (x0 + x1) + rng.uniform(-0.1, 0.1) * bw
            cy = 0.5 * (y0 + y1) + rng.uniform(-0.1, 0.1) * bh
            bw *= rng.uniform(0.85, 1.2)
            bh *= rng.uniform(0.85, 1.2)
            x0, x1, y0, y1 = cx - bw / 2, cx + bw / 2, cy - bh / 2, cy + bh / 2
        box = (x0, y0, x1, y1)
        aff_c = tuple(r["crop"])
        aff_t = S.crop_affine(box)
        sc, oxc, oyc = aff_c
        st, oxt, oyt = aff_t
        M = np.array([[st / sc, 0, (oxc - oxt) * st], [0, st / sc, (oyc - oyt) * st]], np.float32)
        crop = cv2.warpAffine(img, M, (S.IN, S.IN), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        if self.train and rng.random() < 0.5:
            crop = degrade(crop, rng)
        w, h = r["img_wh"]
        feat = S.side_features(box, r["cam"], w, h)
        kp, m, vis = _targets(r, aff_c, aff_t, S)
        x = S.to_tensor_batch([crop])[0]
        kit = S.KITS.index(r["kit"]) if r["kit"] in S.KITS else -100
        bc = S.BOLT_CLS.index(r["cls"]) if r["shape"] == "bolt" else -100
        fc = S.FLAT_CLS.index(r["cls"]) if r["shape"] != "bolt" else -100
        return (torch.from_numpy(x), torch.from_numpy(feat), torch.tensor(kit), torch.tensor(bc), torch.tensor(fc),
                torch.from_numpy(kp), torch.from_numpy(m), torch.from_numpy(vis))


# ------------------------------------------------------------------------------------------- model

def build_model(pretrained: bool = True):
    import torch
    import torch.nn as nn
    import torchvision

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            r = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
            self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
            self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
            C = 128
            self.lat = nn.ModuleList([nn.Conv2d(c, C, 1) for c in (64, 128, 256, 512)])
            self.smooth = nn.Sequential(nn.Conv2d(C, C, 3, padding=1), nn.BatchNorm2d(C), nn.ReLU(inplace=True),
                                        nn.Conv2d(C, C, 3, padding=1), nn.BatchNorm2d(C), nn.ReLU(inplace=True))
            self.hm = nn.Conv2d(C, 4, 1)
            self.fc = nn.Sequential(nn.Linear(512 + 7, 256), nn.ReLU(inplace=True), nn.Dropout(0.1))
            self.kit = nn.Linear(256, 13)
            self.bcls = nn.Linear(256, 4)
            self.fcls = nn.Linear(256, 3)
            self.vis = nn.Linear(256, 4)
            g = (torch.arange(32, dtype=torch.float32) + 0.5) * (128.0 / 32.0)
            self.register_buffer("gx", g.view(1, 1, 1, 32).expand(1, 1, 32, 32).reshape(1, 1, 1024).clone())
            self.register_buffer("gy", g.view(1, 1, 32, 1).expand(1, 1, 32, 32).reshape(1, 1, 1024).clone())

        def forward(self, x, f):
            c1 = self.l1(self.stem(x))
            c2 = self.l2(c1)
            c3 = self.l3(c2)
            c4 = self.l4(c3)
            p = self.lat[3](c4)
            p = nn.functional.interpolate(p, size=c3.shape[-2:], mode="nearest") + self.lat[2](c3)
            p = nn.functional.interpolate(p, size=c2.shape[-2:], mode="nearest") + self.lat[1](c2)
            p = nn.functional.interpolate(p, size=c1.shape[-2:], mode="nearest") + self.lat[0](c1)
            hm = self.hm(self.smooth(p)).flatten(2)               # (N, 4, 1024)
            pr = torch.softmax(hm.float(), dim=2)
            kx = (pr * self.gx).sum(2)
            ky = (pr * self.gy).sum(2)
            kp = torch.stack([kx, ky], 2)
            z = self.fc(torch.cat([c4.mean((2, 3)), f], 1))
            return self.kit(z), self.bcls(z), self.fcls(z), kp, torch.sigmoid(self.vis(z))

    return Net()


# ------------------------------------------------------------------------------------------- training

def _weights(rows):
    from collections import Counter
    key = [(r["shape"], r["cls"]) for r in rows]
    c = Counter(key)
    return [1.0 / math.sqrt(c[k]) for k in key]


@app.function(image=image, gpu=GPU, cpu=32.0, memory=98304, timeout=4 * 3600, volumes={"/vol": VOL})
def train_remote(data: str, out: str, epochs: int = 8, batch: int = 512, lr: float = 2e-3,
                 samples_per_epoch: int = 0, init: str = "") -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F
    t0 = time.time()
    rows, _ = _extract(data, Path("/tmp/data"))
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    print(f"[train] {len(tr)} train / {len(va)} val crops, extract {time.time() - t0:.0f}s", flush=True)
    dev = torch.device("cuda")
    model = build_model(pretrained=not init)
    if init:                                  # fine-tune from an earlier head (same architecture)
        model.load_state_dict(torch.load(f"/vol/weights/{init}/statehead_state.pt", map_location="cpu"))
    model = model.to(dev).to(memory_format=torch.channels_last)
    n_ep = samples_per_epoch or len(tr)
    sampler = torch.utils.data.WeightedRandomSampler(_weights(tr), n_ep, replacement=True)
    dl = torch.utils.data.DataLoader(DS(tr, True), batch_size=batch, sampler=sampler, num_workers=30,
                                     pin_memory=True, drop_last=True, persistent_workers=True, prefetch_factor=4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total = epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=0.05)
    step = 0
    for ep in range(epochs):
        model.train()
        agg = np.zeros(6)
        for x, f, kit, bc, fc, kp, m, vis in dl:
            x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
            f, kit, bc, fc = f.to(dev), kit.to(dev), bc.to(dev), fc.to(dev)
            kp, m, vis = kp.to(dev), m.to(dev), vis.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o_kit, o_b, o_f, o_kp, o_vis = model(x, f)
            l_kit = F.cross_entropy(o_kit.float(), kit, ignore_index=-100)
            l_b = F.cross_entropy(o_b.float(), bc, ignore_index=-100) if (bc >= 0).any() else o_b.sum() * 0
            l_f = F.cross_entropy(o_f.float(), fc, ignore_index=-100) if (fc >= 0).any() else o_f.sum() * 0
            err = (o_kp.float() - kp).abs().sum(2)                 # px in the 128 crop
            l_kp = (err * m).sum() / m.sum().clamp(min=1) * 0.1
            l_vis = F.binary_cross_entropy(o_vis.float().clamp(1e-4, 1 - 1e-4), vis)
            loss = l_kit + l_b + l_f + l_kp + 0.2 * l_vis
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            step += 1
            agg += np.array([loss.item(), l_kit.item(), l_b.item(), l_f.item(), l_kp.item() * 10, 1])
            if step % 200 == 0:
                a = agg / agg[5]
                print(f"[train] ep {ep} step {step}/{total} loss {a[0]:.3f} kit {a[1]:.3f} bolt {a[2]:.3f} "
                      f"flat {a[3]:.3f} kp_px {a[4]:.2f} {time.time() - t0:.0f}s", flush=True)
                agg[:] = 0
        q = _quick_val(model, va, dev)
        print(f"[train] epoch {ep} val {json.dumps(q)}", flush=True)
    dst = Path(f"/vol/weights/{out}/perception")
    dst.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), dst.parent / "statehead_state.pt")
    model.eval().float()
    ex = (torch.zeros(2, 3, 128, 128, device=dev), torch.zeros(2, 7, device=dev))
    ts = torch.jit.trace(model, ex)
    ts = ts.cpu()
    ts.save(str(dst / "statehead.ts"))
    meta = {"data": data, "init": init, "epochs": epochs, "batch": batch, "lr": lr, "train": len(tr), "val": len(va),
            "in": 128, "kits": list(__import__("statehead").KITS) if "/sh" in sys.path else None,
            "seconds": round(time.time() - t0), "val_quick": q}
    (dst / "statehead.json").write_text(json.dumps(meta, indent=1))
    VOL.commit()
    return meta


def _predict(model, rows, dev, bs=1024):
    import torch
    out = []
    dl = torch.utils.data.DataLoader(DS(rows, False), batch_size=bs, num_workers=30, shuffle=False)
    model.eval()
    with torch.inference_mode():
        for x, f, kit, bc, fc, kp, m, vis in dl:
            x = x.to(dev).to(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(x, f.to(dev))
            out.append([t.float().cpu() for t in o] + [kp, m])
    return [torch.cat([o[i] for o in out]) for i in range(7)]


def _quick_val(model, va, dev) -> dict:
    import numpy as np
    sub = va[:: max(1, len(va) // 30000)]
    o_kit, o_b, o_f, o_kp, o_vis, kp, m = _predict(model, sub, dev)
    sys.path.insert(0, "/sh")
    import statehead as S
    kit = np.array([S.KITS.index(r["kit"]) for r in sub])
    bc = np.array([S.BOLT_CLS.index(r["cls"]) if r["shape"] == "bolt" else -1 for r in sub])
    fc = np.array([S.FLAT_CLS.index(r["cls"]) if r["shape"] != "bolt" else -1 for r in sub])
    pk, pb, pf = o_kit.argmax(1).numpy(), o_b.argmax(1).numpy(), o_f.argmax(1).numpy()
    err = ((o_kp - kp).norm(dim=2) * m).sum() / m.sum()
    lean = bc == 2
    return {"kit_acc": round(float((pk == kit).mean()), 4), "bolt_acc": round(float((pb == bc)[bc >= 0].mean()), 4),
            "lean_acc": round(float((pb == bc)[lean].mean()), 4) if lean.any() else None,
            "flat_acc": round(float((pf == fc)[fc >= 0].mean()), 4), "kp_px128": round(float(err), 2)}


@app.local_entrypoint()
def train(data: str = "sh_v1", out: str = "sh_v1a", epochs: int = 8, batch: int = 512, lr: float = 2e-3,
          samples_per_epoch: int = 0, init: str = ""):
    print(json.dumps(train_remote.remote(data, out, epochs, batch, lr, samples_per_epoch, init), indent=1))


# ------------------------------------------------------------------------------------------- offline gate

@app.function(image=image, gpu=GPU, cpu=32.0, memory=65536, timeout=2 * 3600, volumes={"/vol": VOL})
def gate_remote(data: str, model_name: str) -> dict:
    import numpy as np
    import torch
    from collections import Counter, defaultdict
    sys.path.insert(0, "/sh")
    import statehead as S
    rows, frames = _extract(data, Path("/tmp/data"))
    va = [r for r in rows if r["split"] == "val"]
    dev = torch.device("cuda")
    model = build_model(pretrained=False).to(dev)
    model.load_state_dict(torch.load(f"/vol/weights/{model_name}/statehead_state.pt", map_location=dev))
    model = model.to(memory_format=torch.channels_last)
    o_kit, o_b, o_f, o_kp, o_vis, kp, m = _predict(model, va, dev)
    res: dict = {"n_val_crops": len(va)}
    # per-crop classes
    conf_b, conf_f, kit_ok = Counter(), Counter(), defaultdict(lambda: [0, 0])
    conf_nut = Counter()
    for i, r in enumerate(va):
        if r["shape"] == "bolt":
            conf_b[(r["cls"], S.BOLT_CLS[int(o_b[i].argmax())])] += 1
        else:
            conf_f[(r["shape"], r["cls"], S.FLAT_CLS[int(o_f[i].argmax())])] += 1
            if r["shape"] == "nut":
                v = "wrist" if r["cam"] == "wrist" else "side"
                t = "s0" if r["frame"] in ("c00", "s0000") else "late"
                conf_nut[(r["kit"], v, t, r["profile"] == "cap", r["cls"], S.FLAT_CLS[int(o_f[i].argmax())])] += 1
        k = (r["kit"], "wrist" if r["cam"] == "wrist" else "side", "late" if r["frame"] not in ("c00", "s0000") else "s0")
        kit_ok[k][0] += int(S.KITS[int(o_kit[i].argmax())] == r["kit"])
        kit_ok[k][1] += 1
    res["bolt_confusion"] = {f"{a}->{b}": n for (a, b), n in sorted(conf_b.items())}
    res["flat_confusion"] = {f"{s}:{a}->{b}": n for (s, a, b), n in sorted(conf_f.items())}
    res["nut_state_by_kit"] = {"/".join(str(x) for x in k): n for k, n in sorted(conf_nut.items())}
    res["kit_acc"] = {"/".join(k): [round(v[0] / v[1], 3), v[1]] for k, v in sorted(kit_ok.items())}
    lean = [(a, b, n) for (a, b), n in conf_b.items() if a == "leaning"]
    res["leaning_acc"] = round(sum(n for a, b, n in lean if b == "leaning") / max(1, sum(n for *_, n in lean)), 4)
    st = [(a, b, n) for (a, b), n in conf_b.items() if a == "standing"]
    res["standing_acc"] = round(sum(n for a, b, n in st if b == "standing") / max(1, sum(n for *_, n in st)), 4)
    err = ((o_kp - kp).norm(dim=2) * m)
    res["kp_px128_med"] = [round(float(err[:, j][m[:, j] > 0].median()), 2) if (m[:, j] > 0).any() else None
                           for j in range(4)]

    # fused 3-camera head / tip (static parts, frames with >= 2 views of the part)
    def ray(cam, u, v):
        K, T = np.asarray(cam["K"]), np.asarray(cam["T"])
        fpx = K[0, 0]
        d = np.array([(u - cam["w"] / 2) / fpx, -(v - cam["h"] / 2) / fpx, -1.0])
        dw = T[:3, :3] @ d
        return T[:3, 3], dw / np.linalg.norm(dw)

    groups = defaultdict(list)
    for i, r in enumerate(va):
        groups[(r["fid"], r["part"])].append(i)
    errs = defaultdict(list)
    for (fid, part), idx in groups.items():
        fr = frames.get(fid)
        if fr is None or part in fr.get("held", []) or part not in fr["parts"] or len(idx) < 2:
            continue
        tr_ = fr["parts"][part]
        r0 = va[idx[0]]
        tag = ("s0" if r0["frame"] in ("c00", "s0000") else "late") + ("_cap" if r0["profile"] == "cap" else "")
        keys = (("head", 0), ("tip", 1)) if r0["shape"] == "bolt" else (("pos", 2),)
        for name, j in keys:
            rays = []
            for i in idx:
                r = va[i]
                s, ox, oy = S.crop_affine(r["box"])
                u, v = float(o_kp[i, j, 0]) / s + ox, float(o_kp[i, j, 1]) / s + oy
                o, d = ray(fr["cams"][r["cam"]], u, v)
                rays.append((o, d, float(o_vis[i, j]) + 0.1))
            p, nk = S.fuse_point(rays, 0.006)
            if p is None:
                errs[(r0["shape"], name, tag, "fail")].append(1)
                continue
            errs[(r0["shape"], name, tag, "mm")].append(1000 * float(np.linalg.norm(p - np.asarray(tr_[name]))))
    res["fused"] = {}
    for k, v in sorted(errs.items()):
        if k[3] == "mm":
            a = np.array(v)
            nf = len(errs.get((k[0], k[1], k[2], "fail"), []))
            res["fused"]["/".join(k[:3])] = {"n": len(a), "med": round(float(np.median(a)), 2),
                                            "p90": round(float(np.percentile(a, 90)), 2), "fail": nf,
                                            "lt5": round(float((a < 5).mean()), 3)}
    return res


@app.local_entrypoint()
def gate(data: str = "sh_v1", model: str = "sh_v1a", out: str = ""):
    r = gate_remote.remote(data, model)
    if out:
        Path(out).write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))
