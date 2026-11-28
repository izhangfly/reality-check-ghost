"""seatcheck_v1 data generator, trainer and held-out report, on Modal.

Data (`gen`): truth-teacher rollouts on the current engine over the public tasks and the hidden-like stand-in packs
(hl1, v4, v3), 3 of 4 episodes on the public profile and 1 of 4 on the eval-like profile
(configs/champion_gate/standins/profiles/eval.json). The source reports itself as a camera source, so the teacher makes
its VERIFY look after every placement; at each one rc/seatcheck/capture.py snapshots the engine, perturbs the placed
part into 6-8 variants (as placed, seated, xy 2-20 mm, tilt 5-30 deg, on the rim, jammed partway, removed, an
adjacent-size decoy), labels each with the engine's own goal test and crops the wrist view around the seat. A
fraction of episodes also gets the FLUX texture bank (table/floor/walls; real-arm hedge, never in evals).

Splits are fixed at generation time (written into every label row):
    val_family  whole stand-in families never trained on (hl1 bolt_through / nut_pocket / part_tray, v4 multi*)
    val_seed    other tasks, seeds >= --val-seed-from (fresh seeds)
    train       the rest

    RC_ENGINE=<a4979fc>/engine MODAL_PROFILE=jellyfishbound modal run tools/gen_seatcheck.py::gen \
        --name seatcheck_v1 --episodes 3600 --gpus 3
    MODAL_PROFILE=jellyfishbound modal run tools/gen_seatcheck.py::train --name seatcheck_v1 --out seatcheck_v1
    MODAL_PROFILE=jellyfishbound modal run tools/gen_seatcheck.py::report --name seatcheck_v1 --model seatcheck_v1

Volume (RC_SC_VOLUME, default alex-det): /team-det/data/<name>/shards/*.tar (crops/<split>/<id>.jpg +
labels.jsonl), /team-det/weights/<out>/{seatcheck.pt, seatcheck.json, val_report.json}.
"""
from __future__ import annotations

import io
import json
import os
import random
import re
import sys
import tarfile
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ.get("RC_ENGINE", "/home/deploy/team/pack-new-1510/x/reality-check-practice/engine"))
HL1 = Path(os.environ.get("RC_PACK_HL1", "/home/deploy/team/wt-evalsuite/configs/fastener_tasks_hl1"))
V4 = Path(os.environ.get("RC_PACK_V4", "/home/deploy/team/wt-det/configs/fastener_tasks_v4"))
TEX_BANK = Path(os.environ.get("RC_TEXTURE_BANK", "/home/deploy/team/rc_store/textures/bank-v1"))
TEX_PY = Path(os.environ.get("RC_TEXTURE_PY", "/home/deploy/robotics_hack/fastseat/sim2real/textures.py"))
IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4", "notes", "portal"]
VOL = modal.Volume.from_name(os.environ.get("RC_SC_VOLUME", "alex-det"), create_if_missing=True)
BASE = "/vol/team-det"
# GPU list = Modal fallback order (EGL renders on any NVIDIA GPU); "none" = CPU containers with OSMesa
_G = os.environ.get("RC_SC_GPU", "L40S,L4,A10G")
GPU = None if _G.lower() in ("none", "cpu", "") else (_G.split(",") if "," in _G else _G)
GL = "egl" if GPU else "osmesa"
PROCS = int(os.environ.get("RC_SC_PROCS", "8"))

render_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                 "scipy==1.18.1", "pyyaml==6.0.4")
    .env({"RC_ENGINE": "/engine", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "1", "MUJOCO_GL": GL,
          "PYOPENGL_PLATFORM": GL})
    .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
    .add_local_dir(str(HL1), "/packs/hl1", ignore=IGNORE)
    .add_local_dir(str(V4), "/packs/v4", ignore=IGNORE)
    .add_local_dir(str(TEX_BANK), "/tex/bank", ignore=IGNORE + ["sheets", "*.log"])
    .add_local_file(str(TEX_PY), "/tex/textures.py")
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)
train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.15.0", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0")
    .add_local_dir(str(ROOT / "rc" / "seatcheck"), "/repo/rc/seatcheck", ignore=IGNORE)
)
app = modal.App(os.environ.get("RC_SC_APP", "alex-seatcheck"))

PUBLIC = ("bolt_to_tray", "bolt_and_nut_to_fixture")
HELD_FAMILIES = {"hl1:bolt_through", "hl1:nut_pocket", "hl1:part_tray", "v4:multi"}


def family(pack: str, task: str) -> str:
    """Task family: hl1 'tr012_bolt_bore' -> hl1:bolt_bore; v4 'v4_44_multi2o_0' -> v4:multi; else pack:task."""
    if pack == "hl1":
        return "hl1:" + re.sub(r"^[a-z]+\d+_", "", task)
    if pack == "v4":
        f = re.sub(r"_\d+$", "", re.sub(r"^v4_\d+_", "", task))
        return "v4:" + ("multi" if f.startswith("multi") else f.split("_")[0])
    return f"{pack}:{task}"


# ------------------------------------------------------------------------------------------- render side
_W: dict = {}


def _setup(tex_p: float) -> None:
    for p in ("/repo", "/repo/tools", "/tex"):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir("/repo")
    from eval_fastener import limit_threads
    from fastener_pack import register_pack
    limit_threads()
    for pk in ("configs/fastener_tasks_v3", "/packs/hl1", "/packs/v4"):
        register_pack(pk)
    from rc_engine.tasks import variation
    variation.load_eval_profile("configs/champion_gate/standins")
    from rc.sim.tabletop_env import TabletopCell
    cell = TabletopCell(render=False)
    cell.max_envs = 1
    _W["cell"] = cell
    _W["tex"] = None
    if tex_p > 0:
        try:
            from textures import TextureRandomizer
            _W["tex"] = TextureRandomizer("/tex/bank", p=1.0, salt="seatcheck-v1")
        except Exception as exc:  # noqa: BLE001
            print(f"[setup] no texture bank: {exc!r}", flush=True)


def _one(job: dict) -> dict:
    """One rollout with captures. Returns {'rows': [...], 'jpgs': {id: bytes}, 'ep': {...}}."""
    import numpy as np
    from PIL import Image
    from rc.seatcheck.capture import SeatCapture, rollout
    cell = _W["cell"]
    task, seed, profile, tex = job["task"], int(job["seed"]), job["profile"], bool(job.get("tex"))
    rows, jpgs = [], {}

    def sink(c):
        cid = f"{task}_{seed}_{c.meta['event']}_{c.meta['vi']}"
        buf = io.BytesIO()
        Image.fromarray(c.img).save(buf, format="JPEG", quality=95)
        jpgs[cid] = buf.getvalue()
        rows.append({"id": cid, "label": c.label, "variant": c.variant, "kind": c.kind, "split": job["split"],
                     "family": job["family"], "profile": profile, "tex": tex, **c.meta})

    tr = _W["tex"] if tex else None
    env = cell._get(task)
    env.profile = profile
    if tr is not None:
        _orig_reset = cell.reset

        def _reset(*a, **k):                     # textures go on right after the engine reset (visual only)
            o = _orig_reset(*a, **k)
            tr.apply(cell.env, seed)
            return o
        cell.reset = _reset
    cap = SeatCapture(cell, sink, np.random.default_rng(seed * 7 + 1), tag={"task": task, "seed": seed})
    cap_box = {"c": cap}
    t0 = time.time()
    try:
        r = rollout(cell, task, seed, cap)
        err = r.get("error")
    except Exception as exc:  # noqa: BLE001
        r, err = {}, f"{type(exc).__name__}: {exc}"
    finally:
        if tr is not None:
            cell.reset = _orig_reset
            try:
                tr.restore(cell.env)
            except Exception:  # noqa: BLE001
                pass
    cap = cap_box.get("c")
    ep = {"task": task, "seed": seed, "profile": profile, "tex": tex, "split": job["split"], "family": job["family"],
          "success": bool(r.get("success")), "score": float(r.get("score", 0.0)), "steps": r.get("steps"),
          "goals_met": r.get("goals_met"), "error": err, "events": cap.n_events if cap else 0,
          "counts": cap.counts if cap else [0, 0, 0], "cap_errors": (cap.errors[:3] if cap else []),
          "wall_s": round(time.time() - t0, 1)}
    return {"rows": rows, "jpgs": jpgs, "ep": ep}


def _worker(jobs: list, tex_p: float, q) -> None:
    _setup(tex_p)
    for job in jobs:
        try:
            q.put(_one(job))
        except Exception as exc:  # noqa: BLE001
            q.put({"rows": [], "jpgs": {}, "ep": {**job, "error": f"worker: {exc!r}"}})
    q.put(None)


@app.function(image=render_image, gpu=GPU, cpu=float(2 * PROCS), memory=4096 * PROCS, timeout=4 * 3600,
              volumes={"/vol": VOL}, max_containers=int(os.environ.get("RC_SC_MAXC", "10")), retries=0)
def render_shard(name: str, shard: str, jobs: list, tex_p: float) -> dict:
    """One GPU container: PROCS spawn workers (each its own engine + EGL context) over `jobs`, one tar out."""
    import multiprocessing as mp
    import shutil
    import tempfile
    t0 = time.time()
    ctx = mp.get_context("spawn")
    q = ctx.Queue(maxsize=64)
    parts = [jobs[i::PROCS] for i in range(PROCS)]
    procs = [ctx.Process(target=_worker, args=(p, tex_p, q), daemon=True) for p in parts if p]
    for p in procs:
        p.start()
    local = Path(tempfile.mkdtemp()) / f"{shard}.tar"
    eps, n_rows, done, counts = [], 0, 0, [0, 0, 0]
    out_dir = Path(f"{BASE}/data/{name}/shards")
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(local, "w") as tar:
        lab = io.StringIO()
        while done < len(procs):
            r = q.get()
            if r is None:
                done += 1
                continue
            eps.append(r["ep"])
            for row in r["rows"]:
                data = r["jpgs"][row["id"]]
                ti = tarfile.TarInfo(f"crops/{row['split']}/{row['id']}.jpg")
                ti.size = len(data)
                tar.addfile(ti, io.BytesIO(data))
                lab.write(json.dumps(row, default=str) + "\n")
                counts[row["label"]] += 1
                n_rows += 1
            if len(eps) % 25 == 0:
                print(f"[{shard}] {len(eps)}/{len(jobs)} eps, {n_rows} crops {counts}, {time.time() - t0:.0f}s",
                      flush=True)
        for nm, text in (("labels.jsonl", lab.getvalue()), ("episodes.jsonl",
                                                             "".join(json.dumps(e, default=str) + "\n" for e in eps))):
            b = text.encode()
            ti = tarfile.TarInfo(nm)
            ti.size = len(b)
            tar.addfile(ti, io.BytesIO(b))
    for p in procs:
        p.join(timeout=30)
    shutil.copy2(local, out_dir / f"{shard}.tar")
    VOL.commit()
    errs = [e for e in eps if e.get("error")]
    return {"shard": shard, "episodes": len(eps), "crops": n_rows, "counts": counts, "ep_errors": len(errs),
            "err_examples": [e.get("error") for e in errs[:3]],
            "success": sum(bool(e.get("success")) for e in eps), "seconds": round(time.time() - t0)}


def _packs() -> dict:
    sys.path.insert(0, str(ROOT))
    from tools.fastener_pack import pack_ids
    return {"public": list(PUBLIC), "hl1": pack_ids(HL1), "v4": pack_ids(V4),
            "v3": pack_ids(ROOT / "configs/fastener_tasks_v3")}


def plan_jobs(episodes: int, seed0: int, seed_end: int, val_seed_from: int, eval_every: int, tex_p: float,
              mix: dict, rng: random.Random) -> list:
    packs = _packs()
    keys = list(mix)
    w = [mix[k] for k in keys]
    jobs = []
    n_fresh = max(1, int(0.12 * episodes))          # the last 12 % of jobs: fresh seeds (val_seed split)
    for i in range(episodes):
        seed = seed0 + i if i < episodes - n_fresh else val_seed_from + (i - (episodes - n_fresh))
        if seed > seed_end or (i < episodes - n_fresh and seed >= val_seed_from):
            raise ValueError(f"seed range exhausted at job {i}")
        pk = rng.choices(keys, w)[0]
        task = rng.choice(packs[pk])
        fam = family(pk, task)
        split = "val_family" if fam in HELD_FAMILIES else ("val_seed" if seed >= val_seed_from else "train")
        jobs.append({"task": task, "seed": seed, "pack": pk, "family": fam, "split": split,
                     "profile": "eval" if eval_every and (i % eval_every == eval_every - 1) else "public",
                     "tex": rng.random() < tex_p})
    return jobs


@app.local_entrypoint()
def gen(name: str = "seatcheck_v1", episodes: int = 3600, gpus: int = 3, shards_per_gpu: int = 2,
        seed0: int = 980000, seed_end: int = 984999, val_seed_from: int = 984400, eval_every: int = 4,
        tex_p: float = 0.3, mix: str = "public:0.2,hl1:0.4,v4:0.25,v3:0.15", only_shards: str = ""):
    rng = random.Random(seed0)
    mixd = {k: float(v) for k, v in (x.split(":") for x in mix.split(","))}
    # seeds >= val_seed_from are the fresh-seed split: put the last jobs there
    jobs = plan_jobs(episodes, seed0, seed_end, val_seed_from, eval_every, tex_p, mixd, rng)
    nshard = gpus * shards_per_gpu
    shards = [(name, f"sc_{k:03d}", jobs[k::nshard], tex_p) for k in range(nshard)]
    if only_shards:
        keep = set(only_shards.split(","))
        shards = [s for s in shards if s[1] in keep]
    from collections import Counter
    print(f"[gen] {len(jobs)} episodes in {len(shards)} shards x {PROCS} procs on {GPU}; splits "
          f"{dict(Counter(j['split'] for j in jobs))}; profiles {dict(Counter(j['profile'] for j in jobs))}; "
          f"packs {dict(Counter(j['pack'] for j in jobs))} -> {VOL.name if hasattr(VOL, 'name') else 'vol'}:"
          f"/team-det/data/{name}/shards", flush=True)
    t0 = time.time()
    tot = {"episodes": 0, "crops": 0, "counts": [0, 0, 0], "ep_errors": 0, "success": 0}
    for r in render_shard.starmap(shards, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            print(f"[gen] shard error {r!r}", flush=True)
            continue
        print(f"[gen] {json.dumps(r)}", flush=True)
        for k in ("episodes", "crops", "ep_errors", "success"):
            tot[k] += r[k]
        tot["counts"] = [a + b for a, b in zip(tot["counts"], r["counts"])]
    tot["seconds"] = round(time.time() - t0)
    print("[gen] TOTAL " + json.dumps(tot), flush=True)


# ------------------------------------------------------------------------------------------- training
def _load(name: str):
    """All shards of data/<name> (comma list) -> (uint8 N x 192 x 192 x 3, rows)."""
    import cv2
    import numpy as np
    imgs, rows = [], []
    for nm in name.split(","):
        for sh in sorted(Path(f"{BASE}/data/{nm}/shards").glob("*.tar")):
            with tarfile.open(sh) as t:
                mem = {m.name: m for m in t.getmembers()}
                if "labels.jsonl" not in mem:
                    continue
                for line in t.extractfile(mem["labels.jsonl"]).read().decode().splitlines():
                    row = json.loads(line)
                    key = f"crops/{row['split']}/{row['id']}.jpg"
                    if key not in mem:
                        continue
                    buf = np.frombuffer(t.extractfile(mem[key]).read(), np.uint8)
                    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]
                    imgs.append(img)
                    rows.append(row)
    return np.stack(imgs), rows


def _gpu_aug(x, gen, deg_p: float = 0.2, jitter_px: float = 10.0, rot_deg: float = 25.0, scale: float = 0.1):
    """Batch on the GPU: random affine (shift +-jitter_px of the 128 window, rotation, scale) from the 192 store crop
    to 128, colour/brightness/contrast jitter, and with p=deg_p a degradation (noise / blur)."""
    import math as m
    import torch
    import torch.nn.functional as F
    n = x.shape[0]
    dev = x.device
    ang = (torch.rand(n, device=dev, generator=gen) * 2 - 1) * m.radians(rot_deg)
    sc = 1 + (torch.rand(n, device=dev, generator=gen) * 2 - 1) * scale
    s = (128.0 / 192.0) * sc                                     # sample the central 128/192 window
    tx = (torch.rand(n, device=dev, generator=gen) * 2 - 1) * jitter_px / 96.0
    ty = (torch.rand(n, device=dev, generator=gen) * 2 - 1) * jitter_px / 96.0
    theta = torch.stack([torch.stack([s * torch.cos(ang), -s * torch.sin(ang), tx], 1),
                         torch.stack([s * torch.sin(ang), s * torch.cos(ang), ty], 1)], 1)
    grid = F.affine_grid(theta, (n, 3, 128, 128), align_corners=False)
    y = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    gain = 1 + (torch.rand(n, 3, 1, 1, device=dev, generator=gen) * 2 - 1) * 0.12
    bright = 1 + (torch.rand(n, 1, 1, 1, device=dev, generator=gen) * 2 - 1) * 0.25
    y = y * gain * bright
    mu = y.mean((1, 2, 3), keepdim=True)
    con = 1 + (torch.rand(n, 1, 1, 1, device=dev, generator=gen) * 2 - 1) * 0.2
    y = (y - mu) * con + mu
    deg = torch.rand(n, device=dev, generator=gen) < deg_p
    if deg.any():
        idx = deg.nonzero().squeeze(1)
        z = y[idx]
        k = 7
        sig = 0.5 + torch.rand(len(idx), device=dev, generator=gen) * 2.0
        r = torch.arange(k, device=dev, dtype=torch.float32) - k // 2
        g1 = torch.exp(-(r[None] ** 2) / (2 * sig[:, None] ** 2))
        g1 = g1 / g1.sum(1, keepdim=True)
        blur = torch.rand(len(idx), device=dev, generator=gen) < 0.5
        if blur.any():
            zb = z[blur]
            kb = g1[blur]
            B = zb.shape[0]
            zz = zb.reshape(1, B * 3, 128, 128)
            kh = kb.repeat_interleave(3, 0)[:, None, None, :]
            kv = kb.repeat_interleave(3, 0)[:, None, :, None]
            zz = F.conv2d(F.pad(zz, (k // 2, k // 2, 0, 0), mode="reflect"), kh, groups=B * 3)
            zz = F.conv2d(F.pad(zz, (0, 0, k // 2, k // 2), mode="reflect"), kv, groups=B * 3)
            z[blur] = zz.reshape(B, 3, 128, 128)
        noise = torch.rand(len(idx), 1, 1, 1, device=dev, generator=gen) * 12.0 + 2.0
        z = z + torch.randn(z.shape, device=dev, generator=gen) * noise * (torch.rand(len(idx), 1, 1, 1, device=dev, generator=gen) < 0.6)
        y[idx] = z
    return y.clamp(0, 255)


def _metrics(p, y, rows) -> dict:
    """p: N x 3 probs, y: labels. Seated-vs-not AUC on p_seated; the decision rates at the runtime thresholds."""
    import numpy as np
    ps = p[:, 0]
    pos = y == 0
    neg = ~pos
    order = np.argsort(-ps, kind="mergesort")
    tp = np.cumsum(pos[order])
    fp = np.cumsum(neg[order])
    auc = float(np.trapezoid(tp / max(pos.sum(), 1), fp / max(neg.sum(), 1))) if pos.any() and neg.any() else float("nan")
    acc = float((p.argmax(1) == y).mean())
    out = {"n": int(len(y)), "n_seated": int(pos.sum()), "n_not": int(neg.sum()),
           "class_counts": [int((y == k).sum()) for k in range(3)], "auc_seated": round(auc, 4),
           "acc3": round(acc, 4)}
    for hi, lo in ((0.9, 0.1), (0.95, 0.05)):
        acc_m = ps > hi
        ret_m = ps < lo
        out[f"@{hi}"] = {
            "false_accept_rate": round(float((acc_m & neg).sum() / max(neg.sum(), 1)), 4),     # P(accept | not seated)
            "accept_precision": round(float((acc_m & pos).sum() / max(acc_m.sum(), 1)), 4),   # P(seated | accept)
            "accept_coverage": round(float((acc_m & pos).sum() / max(pos.sum(), 1)), 4),     # P(accept | seated)
            "false_retry_rate": round(float((ret_m & pos).sum() / max(pos.sum(), 1)), 4),    # P(retry | seated)
            "retry_coverage": round(float((ret_m & neg).sum() / max(neg.sum(), 1)), 4),      # P(retry | not seated)
        }
    return out


def _report(p, y, rows) -> dict:
    import numpy as np
    rep = {"all": _metrics(p, y, rows)}
    for key in ("variant", "kind", "profile"):
        for v in sorted({r[key] for r in rows}, key=str):
            m = np.array([r[key] == v for r in rows])
            if m.sum() >= 20:
                rep[f"{key}={v}"] = _metrics(p[m], y[m], [r for r, k in zip(rows, m) if k])
    return rep


TRAIN_GPU = os.environ.get("RC_SC_TRAIN_GPU", "H100,A100-80GB,L40S,A10G").split(",")


@app.function(image=train_image, gpu=TRAIN_GPU, cpu=8.0, memory=65536, timeout=3 * 3600, volumes={"/vol": VOL})
def train_remote(name: str, out: str, epochs: int, batch: int, lr: float, width: int, deg_p: float,
                 seed: int = 0, kinds: str = "", train_splits: str = "train") -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, "/repo")
    from rc.seatcheck.model import KINDS, MEAN, STD, build_net
    t0 = time.time()
    imgs, rows = _load(name)
    if kinds:                     # restrict to these seat kinds (train AND report): e.g. no tray
        keep = [i for i, r in enumerate(rows) if r["kind"] in kinds.split(",")]
        imgs, rows = imgs[keep], [rows[i] for i in keep]
    y_all = np.array([r["label"] for r in rows])
    k_all = np.array([KINDS.index(r["kind"]) for r in rows])
    split = np.array([r["split"] for r in rows])
    print(f"[train] loaded {len(rows)} crops in {time.time() - t0:.0f}s; splits "
          f"{ {s: int((split == s).sum()) for s in set(split)} }; labels {np.bincount(y_all).tolist()}", flush=True)
    dev = "cuda"
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    X = torch.from_numpy(imgs).to(dev).permute(0, 3, 1, 2).contiguous()     # uint8 on the GPU (~5 GB at 50k)
    Y = torch.from_numpy(y_all).to(dev)
    Kh = F.one_hot(torch.from_numpy(k_all).to(dev), len(KINDS)).float()
    # train_splits "train" = the validated recipe; "train,val_family,val_seed" = the deployment model on all data
    # (its val numbers are then training numbers: cite the held-out run of the same recipe)
    tr_idx = torch.from_numpy(np.where(np.isin(split, train_splits.split(",")))[0]).to(dev)
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    net = build_net(width=width).to(dev).to(memory_format=torch.channels_last)
    cw = torch.bincount(Y[tr_idx], minlength=3).float()
    cw = (cw.sum() / (3 * cw.clamp(min=1))).clamp(max=4.0)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    steps = epochs * (len(tr_idx) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    scaler_dtype = torch.bfloat16

    def evaluate(mask_name: str):
        net.eval()
        idx = np.where(split == mask_name)[0]
        ps = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=scaler_dtype):
            for i in range(0, len(idx), 1024):
                b = torch.from_numpy(idx[i:i + 1024]).to(dev)
                x = X[b].float()[:, :, 32:160, 32:160]                     # the central 128 window (no aug)
                ps.append(torch.softmax(net(((x - mean) / std).contiguous(memory_format=torch.channels_last), Kh[b]).float(), 1).cpu())
        net.train()
        p = torch.cat(ps).numpy() if ps else np.zeros((0, 3))
        return p, y_all[idx], [rows[i] for i in idx]

    hist = []
    step = 0
    for ep in range(epochs):
        perm = tr_idx[torch.randperm(len(tr_idx), device=dev, generator=gen)]
        tl, tn = 0.0, 0
        for i in range(0, len(perm) - batch + 1, batch):
            b = perm[i:i + batch]
            x = _gpu_aug(X[b].float(), gen, deg_p=deg_p)
            x = ((x - mean) / std).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=scaler_dtype):
                loss = F.cross_entropy(net(x, Kh[b]), Y[b], weight=cw, label_smoothing=0.02)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step < steps:
                sched.step()
            step += 1
            tl += float(loss) * len(b)
            tn += len(b)
        pv, yv, rv = evaluate("val_family")
        m = _metrics(pv, yv, rv) if len(yv) else {}
        hist.append({"epoch": ep, "loss": round(tl / max(tn, 1), 4), "val_family_auc": m.get("auc_seated"),
                     "val_family_far@0.9": m.get("@0.9", {}).get("false_accept_rate"),
                     "seconds": round(time.time() - t0)})
        print(f"[train] {json.dumps(hist[-1])}", flush=True)
    net = net.float().eval()
    rep = {}
    for sname in ("val_family", "val_seed"):
        p, y, r = evaluate(sname)
        if len(y):
            rep[sname] = _report(p, y, r)
    dst = Path(f"{BASE}/weights/{out}")
    dst.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    torch.save(sd, dst / "seatcheck.pt")
    meta = {"name": out, "data": f"alex-det:/team-det/data/{name}", "classes": ["seated", "near_miss", "empty"],
            "kinds": list(KINDS), "input_px": 128, "store_px": 192, "width": width, "epochs": epochs,
            "batch": batch, "lr": lr, "deg_p": deg_p, "kinds_trained": kinds.split(",") if kinds else list(KINDS), "train_splits": train_splits, "n_train": int(len(tr_idx)), "class_weight": cw.tolist(),
            "thresholds": {"accept": 0.9, "retry": 0.1}, "seconds": round(time.time() - t0), "history": hist}
    (dst / "seatcheck.json").write_text(json.dumps(meta, indent=1))
    (dst / "val_report.json").write_text(json.dumps(rep, indent=1))
    VOL.commit()
    return {"meta": {k: v for k, v in meta.items() if k != "history"}, "history": hist,
            "val": {s: {k: v for k, v in r.items() if k in ("all", "variant=asis", "profile=eval")} for s, r in rep.items()}}


@app.local_entrypoint()
def train(name: str = "seatcheck_v1", out: str = "seatcheck_v1", epochs: int = 14, batch: int = 512,
          lr: float = 2e-3, width: int = 32, deg_p: float = 0.2, kinds: str = "", variants: str = ""):
    """One run, or a parallel sweep: --variants FILE.json = [{"out": .., "epochs": .., "kinds": .., ...}]."""
    if variants:
        vs = json.loads(Path(variants).read_text())
        args = [(v.get("name", name), v["out"], v.get("epochs", epochs), v.get("batch", batch), v.get("lr", lr),
                 v.get("width", width), v.get("deg_p", deg_p), v.get("seed", 0), v.get("kinds", kinds),
                 v.get("train_splits", "train")) for v in vs]
        for r in train_remote.starmap(args, order_outputs=False, return_exceptions=True):
            print(json.dumps(r if not isinstance(r, Exception) else repr(r), indent=1, default=str), flush=True)
        return
    print(json.dumps(train_remote.remote(name, out, epochs, batch, lr, width, deg_p, 0, kinds), indent=1))


@app.function(image=train_image, cpu=4.0, memory=16384, timeout=1800, volumes={"/vol": VOL})
def stats_remote(name: str) -> dict:
    from collections import Counter, defaultdict
    out = {"shards": 0, "crops": 0, "episodes": 0}
    by = defaultdict(Counter)
    eps = []
    for sh in sorted(Path(f"{BASE}/data/{name}/shards").glob("*.tar")):
        out["shards"] += 1
        with tarfile.open(sh) as t:
            mem = {m.name: m for m in t.getmembers()}
            for line in t.extractfile(mem["labels.jsonl"]).read().decode().splitlines():
                r = json.loads(line)
                out["crops"] += 1
                for k in ("split", "kind", "variant", "profile", "tex"):
                    by[k][f"{r[k]}:{r['label']}"] += 1
            eps += [json.loads(x) for x in t.extractfile(mem["episodes.jsonl"]).read().decode().splitlines()]
    out["episodes"] = len(eps)
    out["ep_success"] = sum(bool(e.get("success")) for e in eps)
    out["ep_errors"] = sum(bool(e.get("error")) for e in eps)
    out["by"] = {k: dict(sorted(v.items())) for k, v in by.items()}
    out["bytes"] = sum(p.stat().st_size for p in Path(f"{BASE}/data/{name}/shards").glob("*.tar"))
    return out


@app.local_entrypoint()
def stats(name: str = "seatcheck_v1"):
    print(json.dumps(stats_remote.remote(name), indent=1))
