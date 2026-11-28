"""Harder-scene YOLO-pose detector data on Modal (det_alex_v1), plus a fine-tune and a held-out evaluation.

Same label schema and label code as tools/gen_det_data.py / tools/gen_det_episode_data.py (imported, not copied), so a
model trained on it drops in for det_real_v3. What is new is the scene and image distribution:

  stress   public tasks + configs/fastener_tasks_v3 under PR #20's scene stress (rc/robust/fastener_perturb.py,
           level U{0.5, 1}: fixture up to +-6 cm / +-25 deg, tripods +-3 cm / +-3 deg, up to 4 clutter parts
           touching task parts, wider spawns), step-0 views + wrist close-ups + random arm poses
  hl       Alex's hidden-like pack configs/fastener_tasks_hl1 (158 tasks: multi-goal, decoys, all kit sizes,
           leaning/on-edge), half on its harder "eval" scene profile (fixture +-4.5 cm / +-22 deg, camera jitter,
           light 4300-7300 K, 3 clutter parts)
  clean    public + v3 tasks on the public profile (replay, so the fine-tune does not forget the nominal scenes)
  episode  teacher rollouts (truth state) on stressed public + v3 scenes, frames every 24 steps and at phase changes
           (held parts, parts in seats, pushes)

Photometric degradation on top (PR #20 sweep: noise sigma 12 -> b&n 0/4, blur 2.5 px -> 0/4 on det_real_v2): every
rendered frame is kept clean with p 0.75 (else replaced by a degraded copy) and gets an extra degraded copy with
p 0.4. Degraded = a random subset of Gaussian noise sigma U(2, 14), Gaussian blur sigma U(0.5, 2.8) or motion blur
(3-11 px, any angle), per-channel gain +-15 %, exposure gain +-30 % / gamma +-40 %, JPEG quality U(35, 90).

Shards (one tar per call: images/<split>/*.jpg + labels/<split>/*.txt; split val = seed % 10 == 0) go to the Modal
volume fastseat-ckpt:/team-det/data/<name>/.

    RC_ENGINE=<a4979fc>/engine modal run tools/gen_det_hard.py::gen --name hard_v1 --stress-scenes 1400 \
        --hl-scenes 1000 --clean-scenes 500 --episodes 160
    modal run tools/gen_det_hard.py::train --name hard_v1 --init det_real_v3 --out det_alex_v1 --epochs 12
    modal run tools/gen_det_hard.py::evaluate --name hard_v1 --models det_real_v3,det_alex_v1
"""
from __future__ import annotations

import io
import json
import os
import random
import sys
import tarfile
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ.get("RC_ENGINE", "/home/deploy/team/pack-new-1510/x/reality-check-practice/engine"))
CLASSES = Path(os.environ.get("RC_CLASSES", "/home/deploy/team/weights-det-real-v3/det_real_v3/perception/classes.json"))
IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4", "notes"]
VOL = modal.Volume.from_name(os.environ.get("RC_DET_VOLUME", "fastseat-ckpt"), create_if_missing=True)
BASE = "/vol/team-det"

render_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.15.0", "torchvision==0.29.2", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                 "scipy==1.18.1", "pyyaml==6.0.4")
    .env({"RC_ENGINE": "/engine", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "2", "MUJOCO_GL": "osmesa",
          "PYOPENGL_PLATFORM": "osmesa", "RC_FASTENER": "/repo/submission/fastener_v3"})
    .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
    .add_local_file(str(CLASSES), "/classes.json")
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)
train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.15.0", "torchvision==0.29.2")
    .pip_install("numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0", "scipy==1.18.1",
                 "pyyaml==6.0.4", "ultralytics==8.4.216", "pandas")
    .env({"YOLO_OFFLINE": "1"})
    .add_local_file(str(CLASSES), "/classes.json")
    .add_local_dir(str(ROOT / "tools"), "/repo/tools", ignore=IGNORE)
)
app = modal.App("alex-det-hard")
_W: dict = {}


# ------------------------------------------------------------------------------------------- photometric

def degrade(img, rng: random.Random):
    """One random photometric degradation (labels unchanged: nothing moves)."""
    import cv2
    import numpy as np
    x = img.astype(np.float32)
    ops = [o for o in ("blur", "noise", "color", "exposure", "jpeg") if rng.random() < 0.5] or ["noise"]
    if "blur" in ops:
        if rng.random() < 0.5:
            x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.5, 2.8))
        else:
            n = rng.choice([3, 5, 7, 9, 11])
            k = np.zeros((n, n), np.float32)
            k[n // 2, :] = 1.0 / n
            M = cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), rng.uniform(0, 180), 1.0)
            k = cv2.warpAffine(k, M, (n, n))
            x = cv2.filter2D(x, -1, k / max(k.sum(), 1e-6))
    if "exposure" in ops:
        x = 255.0 * np.power(np.clip(x * rng.uniform(0.7, 1.3) / 255.0, 0, 1), rng.uniform(0.6, 1.4))
    if "color" in ops:
        x = x * np.array([rng.uniform(0.85, 1.15) for _ in range(3)], np.float32)[None, None, :]
    if "noise" in ops:
        nr = np.random.default_rng(rng.randrange(1 << 30))
        x = x + nr.normal(0.0, rng.uniform(2.0, 14.0), x.shape).astype(np.float32)
    x = np.clip(x, 0, 255).astype(np.uint8)
    q = int(rng.uniform(35, 90)) if "jpeg" in ops else 90
    return x, q


# ------------------------------------------------------------------------------------------- rendering

def _setup(mode: str, stress: float) -> None:
    """Per process: packs registered and stress applied BEFORE the cell exists (order matters for the widening)."""
    for p in ("/repo", "/repo/tools", os.environ["RC_FASTENER"]):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir("/repo")
    import gen_det_data as G
    from eval_fastener import limit_threads
    from fastener_pack import register_pack
    limit_threads()
    if mode.startswith(("v4@", "seated@")):  # a v4-style generated pack (tools/gen_standins.py --seed N), own profile
        own = mode.split("@", 1)[1]
    else:
        own = "configs/fastener_tasks_hl1" if mode == "hl" else ""
    for p in [own or "configs/fastener_tasks_v3"]:
        register_pack(p)
    if own:
        from rc_engine.tasks import variation
        variation.load_eval_profile(own)
    if stress > 0:
        from rc.robust.fastener_perturb import apply_scene_stress
        apply_scene_stress(stress)
    from rc.sim.tabletop_env import TabletopCell
    spec = json.loads(Path("/classes.json").read_text())
    G._W["env"] = TabletopCell()
    G._W["name_to_id"] = spec["name_to_id"]
    G._W["fixture_kpts"] = spec["keypoints"]["fixture"]
    G._W["pack"] = True                       # registered above; G.scene must not re-register (it would undo stress)
    _W["G"] = G
    _W["mode"] = (mode, stress)


def _pack_into(tar: tarfile.TarFile, tmp: Path, rng: random.Random, tag: str) -> int:
    """Move one job's rendered frames from `tmp` into the shard, with the photometric degradation."""
    import numpy as np
    from PIL import Image
    n = 0
    for img_path in sorted(tmp.glob("images/*/*.jpg")):
        split = img_path.parent.name
        lab = (tmp / "labels" / split / (img_path.stem + ".txt")).read_bytes()
        img = np.asarray(Image.open(img_path).convert("RGB"))
        outs = []
        if rng.random() < 0.75:
            outs.append(("", img, 90))
        else:
            outs.append(("_d", *degrade(img, rng)))
        if rng.random() < 0.4:
            outs.append(("_a", *degrade(img, rng)))
        for suf, im, q in outs:
            buf = io.BytesIO()
            Image.fromarray(im).save(buf, format="JPEG", quality=q, subsampling=0 if q >= 90 else 2)
            stem = f"{tag}_{img_path.stem}{suf}"
            for name, data in ((f"images/{split}/{stem}.jpg", buf.getvalue()), (f"labels/{split}/{stem}.txt", lab)):
                ti = tarfile.TarInfo(name)
                ti.size = len(data)
                tar.addfile(ti, io.BytesIO(data))
            n += 1
        img_path.unlink()
    return n


def _render_jobs(mode: str, stress: float, jobs: list, shard: str, local: str) -> dict:
    """Child process (fresh per call, so stress / profiles never leak between modes): render into a local tar."""
    import shutil
    import tempfile
    G = _W["G"]
    rng = random.Random(hash(shard) & 0xFFFFFFFF)
    n_img, errs = 0, []
    if mode.startswith("seated@"):
        _seat_on_reset(G._W["env"])
    with tarfile.open(local, "w") as tar:
        for job in jobs:
            task, seed, profile = job[0], int(job[1]), job[2]
            tmp = Path(tempfile.mkdtemp())
            for sp in ("train", "val"):
                (tmp / "images" / sp).mkdir(parents=True)
                (tmp / "labels" / sp).mkdir(parents=True)
            try:
                G._W["env"]._get(task).profile = profile
                n_close = 7 if mode.startswith(("v4@", "seated@")) else 4   # more wrist close-ups, varied heights
                r = _episode(task, seed, tmp) if mode == "episode" else G.scene((task, seed, str(tmp), n_close, 2, ""))
                if r.get("error"):
                    errs.append(r)
            except Exception as exc:  # noqa: BLE001
                errs.append({"task": task, "seed": seed, "error": repr(exc)})
            tag = (f"{mode[:2]}{mode.rsplit('_s', 1)[-1]}" if "@" in mode else f"{mode[:2]}{int(10 * stress)}")
            n_img += _pack_into(tar, tmp, rng, tag)
            shutil.rmtree(tmp, ignore_errors=True)
    return {"images": n_img, "errors": errs[:3], "n_err": len(errs)}


@app.function(image=render_image, cpu=2.0, memory=6144, timeout=3600, volumes={"/vol": VOL}, max_containers=60,
              retries=1)
def render_chunk(name: str, mode: str, stress: float, jobs: list, shard: str) -> dict:
    """Render one chunk of scenes (mode stress|hl|clean: (task, seed, profile)) or teacher episodes (mode episode)."""
    import shutil
    import tempfile
    from multiprocessing import get_context
    t0 = time.time()
    local = str(Path(tempfile.mkdtemp()) / f"{shard}.tar")
    with get_context("spawn").Pool(1, initializer=_setup, initargs=("stress" if mode == "episode" else mode,
                                                                     stress)) as pool:
        r = pool.apply(_render_jobs, (mode, stress, jobs, shard, local))
    out_dir = Path(f"{BASE}/data/{name}/shards")
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(local, out_dir / f"{shard}.tar")
    VOL.commit()
    return {"shard": shard, "mode": mode, **r, "seconds": round(time.time() - t0)}


def _seat_on_reset(cell) -> None:
    """Seated mode: every reset puts the goal parts in their seated poses (the engine's own _seat_goals, as the v4
    feasibility check does) and settles, so washers over bores, nuts in pockets, bolts standing in bores and washers
    on standing bolts are in the frames (goal-state scenes; Ian: a seated washer over a dark hole reads as nut_m30).
    With p 0.3 one goal part is left where it spawned (partly done scenes)."""
    import types

    import mujoco
    import numpy as np
    if getattr(cell, "_seat_orig", None) is not None:
        return
    cell._seat_orig = cell.reset

    def reset(task, seed, nudge=False):
        cell._seat_orig(task, seed, nudge=False)
        e = cell.env
        keep = {}
        r = random.Random(seed * 31 + 7)
        goals = list(getattr(getattr(e, "task", None), "goals", []) or [])
        if goals and r.random() < 0.3:
            g = r.choice(goals)
            n = getattr(g, "part", None)
            if n in e.part_body:
                b = int(e.part_body[n])
                adr = int(e.model.jnt_qposadr[e.model.body_jntadr[b]])
                keep = {adr: e.data.qpos[adr:adr + 7].copy()}
        e._seat_goals(e.data)
        for adr, q in keep.items():
            e.data.qpos[adr:adr + 7] = q
        e.data.qvel[:] = 0
        mujoco.mj_forward(e.model, e.data)
        e._settle(300)
        return types.SimpleNamespace(images={k: np.asarray(v) for k, v in e._obs().images.items()})
    cell.reset = reset


def _episode(task: str, seed: int, tmp: Path) -> dict:
    import gen_det_episode_data as E
    from rc.oracle.fastener_sim import run_episode
    G = _W["G"]
    E._W["base"] = G
    rec = E.DetRecorder(str(tmp), every=24)
    r = run_episode(G._W["env"], task, seed, nudge=True, recorder=rec, max_steps=700)
    return {"task": task, "seed": seed, "images": rec.count, "success": bool(r.get("success")), "error": r.get("error")}


@app.local_entrypoint()
def gen(name: str = "hard_v1", stress_scenes: int = 1400, hl_scenes: int = 1000, clean_scenes: int = 500,
        episodes: int = 160, chunk: int = 20, ep_chunk: int = 2, seed0: int = 700000, v4_packs: str = "",
        v4_scenes: int = 0, seated_packs: str = "", seated_scenes: int = 0, eval_share: float = 0.5,
        public_share: float = 0.0, seed_offset: int = 0):
    sys.path.insert(0, str(ROOT))
    from tools.fastener_pack import pack_ids
    rng = random.Random(seed0)
    public = ["bolt_to_tray", "bolt_and_nut_to_fixture"]
    v3 = pack_ids(ROOT / "configs/fastener_tasks_v3")
    hl = pack_ids(ROOT / "configs/fastener_tasks_hl1")
    base = public * 6 + v3                    # public tasks weighted up (they are the nominal hidden-task base)
    calls = []

    def add(mode, stress, jobs, size):
        for i in range(0, len(jobs), size):
            pre = f"{mode[:2]}{mode.rsplit('_s', 1)[-1]}" if "@" in mode else f"{mode}{int(10 * stress)}"
            calls.append((name, mode, stress, jobs[i:i + size], f"{pre}_{len(calls):04d}"))
    s = seed0
    for lvl, frac in ((1.0, 0.6), (0.5, 0.4)):
        jobs = []
        for _ in range(int(stress_scenes * frac)):
            jobs.append((rng.choice(base), s, "public"))
            s += 1
        add("stress", lvl, jobs, chunk)
    jobs = []
    for i in range(hl_scenes):
        jobs.append((rng.choice(hl), 2_000_000 + i, "eval" if i % 2 else "public"))
    add("hl", 0.0, jobs, chunk)
    jobs = [(rng.choice(base), 800000 + i, "public") for i in range(clean_scenes)]
    add("clean", 0.0, jobs, chunk)
    jobs = [(rng.choice(base), 900000 + i, "public") for i in range(episodes)]
    add("episode", 1.0, jobs, ep_chunk)
    for k, pk in enumerate(p for p in v4_packs.split(",") if p):   # size-hard: all kit sizes, decoys, wide profile
        ids = pack_ids(ROOT / pk)
        jobs = [(rng.choice(public) if rng.random() < public_share else rng.choice(ids), 3_000_000 + seed_offset + 10000 * k + i,
                 "eval" if rng.random() < eval_share else "public") for i in range(v4_scenes)]
        add(f"v4@{pk}", 0.0, jobs, chunk)
    for k, pk in enumerate(p for p in seated_packs.split(",") if p):   # goal-state scenes (parts in their seats)
        ids = pack_ids(ROOT / pk)
        jobs = [(rng.choice(public) if rng.random() < public_share else rng.choice(ids), 4_000_000 + seed_offset + 10000 * k + i,
                 "eval" if rng.random() < eval_share else "public") for i in range(seated_scenes)]
        add(f"seated@{pk}", 0.0, jobs, chunk)
    rng.shuffle(calls)
    print(f"[gen] {len(calls)} calls -> fastseat-ckpt:/team-det/data/{name}/shards", flush=True)
    t0, n, nerr = time.time(), 0, 0
    for i, r in enumerate(render_chunk.starmap(calls, order_outputs=False, return_exceptions=True)):
        if isinstance(r, Exception):
            print(f"[gen] call error {r!r}", flush=True)
            continue
        n += r["images"]
        nerr += r["n_err"]
        if r["n_err"]:
            print(f"[gen] {r['shard']} errors {r['errors']}", flush=True)
        if (i + 1) % 10 == 0 or i + 1 == len(calls):
            print(f"[gen] {i + 1}/{len(calls)} calls, {n} images, {nerr} job errors, {time.time() - t0:.0f}s", flush=True)
    print(json.dumps({"name": name, "calls": len(calls), "images": n, "job_errors": nerr,
                      "seconds": round(time.time() - t0)}))


# ------------------------------------------------------------------------------------------- training

KINDS = ({0, 1, 2}, {3, 4, 5, 6, 7, 8}, {9, 10, 11, 12})      # bolts, nuts, washers (classes.json ids)


def _assemble(name: str, dst: Path, modes: str = "", degraded: str = "all", oversample: int = 0) -> dict:
    """Extract the shards of data/<name> (comma list: several datasets) into a local YOLO dataset folder.
    Training-split filters (the val split is always complete, so val metrics compare across variants): `modes` =
    shard-name prefixes to keep (stress, hl, clean, episode, v4; "" = all), `degraded` = all | none (drop the
    photometrically degraded copies *_d / *_a). `oversample` = extra copies of every training image that shows two
    or more sizes of one kind (adjacent-size context: the size-misread failure) or any washer."""
    counts = {"train": 0, "val": 0, "oversampled": 0}
    keep = [m for m in modes.split(",") if m]
    for nm in name.split(","):
        for sh in sorted(Path(f"{BASE}/data/{nm}/shards").glob("*.tar")):
            train_ok = not keep or any(sh.name.startswith(m) for m in keep)
            with tarfile.open(sh) as t:
                mem = [m for m in t.getmembers() if "/val/" in m.name or (
                    train_ok and (degraded == "all" or not Path(m.name).stem.endswith(("_d", "_a"))))]
                t.extractall(dst, members=mem, filter="data")
    if oversample > 0:
        for lab in list((dst / "labels" / "train").glob("*.txt")):
            ids = {int(ln.split()[0]) for ln in lab.read_text().splitlines() if ln.strip()}
            if any(len(ids & k) >= 2 for k in KINDS) or ids & KINDS[2]:
                img = dst / "images" / "train" / (lab.stem + ".jpg")
                for i in range(oversample):
                    os.link(img, img.with_name(f"{lab.stem}_os{i}.jpg"))
                    os.link(lab, lab.with_name(f"{lab.stem}_os{i}.txt"))
                counts["oversampled"] += 1
    for s in ("train", "val"):
        counts[s] = len(list((dst / "images" / s).glob("*.jpg")))
    spec = json.loads(Path("/classes.json").read_text())
    (dst / "data.yaml").write_text(
        f"path: {dst}\ntrain: images/train\nval: images/val\nkpt_shape: [6, 3]\nflip_idx: [0, 1, 2, 3, 4, 5]\n"
        + "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(spec["names"])))
    return counts


@app.function(image=train_image, gpu="H100", cpu=16.0, memory=65536, timeout=4 * 3600, volumes={"/vol": VOL})
def train_remote(name: str, init: str, out: str, epochs: int, batch: int, imgsz: int, lr0: float,
                 modes: str = "", degraded: str = "all", oversample: int = 0) -> dict:
    import shutil
    from ultralytics import YOLO
    t0 = time.time()
    data = Path("/tmp/data")
    counts = _assemble(name, data, modes, degraded, oversample)
    print(f"[train] dataset {counts} in {time.time() - t0:.0f}s", flush=True)
    model = YOLO(f"{BASE}/weights/{init}/perception/detector.pt")
    model.train(data=str(data / "data.yaml"), epochs=epochs, batch=batch, imgsz=imgsz, device=0, workers=14,
                optimizer="AdamW", lr0=lr0, cos_lr=True, warmup_epochs=0.5, mosaic=0.5, close_mosaic=2,
                fliplr=0.0, hsv_h=0.02, hsv_s=0.5, hsv_v=0.4, degrees=0.0, translate=0.05, scale=0.25,
                project="/tmp/runs", name="ft", exist_ok=True, plots=False, verbose=False, amp=True, patience=50)
    best = Path("/tmp/runs/ft/weights/best.pt")
    if not best.exists():
        best = Path("/tmp/runs/ft/weights/last.pt")
    dst = Path(f"{BASE}/weights/{out}")
    (dst / "perception").mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dst / "perception" / "detector.pt")
    shutil.copy2("/classes.json", dst / "perception" / "classes.json")
    (dst / "perception" / "cell.json").write_text('{"extends":"real"}')
    shutil.copy2("/tmp/runs/ft/results.csv", dst / "results.csv")
    lines = [l.split(",") for l in (dst / "results.csv").read_text().strip().split("\n")]
    metrics = {h.strip(): v.strip() for h, v in zip(lines[0], lines[-1])}
    info = {"data": f"fastseat-ckpt:/team-det/data/{name}", "counts": counts, "init": init, "epochs": epochs,
            "batch": batch, "imgsz": imgsz, "lr0": lr0, "gpu": "H100", "modes": modes or "all", "degraded": degraded,
            "oversample": oversample, "seconds": round(time.time() - t0),
            "last_metrics": metrics}
    (dst / "train_info.json").write_text(json.dumps(info, indent=2))
    VOL.commit()
    return info


@app.local_entrypoint()
def train(name: str = "hard_v1", init: str = "det_real_v3", out: str = "det_alex_v1", epochs: int = 12,
          batch: int = 64, imgsz: int = 640, lr0: float = 0.0005, modes: str = "", degraded: str = "all",
          oversample: int = 0, variants: str = ""):
    """One fine-tune, or a parallel sweep: --variants FILE.json = [{"out": .., "epochs": .., "imgsz": .., ...}]."""
    if variants:
        vs = json.loads(Path(variants).read_text())
        args = [(name, v.get("init", init), v["out"], v.get("epochs", epochs), v.get("batch", batch),
                 v.get("imgsz", imgsz), v.get("lr0", lr0), v.get("modes", modes), v.get("degraded", degraded),
                 v.get("oversample", 0)) if "name" not in v else
                (v["name"], v.get("init", init), v["out"], v.get("epochs", epochs), v.get("batch", batch),
                 v.get("imgsz", imgsz), v.get("lr0", lr0), v.get("modes", modes), v.get("degraded", degraded),
                 v.get("oversample", 0))
                for v in vs]
        for r in train_remote.starmap(args, order_outputs=False, return_exceptions=True):
            print(json.dumps(r if not isinstance(r, Exception) else repr(r), indent=1, default=str), flush=True)
        return
    print(json.dumps(train_remote.remote(name, init, out, epochs, batch, imgsz, lr0, modes, degraded, oversample),
                     indent=1))


# ------------------------------------------------------------------------------------------- evaluation

@app.function(image=train_image, gpu="H100", cpu=8.0, memory=32768, timeout=3600, volumes={"/vol": VOL})
def eval_remote(name: str, models: list[str], conf: float = 0.20, min_area: float = 150.0) -> dict:
    """Held-out split (val = seed % 10 == 0, never trained on) of data/<name>: ultralytics val metrics plus the
    per-class recall / size accuracy / keypoint error of tools/diag_det_attrib.py, clean vs degraded frames."""
    import numpy as np
    from ultralytics import YOLO
    data = Path("/tmp/data")
    _assemble(name, data)
    spec = json.loads(Path("/classes.json").read_text())
    names = spec["names"]
    imgs = sorted((data / "images" / "val").glob("*.jpg"))
    out = {}
    for mname in models:
        model = YOLO(f"{BASE}/weights/{mname}/perception/detector.pt", task="pose")
        val = model.val(data=str(data / "data.yaml"), split="val", batch=64, imgsz=640, device=0, plots=False,
                        verbose=False)
        rows = []
        for i in range(0, len(imgs), 64):
            batch = imgs[i:i + 64]
            res = model.predict([str(p) for p in batch], device=0, verbose=False, conf=conf, iou=0.55)
            for p, r in zip(batch, res):
                h, w = r.orig_shape
                lab = (data / "labels" / "val" / (p.stem + ".txt")).read_text().split("\n")
                gts = []
                for ln in lab:
                    v = ln.split()
                    if len(v) < 5:
                        continue
                    c, cx, cy, bw, bh = int(v[0]), *map(float, v[1:5])
                    k = np.array(list(map(float, v[5:]))).reshape(-1, 3) if len(v) > 5 else np.zeros((6, 3))
                    gts.append((c, ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h),
                                k * np.array([w, h, 1.0]), bw * w * bh * h))
                bx = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
                cl = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else np.zeros(0, int)
                kp = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else np.zeros((0, 6, 2))
                view = "wrist" if "_wrist" in p.stem else "side"
                deg = p.stem.endswith("_d") or p.stem.endswith("_a")
                for c, b, k, area in gts:
                    if area < min_area:
                        continue
                    ious = [_iou(b, tuple(bb)) for bb in bx]
                    j = int(np.argmax(ious)) if ious else -1
                    rec = {"cls": names[c], "v": view, "deg": deg, "src": p.stem.split("_")[0][:2], "area": round(area)}
                    if j >= 0 and ious[j] >= 0.5:
                        rec["found"] = 1
                        rec["pred"] = names[cl[j]]
                        if k[0, 2] == 2:
                            rec["k0"] = float(np.hypot(*(kp[j, 0] - k[0, :2])))
                    else:
                        rec["found"] = 0
                    rows.append(rec)
        out[mname] = {"val": {k: float(v) for k, v in val.results_dict.items()}, "rows": rows}
    return out


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


@app.local_entrypoint()
def evaluate(name: str = "hard_v1", models: str = "det_real_v3,det_alex_v1", out: str = "", min_area: float = 150.0):
    from collections import defaultdict
    res = eval_remote.remote(name, models.split(","), 0.20, min_area)
    if out:
        Path(out).write_text(json.dumps(res))
    for m, r in res.items():
        v = r["val"]
        print(f"\n## {m}: box mAP50-95 {v.get('metrics/mAP50-95(B)', 0):.3f}, pose mAP50-95 "
              f"{v.get('metrics/mAP50-95(P)', 0):.3f}, box P {v.get('metrics/precision(B)', 0):.3f} "
              f"R {v.get('metrics/recall(B)', 0):.3f}")
        g = defaultdict(list)
        for x in r["rows"]:
            g[(x["cls"], x["v"], "deg" if x["deg"] else "clean")].append(x)
        _size_tables(r["rows"])
        print(f"{'class':14s} {'view':6s} {'img':6s} {'n':>6s} {'recall':>7s} {'cls_ok':>7s} {'k0_med':>7s}")
        for k, xs in sorted(g.items()):
            f = [x for x in xs if x["found"]]
            k0 = sorted(x["k0"] for x in f if "k0" in x)
            print(f"{k[0]:14s} {k[1]:6s} {k[2]:6s} {len(xs):6d} {len(f) / len(xs):7.3f} "
                  f"{sum(x['pred'] == x['cls'] for x in f) / max(len(f), 1):7.3f} "
                  f"{(k0[len(k0) // 2] if k0 else float('nan')):7.1f}")


def _size_tables(rows: list) -> None:
    """PRIMARY offline metric: size-class accuracy of found parts, per kind x view x source (v4 = size-hard v4-style
    scenes, seated = goal-state scenes, stress/hl1/clean/episode = hard_v1 modes) x clean/degraded, plus the
    confusion matrix per kind."""
    from collections import Counter, defaultdict
    kinds = {"bolt": "bolt_", "nut": "nut_", "washer": "washer_"}
    acc = defaultdict(lambda: [0, 0])
    conf = defaultdict(Counter)
    for x in rows:
        if not x.get("found") or x["cls"] == "fixture":
            continue
        kind = x["cls"].split("_")[0]
        src = {"st": "stress", "hl": "hl1", "cl": "clean", "ep": "episode", "v4": "v4size", "se": "seated"}.get(
            x["src"], x["src"])
        for key in ((kind, x["v"], src, "deg" if x["deg"] else "clean"),
                    (kind, "all", "all", "all")):
            acc[key][0] += x["pred"] == x["cls"]
            acc[key][1] += 1
        conf[kind][(x["cls"], x["pred"])] += 1
    print("size accuracy (found parts): kind view src img -> acc (n)")
    for k in sorted(acc):
        a, n = acc[k]
        print(f"  {'/'.join(k):28s} {a / max(n, 1):.3f} ({n})")
    for kind, pre in kinds.items():
        cls = sorted({c for c, _ in conf[kind]} | {p for _, p in conf[kind] if p.startswith(pre)})
        if not cls:
            continue
        print(f"  confusion {kind} (rows true, cols pred; other = another kind)")
        print("    " + " ".join(f"{c.split('_', 1)[1][:7]:>8s}" for c in cls) + "    other")
        for t in cls:
            row = conf[kind]
            tot = sum(v for (a, _), v in row.items() if a == t)
            if not tot:
                continue
            other = sum(v for (a, b), v in row.items() if a == t and not b.startswith(pre))
            print(f"    {t.split('_', 1)[1][:7]:>7s} " + " ".join(f"{row[(t, c)] / tot:8.2f}" for c in cls)
                  + f" {other / tot:8.2f}  n={tot}")
