"""Narrow flat-washer detector fine-tune (det_washer, issue #156): data, frozen step-0 bench, training, offline gate.

Why: outside the G2 stress spawn-edge scenes the commonest goal part missed at step 0 is a thin flat washer
(M20 > M33 > M12). det_alex_v2s (a broad fine-tune) bought size accuracy and lost public b&n, so this one is narrow:
det_alex_v1 + extra flat-washer frames, mixed with a replay of v1's own data (hard_v1), low LR, few epochs.

Scenes (train-like packs only, never hl1 / jl1 / judged_like / champion_gate): the public tasks, configs/fastener_tasks_v3
(incl. cov2 / cov3), configs/fastener_tasks_v4 minus the 8 champion-gate stand-ins, configs/fastener_coverage_v1,
configs/fastener_stress_v1 (G2). Washer tasks are weighted up, and with p `aug` a scene uses a derived copy of its task
whose clutter pool gets 2-3 extra washers (M12 / M16 / M20 / M33, M20 x2), so flat washers lie in clutter, touching
task parts (w20 / cap profiles) and near the fixture. Seeds >= 6,000,000 (train) and 6,900,000+ (bench).

Profiles (one per call, process-global): public | w20 (team stand-in eval profile) | cap (eval-like cap: fixture
6 cm / 35 deg, cameras 5 cm / 4 deg, 4 touching clutter, wide light), as tools/gen_statehead_data.py.

Frames: step 0 = the three views the policy sees first (both tripods + the wrist at home), then (train only) 2 wrist
close-ups at the teacher's look heights over a washer (p 0.7) or any part / seat, side views kept p 0.3, and one
random arm pose (side views kept p 0.5). Labels: tools/gen_det_data.py's own label code (min 40 mask px), so the
shards drop into the same YOLO layout as hard_v1. Photometric degradation as hard_v1 (clean p 0.75 else a degraded
copy, extra degraded copy p 0.4); the bench is clean except a 25 % degraded slice. Split val = crc32(task|seed) % 10 == 0.

    export MODAL_PROFILE=jellyfishbound RC_ENGINE=<a4979fc>/engine
    modal run tools/gen_det_washer.py::gen --name washer_v1 --scenes 3500
    modal run tools/gen_det_washer.py::gen --name washer_bench_v1 --scenes 1200 --bench 1 --seed0 6900000
    modal run tools/gen_det_washer.py::train --variants V.json      # init det_alex_v1, replay hard_v1
    modal run tools/gen_det_washer.py::evaluate --models det_alex_v1,det_washer_a --out OUT.json
    python tools/gen_det_washer.py report OUT.json --base det_alex_v1
"""
from __future__ import annotations

import io
import json
import os
import random
import sys
import tarfile
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ.get("RC_ENGINE", "/home/deploy/team/pack-new-1510/x/reality-check-practice/engine"))
CLASSES = Path(os.environ.get("RC_CLASSES", "/home/deploy/team/weights-det-alex/det_alex_v1/perception/classes.json"))
IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4", "notes",
          "configs/fastener_tasks_hl1", "configs/fastener_tasks_jl1", "configs/judged_like_v1", "configs/champion_gate"]
NPROC = int(os.environ.get("RC_DW_NPROC", "10"))
BASE = "/vol/team-det"
PACKS = {"v3": "configs/fastener_tasks_v3", "v4": "configs/fastener_tasks_v4", "cov": "configs/fastener_coverage_v1",
         "g2": "configs/fastener_stress_v1"}
AUG_DIR = "configs/_det_washer_aug"          # derived copies (extra washer clutter), written by `aug`
AUG_DIR_N = "configs/_det_nut_aug"           # derived copies (small-nut clutter, task small nuts may start on edge)
SMALL_NUTS = {"nut_m12": 1.5, "nut_m16": 1.5, "nut_m20": 2.0}
GATE_STANDINS = {"v4_03_tray_nut_m12", "v4_09_tray_washer_m12", "v4_15_bore_bolt_m30x100",
                 "v4_21_over_washer_m33_bore_m30", "v4_26_onbolt_washer_m16_bolt_m16",
                 "v4_28_onbolt_washer_m33_bolt_m30", "v4_44_multi2o_0", "v4_45_multi2o_1"}
PUBLIC = ("bolt_to_tray", "bolt_and_nut_to_fixture")
WASHERS = {"washer_m12": 1.5, "washer_m16": 1.0, "washer_m20": 2.0, "washer_m33": 1.5}
NAMES = ["bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30",
         "nut_m36", "washer_m12", "washer_m16", "washer_m20", "washer_m33", "fixture"]
LOOK_H = (0.08, 0.14, 0.22, 0.30)
_W: dict = {}

try:
    import modal
except ImportError:  # the local `report` needs no modal
    modal = None

if modal is not None:
    VOL = modal.Volume.from_name(os.environ.get("RC_DET_VOLUME", "alex-det"), create_if_missing=True)
    render_image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
        .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                     "scipy==1.18.1", "pyyaml==6.0.4")
        .env({"RC_ENGINE": "/engine", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "1", "MUJOCO_GL": "egl",
              "PYOPENGL_PLATFORM": "egl", "RC_FASTENER": "/repo/submission/fastener_v3"})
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
    )
    app = modal.App(os.environ.get("RC_MODAL_APP", "alex-det-washer"))


# ------------------------------------------------------------------------------------------- profiles / split

def profile_doc(name: str) -> dict | None:
    base = {"profile": "eval", "table_tint": 0.09, "fixture_shade": 0.09, "part_shade": 0.06, "sky_rotation": True,
            "rooms": ["workshop", "office", "industrial_bay", "real_cell"]}
    if name == "w20":
        return dict(base, light={"azimuth_deg": 50, "elevation_deg": [48, 80], "intensity": [0.75, 1.25],
                                 "kelvin": [4300, 7200], "ambient": [0.85, 1.15]},
                    camera_jitter={"pos_m": 0.025, "rot_deg": 2.5}, fixture_pose={"xy_m": 0.06, "yaw_deg": 20},
                    clutter={"max": 3, "touching": True})
    if name == "cap":
        return dict(base, light={"azimuth_deg": 55, "elevation_deg": [45, 82], "intensity": [0.6, 1.4],
                                 "kelvin": [3800, 7600], "ambient": [0.8, 1.2]},
                    camera_jitter={"pos_m": 0.05, "rot_deg": 4.0}, fixture_pose={"xy_m": 0.06, "yaw_deg": 35},
                    clutter={"max": 4, "touching": True})
    return None


def split_of(task: str, seed: int) -> str:
    return "val" if zlib.crc32(f"{task}|{seed}".encode()) % 10 == 0 else "train"


# ------------------------------------------------------------------------------------------- photometric (= hard_v1)

def degrade(img, rng: random.Random):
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


# ------------------------------------------------------------------------------------------- derived washer tasks

def task_entries(directory: Path) -> dict:
    out = {}
    for path in sorted(directory.glob("*.json")):
        doc = json.loads(path.read_text())
        for e in ([doc] if isinstance(doc, dict) and "task_id" in doc else doc.get("tasks", [])):
            out[e["task_id"]] = e
    return out


def has_washer(e: dict) -> bool:
    return any("washer" in p["part"] for p in e.get("parts", [])) or any(
        "washer" in c["part"] for c in e.get("clutter", []))


def has_small_nut(e: dict) -> bool:
    return any(p["part"] in SMALL_NUTS for p in e.get("parts", [])) or any(
        c["part"] in SMALL_NUTS for c in e.get("clutter", []))


def write_aug_pack(rng: random.Random, kind: str = "washer") -> dict:
    """configs/_det_washer_aug: a copy of every pool task (`<id>__w`) whose clutter pool has 2-3 extra washers
    (max 4 clutter; the engine still drops any that would make the instruction ambiguous)."""
    d = ROOT / (AUG_DIR if kind == "washer" else AUG_DIR_N)
    sfx = "__w" if kind == "washer" else "__n"
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("*.json"):
        f.unlink()
    src = {**task_entries(ENGINE / "rc_engine" / "assets" / "tasks")}
    for p in PACKS.values():
        src.update(task_entries(ROOT / p))
    made = {}
    for tid, e in src.items():
        if tid in GATE_STANDINS:
            continue
        e = json.loads(json.dumps(e))
        if kind == "washer":
            base = [c for c in e.get("clutter", []) if "washer" not in c["part"]][:1]
            k = rng.choice((2, 3, 3))
            ws = rng.choices(list(WASHERS), weights=list(WASHERS.values()), k=k)
            cl = (base + [{"part": w} for w in ws] + [c for c in e.get("clutter", []) if "washer" in c["part"]])[:4]
        else:   # small nuts in clutter (+ one washer), and the task's own small nuts may start on a side flat
            ns = rng.choices(list(SMALL_NUTS), weights=list(SMALL_NUTS.values()), k=rng.choice((2, 3, 3)))
            cl = ([{"part": n} for n in ns] + [{"part": rng.choices(list(WASHERS), weights=list(WASHERS.values()))[0]}]
                  + [c for c in e.get("clutter", [])])[:4]
            for p in e.get("parts", []):
                if p["part"] in SMALL_NUTS:
                    p.setdefault("spawn", {})["pose"] = {"lying": 1, "on_edge": 1}
        nid = f"{tid}{sfx}" if len(tid) <= 29 else f"{tid[:24]}{zlib.crc32(tid.encode()) % 100000:05d}{sfx}"
        e["task_id"] = nid
        e["clutter"] = cl
        e.pop("wire_id", None)
        e["visibility"] = "public"
        e["notes"] = f"gen_det_washer derived copy of {tid} ({kind} clutter; detector data only)"
        (d / f"{nid}.json").write_text(json.dumps(e))
        made[nid] = tid
    return made


def aug_map(d: str = AUG_DIR) -> dict:
    """base task id -> derived id (<aug dir>/_map.txt)."""
    f = ROOT / d / "_map.txt"
    out = {}
    for ln in (f.read_text().splitlines() if f.is_file() else []):
        nid, tid = ln.split()
        if (ROOT / d / f"{nid}.json").is_file():
            out[tid] = nid
    return out


# ------------------------------------------------------------------------------------------- worker process

def _setup(profile: str) -> None:
    for p in ("/repo", "/repo/tools", os.environ["RC_FASTENER"]):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir("/repo")
    from fastener_pack import register_pack
    import gen_det_data as G
    from eval_fastener import limit_threads
    limit_threads()
    for p in [*PACKS.values(), AUG_DIR, AUG_DIR_N]:
        register_pack(p)
    doc = profile_doc(profile)
    if doc is not None:
        d = Path(f"/tmp/prof_{profile}_{os.getpid()}/profiles")
        d.mkdir(parents=True, exist_ok=True)
        (d / "eval.json").write_text(json.dumps(doc))
        from rc_engine.tasks import variation
        variation.load_eval_profile(d.parent)
    from rc.sim.tabletop_env import TabletopCell
    spec = json.loads(Path("/classes.json").read_text())
    G._W["env"] = TabletopCell()
    G._W["name_to_id"] = spec["name_to_id"]
    G._W["fixture_kpts"] = spec["keypoints"]["fixture"]
    _W["G"] = G
    _W["profile"] = profile


def _objects(cell, masks: dict, cam: str, min_px: int = 40) -> list[dict]:
    """Per labelled object (same filter as gen_det_data._label_rows: >= min_px mask px): class, body name, mask box,
    px, state."""
    import numpy as np
    G = _W["G"]
    e = cell.env
    out = []
    for name in e.part_body:
        m = masks[cam].get(name)
        if m is None:
            continue
        ys, xs = np.nonzero(m)
        if len(xs) < min_px:
            continue
        tp = e._parts[name]
        part = tp.part
        pos, R = e.part_pose(name)
        R = np.asarray(R, float).reshape(3, 3)
        ax = abs(float(R[2, 0])) if part.shape == "bolt" else abs(float(R[2, 2]))
        st = ("flat" if ax > 0.9 else "tilted" if ax > 0.5 else "edge") if part.shape != "bolt" else (
            "upright" if ax > 0.9 else "lying" if ax < 0.3 else "lean")
        out.append({"cls": part.part_id, "name": name, "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                    "px": int(len(xs)), "state": st, "z": round(float(np.asarray(pos)[2]), 4),
                    "clutter": name.startswith("clutter")})
    m = masks[cam].get("fixture")
    if m is not None and m.sum() >= 40:
        ys, xs = np.nonzero(m)
        out.append({"cls": "fixture", "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                    "px": int(len(xs)), "state": "", "z": 0.0, "clutter": False})
    return out


def _emit(sink: list, cell, images: dict, key: dict, cams: list[str], min_px: int = 40) -> None:
    """min_px 40 = the training-label filter (as hard_v1); the bench labels down to 10 px (measured only)."""
    G = _W["G"]
    masks = cell.masks()
    for cam in cams:
        img = images[cam]
        h, w = img.shape[:2]
        rows = G._label_rows(cell, masks, cam, w, h, min_px)
        meta = dict(key, cam=cam, objects=_objects(cell, masks, cam, min_px))
        sink.append((f"{key['tag']}_{key['frame']}_{cam}", key["split"], img, rows, meta))


def _arm_q(target, h: float, rng: random.Random):
    import math
    import numpy as np
    from vlm_local.classical.kinematics import HOME_Q, BoundedDampedIK, down_mat  # type: ignore
    p = np.array([target[0] + rng.uniform(-0.03, 0.03), target[1] + rng.uniform(-0.03, 0.03), target[2] + h])
    return np.asarray(BoundedDampedIK().solve(p, down_mat(rng.uniform(-math.pi, math.pi)),
                                              np.asarray(HOME_Q, float)).q, float)


BORDER_NUTS = ("nut_m12", "nut_m16", "nut_m20", "nut_m24")


def _border_edit(e, rng: random.Random) -> list[str]:
    """Border focus: 1-2 small nuts (M12-M24, task or clutter) moved to the far side (world x 0.80-0.90, p 0.6) and
    stood on a side flat (p 0.75), then settled. Returns the edited part names."""
    import math

    import mujoco
    import numpy as np
    act = [n for n in e.part_body if e.part_pose(n)[0][2] > -0.1]
    nuts = [n for n in act if e._parts[n].part.part_id in BORDER_NUTS]
    rng.shuffle(nuts)
    fx = np.asarray(e.data.xpos[e.model.body("fixture").id], float)
    done = []
    for n in nuts[:rng.choice((1, 2, 2))]:
        b = int(e.part_body[n])
        adr = int(e.model.jnt_qposadr[e.model.body_jntadr[b]])
        pos = np.asarray(e.data.qpos[adr:adr + 3], float).copy()
        if rng.random() < 0.8:     # world x 0.78-0.92: the left view's left edge, the right view's bottom edge and
            for _ in range(60):    # the home wrist view's top edge (projection check, b19c5a6 cell)
                x, y = rng.uniform(0.78, 0.92), rng.uniform(-0.55, -0.05)
                others = [np.asarray(e.part_pose(o)[0], float) for o in act if o != n]
                if all(math.hypot(x - o[0], y - o[1]) > 0.06 for o in others) and math.hypot(x - fx[0], y - fx[1]) > 0.16:
                    pos[0], pos[1] = x, y
                    break
        part = e._parts[n].part
        if rng.random() < 0.75:
            yaw = rng.uniform(-math.pi, math.pi)
            qx = np.array([math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0])
            qz = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, qz, qx)
            pos[2] = 0.5 * float(part.across_flats) + 0.002
            e.data.qpos[adr + 3:adr + 7] = q
        e.data.qpos[adr:adr + 3] = pos
        done.append(n)
    e.data.qvel[:] = 0
    mujoco.mj_forward(e.model, e.data)
    e._settle(300)
    return done


def _scene(task: str, seed: int, bench: bool, focus: str = "washer") -> tuple[list, str | None]:
    import mujoco
    import numpy as np
    from vlm_local.classical.kinematics import HOME_Q  # type: ignore
    cell = _W["G"]._W["env"]
    rng = random.Random(seed * 7 + len(task))
    sink: list = []
    key = {"task": task, "seed": seed, "profile": _W["profile"], "split": "val" if bench else split_of(task, seed),
           "tag": f"dw{_W['profile'][:2]}_{zlib.crc32(task.encode()) % 100000:05d}_{seed}"}
    try:
        cell._get(task).profile = "public" if _W["profile"] == "public" else "eval"
        obs = cell.reset(task, seed, nudge=False)
        e = cell.env
        images = obs.images
        if focus == "border":
            edited = _border_edit(e, rng)
            images = {k: np.asarray(v) for k, v in e._obs().images.items()}
        _emit(sink, cell, images, dict(key, frame="s0"), ["left", "right", "wrist"], 10 if bench else 40)
        if focus == "border":     # wrist looks that put an edited nut near the image edge (truncated by the border)
            import math
            for ci in range(2 if bench else 3):
                if not edited:
                    break
                t = np.asarray(e.part_pose(rng.choice(edited))[0], float)
                a, r = rng.uniform(-math.pi, math.pi), rng.uniform(0.08, 0.25)
                off = np.array([t[0] + r * math.cos(a), t[1] + r * math.sin(a), 0.0])
                e.data.qpos[:6] = _arm_q(off, rng.uniform(0.14, 0.30), rng)
                e.data.qvel[:] = 0
                mujoco.mj_forward(e.model, e.data)
                ims = {k: np.asarray(v) for k, v in e._obs().images.items()}
                _emit(sink, cell, ims, dict(key, frame=f"b{ci}"),
                      ["wrist"] + [c for c in ("left", "right") if rng.random() < 0.3], 10 if bench else 40)
            e.data.qpos[:6] = np.asarray(HOME_Q, float)
            e.data.qvel[:] = 0
            mujoco.mj_forward(e.model, e.data)
        if bench:
            return sink, None
        active = [n for n in e.part_body if e.part_pose(n)[0][2] > -0.1]
        wash = [n for n in active if e._parts[n].part.shape == "washer"]
        targets = [np.asarray(e.part_pose(n)[0], float) for n in active]
        targets += [np.array([s.xy[0], s.xy[1], s.top_z]) for s in e.seats.values()]
        for ci in range(2):
            t = (np.asarray(e.part_pose(rng.choice(wash))[0], float) if wash and rng.random() < 0.7
                 else rng.choice(targets))
            e.data.qpos[:6] = _arm_q(t, rng.choice(LOOK_H) + rng.uniform(-0.015, 0.015), rng)
            e.data.qvel[:] = 0
            mujoco.mj_forward(e.model, e.data)
            ims = {k: np.asarray(v) for k, v in e._obs().images.items()}
            _emit(sink, cell, ims, dict(key, frame=f"c{ci}"),
                  ["wrist"] + [c for c in ("left", "right") if rng.random() < 0.3])
        e.data.qpos[:6] = np.asarray(HOME_Q, float) + np.array(
            [rng.uniform(-0.6, 0.6), rng.uniform(-0.35, 0.25), rng.uniform(-0.4, 0.4), rng.uniform(-0.5, 0.5),
             rng.uniform(-0.4, 0.4), rng.uniform(-1.5, 1.5)])
        e.data.qvel[:] = 0
        mujoco.mj_forward(e.model, e.data)
        ims = {k: np.asarray(v) for k, v in e._obs().images.items()}
        _emit(sink, cell, ims, dict(key, frame="r0"), ["wrist"] + [c for c in ("left", "right") if rng.random() < 0.5])
        return sink, None
    except Exception as exc:  # noqa: BLE001
        return sink, f"{type(exc).__name__}: {exc}"


def _job(args):
    task, seed, bench, focus = args
    t0 = time.time()
    sink, err = _scene(task, int(seed), bool(bench), focus)
    return sink, err, task, seed, time.time() - t0


def _add(tar, name: str, data: bytes) -> None:
    ti = tarfile.TarInfo(name)
    ti.size = len(data)
    tar.addfile(ti, io.BytesIO(data))


if modal is not None:
    _RG = os.environ.get("RC_DW_GPU", "L40S,A100,A10G")
    @app.function(image=render_image, gpu=[g for g in _RG.split(",") if g] if "," in _RG else _RG, cpu=float(NPROC + 2), memory=4096 * NPROC // 2 + 4096,
                  timeout=2 * 3600, volumes={"/vol": VOL}, max_containers=int(os.environ.get("RC_DW_MAX", "4")),
                  retries=1)
    def render_chunk(name: str, profile: str, jobs: list, shard: str, bench: bool, focus: str = "washer") -> dict:
        import shutil
        import tempfile
        from multiprocessing import get_context

        import numpy as np  # noqa: F401
        from PIL import Image
        t0 = time.time()
        local = Path(tempfile.mkdtemp()) / f"{shard}.tar"
        rng = random.Random(zlib.crc32(shard.encode()))
        n_img, errs, secs = 0, [], []
        with tarfile.open(local, "w") as tar, get_context("spawn").Pool(NPROC, initializer=_setup,
                                                                           initargs=(profile,)) as pool:
            for sink, err, task, seed, dt in pool.imap_unordered(_job, [(t, s, bench, focus) for t, s in jobs]):
                secs.append(dt)
                if err:
                    errs.append({"task": task, "seed": seed, "error": err})
                for stem, split, img, rows, meta in sink:
                    lab = ("\n".join(rows) + ("\n" if rows else "")).encode()
                    outs = []
                    if bench:
                        outs.append(("", img, 90) if rng.random() < 0.75 else ("_d", *degrade(img, rng)))
                    else:
                        outs.append(("", img, 90) if rng.random() < 0.75 else ("_d", *degrade(img, rng)))
                        if rng.random() < 0.4:
                            outs.append(("_a", *degrade(img, rng)))
                    for suf, im, q in outs:
                        buf = io.BytesIO()
                        Image.fromarray(im).save(buf, format="JPEG", quality=q, subsampling=0 if q >= 90 else 2)
                        _add(tar, f"images/{split}/{stem}{suf}.jpg", buf.getvalue())
                        _add(tar, f"labels/{split}/{stem}{suf}.txt", lab)
                        _add(tar, f"meta/{split}/{stem}{suf}.json", json.dumps(meta).encode())
                        n_img += 1
        out_dir = Path(f"{BASE}/data/{name}/shards")
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local, out_dir / f"{shard}.tar")
        VOL.commit()
        return {"shard": shard, "profile": profile, "images": n_img, "n_err": len(errs), "errors": errs[:3],
                "scene_s": round(sum(secs) / max(len(secs), 1), 1), "seconds": round(time.time() - t0)}

    @app.local_entrypoint()
    def gen(name: str = "washer_v1", scenes: int = 3500, bench: int = 0, seed0: int = 6_000_000, chunk: int = 50,
            aug: float = 0.5, washer_boost: float = 3.0, smoke: int = 0, focus: str = "washer"):
        """Train set (bench 0) or the frozen step-0 bench (bench 1: natural task mix for half the scenes, so every
        class is measured, the washer-weighted mix for the other half)."""
        sys.path.insert(0, str(ROOT / "tools"))
        rng = random.Random(seed0 + 17)
        made = aug_map(AUG_DIR if focus == "washer" else AUG_DIR_N)   # `python tools/gen_det_washer.py aug` first
        hit = has_washer if focus == "washer" else has_small_nut       # border: the nut pack (+ M24 edits)
        if not made:
            raise SystemExit(f"no derived tasks in {AUG_DIR}: run `python tools/gen_det_washer.py aug` first")
        pools = {"pub": {t: None for t in PUBLIC}}
        for k, p in PACKS.items():
            pools[k] = {t: e for t, e in task_entries(ROOT / p).items() if t not in GATE_STANDINS}
        pub_e = task_entries(ENGINE / "rc_engine" / "assets" / "tasks")
        for t in PUBLIC:
            pools["pub"][t] = pub_e[t]
        pack_w = {"pub": 0.2, "v3": 0.2, "v4": 0.25, "cov": 0.2, "g2": 0.15}
        prof_w = {"public": 0.45, "w20": 0.2, "cap": 0.35}

        def pick(wd):
            return rng.choices(list(wd), weights=list(wd.values()))[0]

        groups: dict[str, list] = {}
        s = seed0
        for i in range(scenes):
            pk = pick(pack_w)
            ids = list(pools[pk])
            natural = bench and i % 2 == 0
            w = [1.0 if natural else (washer_boost if hit(pools[pk][t]) else 1.0) for t in ids]
            t = rng.choices(ids, weights=w)[0]
            if not natural and rng.random() < aug and t in made:
                t = made[t]
            groups.setdefault(pick(prof_w), []).append((t, s))
            s += 1
        calls = []
        for prof, jobs in sorted(groups.items()):
            for i in range(0, len(jobs), chunk):
                calls.append((name, prof, jobs[i:i + chunk], f"{prof}_{len(calls):04d}", bool(bench), focus))
        if smoke:
            calls = [(n_, p, j[:smoke], sh, b, f) for n_, p, j, sh, b, f in calls[:3]]
        print(f"[gen] {len(calls)} calls, {sum(len(c[2]) for c in calls)} scenes, seeds {seed0}-{s - 1} -> "
              f"{os.environ.get('RC_DET_VOLUME', 'alex-det')}:/team-det/data/{name}", flush=True)
        t0, n, nerr = time.time(), 0, 0
        for i, r in enumerate(render_chunk.starmap(calls, order_outputs=False, return_exceptions=True)):
            if isinstance(r, Exception):
                print(f"[gen] call error {r!r}", flush=True)
                continue
            n += r["images"]
            nerr += r["n_err"]
            print(f"[gen] {i + 1}/{len(calls)} {r['shard']} imgs {r['images']} err {r['n_err']} scene_s {r['scene_s']} "
                  f"call_s {r['seconds']} | total {n} err {nerr} {time.time() - t0:.0f}s {r['errors'][:1]}", flush=True)
        print(json.dumps({"name": name, "calls": len(calls), "images": n, "job_errors": nerr, "seeds": [seed0, s - 1],
                          "seconds": round(time.time() - t0)}))


# ------------------------------------------------------------------------------------------- training

def _assemble(sets: str, dst: Path, replay_frac: float = 1.0, seed: int = 0, val_sets: str = "") -> dict:
    """Extract shards (comma list; `hard_v1:0.5` = that fraction of its TRAIN images, val always whole) into a local
    YOLO folder. The meta/ files are skipped."""
    counts = {"train": 0, "val": 0}
    for spec in sets.split(","):
        nm, _, frac = spec.partition(":")
        frac = float(frac) if frac else 1.0
        for sh in sorted(Path(f"{BASE}/data/{nm}/shards").glob("*.tar")):
            with tarfile.open(sh) as t:
                mem = []
                for m in t.getmembers():
                    if m.name.startswith("meta/"):
                        continue
                    if "/val/" in m.name:
                        if not val_sets or nm in val_sets.split(","):
                            mem.append(m)
                        continue
                    stem = Path(m.name).stem
                    if frac >= 1.0 or (zlib.crc32(f"{seed}|{stem}".encode()) % 1000) < frac * 1000:
                        mem.append(m)
                t.extractall(dst, members=mem, filter="data")
    for s in ("train", "val"):
        counts[s] = len(list((dst / "images" / s).glob("*.jpg")))
    spec = json.loads(Path("/classes.json").read_text())
    (dst / "data.yaml").write_text(
        f"path: {dst}\ntrain: images/train\nval: images/val\nkpt_shape: [6, 3]\nflip_idx: [0, 1, 2, 3, 4, 5]\n"
        + "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(spec["names"])))
    return counts


if modal is not None:
    @app.function(image=train_image, gpu="H100", cpu=16.0, memory=65536, timeout=3 * 3600, volumes={"/vol": VOL})
    def train_remote(v: dict) -> dict:
        import shutil
        from ultralytics import YOLO
        t0 = time.time()
        data = Path("/tmp/data")
        counts = _assemble(v["sets"], data, seed=v.get("seed", 0), val_sets=v.get("val_sets", "washer_v1"))
        print(f"[train] {v['out']} dataset {counts} in {time.time() - t0:.0f}s", flush=True)
        model = YOLO(f"{BASE}/weights/{v.get('init', 'det_alex_v1')}/perception/detector.pt")
        kw = dict(data=str(data / "data.yaml"), epochs=v.get("epochs", 3), batch=v.get("batch", 64),
                  imgsz=640, device=0, workers=14, optimizer="AdamW", lr0=v.get("lr0", 1e-4), cos_lr=True,
                  warmup_epochs=v.get("warmup", 0.3), warmup_bias_lr=0.0, mosaic=0.5, close_mosaic=1, fliplr=0.0, hsv_h=0.02,
                  hsv_s=0.5, hsv_v=0.4, degrees=0.0, translate=0.05, scale=0.25, project="/tmp/runs",
                  name="ft", exist_ok=True, plots=False, verbose=False, amp=True, patience=50, seed=v.get("seed", 0))
        if v.get("freeze"):
            kw["freeze"] = int(v["freeze"])
        model.train(**kw)
        best = Path("/tmp/runs/ft/weights/last.pt")          # few epochs at a low LR: keep the last epoch
        dst = Path(f"{BASE}/weights/{v['out']}")
        (dst / "perception").mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, dst / "perception" / "detector.pt")
        shutil.copy2("/classes.json", dst / "perception" / "classes.json")
        (dst / "perception" / "cell.json").write_text('{"extends":"real"}')
        shutil.copy2("/tmp/runs/ft/results.csv", dst / "results.csv")
        lines = [ln.split(",") for ln in (dst / "results.csv").read_text().strip().split("\n")]
        metrics = {h.strip(): x.strip() for h, x in zip(lines[0], lines[-1])}
        info = {"data": f"alex-det:/team-det/data/{v['sets']}", "counts": counts, **v, "gpu": "H100",
                "seconds": round(time.time() - t0), "last_metrics": metrics}
        (dst / "train_info.json").write_text(json.dumps(info, indent=2))
        VOL.commit()
        return info

    @app.local_entrypoint()
    def train(variants: str):
        vs = json.loads(Path(variants).read_text())
        for r in train_remote.map(vs, order_outputs=False, return_exceptions=True):
            print(json.dumps(r if not isinstance(r, Exception) else repr(r), indent=1, default=str), flush=True)


# ------------------------------------------------------------------------------------------- offline gate

def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


if modal is not None:
    @app.function(image=train_image, gpu="L40S", cpu=8.0, memory=32768, timeout=3600, volumes={"/vol": VOL})
    def eval_remote(sets: list[str], models: list[str], max_frames: int = 0) -> dict:
        """Frames of the val split of each set (bench = all val). Runtime predict settings (conf 0.20, iou 0.55,
        imgsz 640, one call per frame list). Per GT object: best-IoU detection >= 0.5 -> found / predicted class.
        Per detection: matched to a GT of its class (precision). Returns compact rows per model."""
        from ultralytics import YOLO
        frames = []
        for nm in sets:
            for sh in sorted(Path(f"{BASE}/data/{nm}/shards").glob("*.tar")):
                with tarfile.open(sh) as t:
                    by = {}
                    for m in t.getmembers():
                        if "/val/" not in m.name:
                            continue
                        stem = Path(m.name).stem
                        kind = m.name.split("/", 1)[0]
                        by.setdefault(stem, {})[kind] = t.extractfile(m).read()
                    for stem, d in by.items():
                        if "images" in d and "labels" in d:
                            frames.append((nm, stem, d["images"], d["labels"].decode(), d.get("meta")))
        if max_frames:
            frames = frames[:max_frames]
        import cv2
        import numpy as np
        out = {"n_frames": len(frames)}
        for mname in models:
            model = YOLO(f"{BASE}/weights/{mname}/perception/detector.pt", task="pose")
            gt_rows, det_rows = [], []
            for i in range(0, len(frames), 48):
                batch = frames[i:i + 48]
                ims = [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) for _, _, b, _, _ in batch]
                res = model.predict(ims, device=0, verbose=False, conf=0.20, iou=0.55, imgsz=640)
                for (nm, stem, _, lab, meta_b), im, r in zip(batch, ims, res):
                    h, w = im.shape[:2]
                    meta = json.loads(meta_b) if meta_b else {}
                    mobjs = meta.get("objects", [])
                    gts = []
                    for ln in lab.splitlines():
                        v = ln.split()
                        if len(v) < 5:
                            continue
                        c, cx, cy, bw, bh = int(v[0]), *map(float, v[1:5])
                        box = ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
                        mo = next((o for o in mobjs if o["cls"] == NAMES[c] and abs(o["box"][0] - box[0]) < 1.5
                                   and abs(o["box"][1] - box[1]) < 1.5), None)
                        gts.append((c, box, mo))
                    bx = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
                    cl = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else np.zeros(0, int)
                    cf = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.zeros(0)
                    view = meta.get("cam") or ("wrist" if "_wrist" in stem else "side")
                    deg = stem.endswith(("_d", "_a"))
                    frame = meta.get("frame", "?")
                    prof = meta.get("profile", "?")
                    fkey = f"{nm}|{stem}"
                    for c, box, mo in gts:
                        ious = [_iou(box, tuple(b)) for b in bx]
                        j = int(np.argmax(ious)) if ious else -1
                        found = j >= 0 and ious[j] >= 0.5
                        # same-class best match (recall of the right class, even when another box overlaps more)
                        same = [ious[k] for k in range(len(bx)) if cl[k] == c]
                        csame = [float(cf[k]) for k in range(len(bx)) if cl[k] == c and ious[k] >= 0.5]
                        biou = max([ious[k] for k in range(len(bx)) if NAMES[cl[k]].startswith("bolt")] or [0.0])
                        border = int(box[0] < 15 or box[1] < 15 or box[2] > w - 15 or box[3] > h - 15)
                        gt_rows.append([fkey, nm, view, frame, prof, int(deg), NAMES[c],
                                        int(mo["px"]) if mo else int((box[2] - box[0]) * (box[3] - box[1]) * 0.6),
                                        mo["state"] if mo else "?", int(bool(mo and mo.get("clutter"))),
                                        int(found), NAMES[cl[j]] if found else "",
                                        int(bool(same) and max(same) >= 0.5),
                                        round(float(cf[j]), 3) if found else 0.0,
                                        round(max(csame), 3) if csame else 0.0,
                                        (mo or {}).get("name", ""), f"{meta.get('tag', '')}_{frame}",
                                        border, round(float(biou), 3)])
                    for k in range(len(bx)):
                        ious = [_iou(tuple(bx[k]), g[1]) for g in gts]
                        same = [ious[q] for q in range(len(gts)) if gts[q][0] == cl[k]]
                        det_rows.append([fkey, nm, view, frame, prof, int(deg), NAMES[cl[k]], round(float(cf[k]), 3),
                                         int(bool(same) and max(same) >= 0.5),
                                         round(max(ious), 3) if ious else 0.0])
            out[mname] = {"gt": gt_rows, "det": det_rows}
            print(f"[eval] {mname}: {len(gt_rows)} gt, {len(det_rows)} det", flush=True)
        return out

    @app.local_entrypoint()
    def evaluate(models: str = "det_alex_v1", sets: str = "washer_bench_v1,washer_v1,hard_v1", out: str = "",
                 max_frames: int = 0):
        res = eval_remote.remote(sets.split(","), models.split(","), max_frames)
        if out:
            Path(out).write_text(json.dumps(res, default=float))
        print(report(res, models.split(",")[0]))


GT_COLS = ["frame_key", "set", "view", "frame", "profile", "deg", "cls", "px", "state", "clutter", "found", "pred",
           "found_cls", "conf", "conf_cls", "name", "scene", "border", "bolt_iou"]
DET_COLS = ["frame_key", "set", "view", "frame", "profile", "deg", "cls", "conf", "tp", "iou"]


def _wilson(k: int, n: int) -> str:
    import math
    if n == 0:
        return "   -   "
    p = k / n
    z = 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{p:.3f} [{c - hw:.3f},{c + hw:.3f}]"


def report(res: dict, base: str = "det_alex_v1", min_px: int = 40) -> str:
    """Tables: (1) step-0 washer class-correct recall per size, bench, by view / profile / px bin, paired vs base;
    (2) every class: recall (class-correct) and precision on the bench step-0 frames and on held-out renders."""
    from collections import defaultdict
    models = [m for m in res if m != "n_frames"]
    L = []

    def gtf(m):
        return [dict(zip(GT_COLS, r)) for r in res[m]["gt"]]

    def detf(m):
        return [dict(zip(DET_COLS, r)) for r in res[m]["det"]]

    G = {m: gtf(m) for m in models}
    D = {m: detf(m) for m in models}
    slices = {
        "bench step0 (all)": lambda x: "bench" in x["set"] and x["frame"] == "s0",
        "bench step0 clean": lambda x: "bench" in x["set"] and x["frame"] == "s0" and not x["deg"],
        "washer bench step0": lambda x: x["set"].startswith("washer_bench") and x["frame"] == "s0",
        "nut bench step0": lambda x: x["set"].startswith("nut_bench") and x["frame"] == "s0",
        "held-out washer_v1 val": lambda x: x["set"] == "washer_v1",
        "held-out hard_v1 val": lambda x: x["set"] == "hard_v1",
        "held-out hard_seated val (goal-state scenes: seated washers / nuts, bolts in bores)": lambda x: x["set"] == "hard_seated",
    }
    for sname, f in slices.items():
        L.append(f"\n### {sname}: class-correct recall (GT >= {min_px} px) | precision of detections")
        hdr = f"{'class':13s} " + " ".join(f"{m[:22]:>34s}" for m in models)
        L.append(hdr)
        for c in NAMES:
            cells = []
            for m in models:
                g = [x for x in G[m] if f(x) and x["cls"] == c and x["px"] >= min_px]
                d = [x for x in D[m] if f(x) and x["cls"] == c]
                k = sum(x["found_cls"] for x in g)
                tp = sum(x["tp"] for x in d)
                cells.append(f"R {_wilson(k, len(g))[:5]} n{len(g):<5d} P {tp / max(len(d), 1):.3f} n{len(d):<5d}")
            L.append(f"{c:13s} " + " ".join(f"{s:>34s}" for s in cells))
    # nut -> bolt confusion (Ian's 24 phantom bolts): GT nuts M12-M24 (all bench frames, step 0 + border wrist looks),
    # border-truncated (box within 15 px of the image edge) vs not: predicted as a bolt (best match IoU >= 0.5) or
    # overlapped by any bolt detection (IoU >= 0.3)
    if any(len(r) > 17 for m in models for r in res[m]["gt"][:1]):
        L.append("\n### nut -> bolt on bench frames (GT nut_m12/16/20/24): pred-as-bolt | any bolt box IoU>=0.3 | n")
        for sl, f in (("border-truncated", lambda x: x.get("border") == 1), ("interior", lambda x: x.get("border") == 0)):
            for frm in ("s0", "b*"):
                cells = []
                for m in models:
                    g = [x for x in G[m] if "bench" in x["set"] and x["cls"] in ("nut_m12", "nut_m16", "nut_m20", "nut_m24")
                         and f(x) and (x["frame"] == "s0" if frm == "s0" else x["frame"].startswith("b"))]
                    pb = sum(1 for x in g if x["found"] and x["pred"].startswith("bolt"))
                    ob = sum(1 for x in g if (x.get("bolt_iou") or 0) >= 0.3)
                    rc = sum(x["found_cls"] for x in g)
                    cells.append(f"{m[:14]}: {pb / max(len(g), 1):.3f} | {ob / max(len(g), 1):.3f} | rec {rc / max(len(g), 1):.3f} (n {len(g)})")
                L.append(f"  {sl:17s} {frm:3s} " + "  ".join(cells))
    # step-0 SCENE level (the planner's view): per true part instance, the runtime association rule
    # (reconstruct_parts: same class in >= 2 views at conf >= 0.25, else one view at >= 0.40 side / 0.35 wrist)
    def inst(m):
        out = defaultdict(dict)
        for x in G[m]:
            if "bench" in x["set"] and x["frame"] == "s0" and x.get("name"):
                out[(x["scene"], x["name"])][x["view"]] = x
        return out

    def ok(views: dict) -> bool:
        good = [v for v, x in views.items() if x["conf_cls"] >= 0.25]
        if len(good) >= 2:
            return True
        return any(x["conf_cls"] >= (0.35 if v == "wrist" else 0.40) for v, x in views.items())
    I = {m: inst(m) for m in models}
    if any(I.values()):
        L.append("\n### bench step-0 SCENE level: part instance usable by the planner (runtime association rule), "
                 "by class and by the instance's best-view px (95% Wilson)")
        pxb = [(10, 40), (40, 150), (150, 10 ** 9)]
        for c in NAMES[:-1]:
            for lo, hi in [(10, 10 ** 9)] + pxb:
                cells = []
                for m in models:
                    ks = [k for k, v in I[m].items() if next(iter(v.values()))["cls"] == c
                          and lo <= max(x["px"] for x in v.values()) < hi]
                    cells.append(f"{m[:14]}: {_wilson(sum(ok(I[m][k]) for k in ks), len(ks))} (n {len(ks)})")
                L.append(f"  {c:13s} px {lo}-{hi if hi < 10 ** 9 else 'max':<5} " + "  ".join(cells))
        if base in models:
            for m in models:
                if m == base:
                    continue
                for c in NAMES[:-1]:
                    ks = [k for k, v in I[base].items() if next(iter(v.values()))["cls"] == c and k in I[m]]
                    gain = sum(ok(I[m][k]) and not ok(I[base][k]) for k in ks)
                    lost = sum(ok(I[base][k]) and not ok(I[m][k]) for k in ks)
                    L.append(f"  paired {m:14s} {c:13s} n {len(ks):5d} +{gain:3d} -{lost:3d} net {gain - lost:+d}")
    # washer step-0 detail, paired by object
    L.append("\n### bench step-0 washers + small nuts: class-correct recall by size x view / profile / px / state (95% Wilson)")
    bins = [(0, 40), (40, 150), (150, 400), (400, 1500), (1500, 10 ** 9)]
    for c in ("washer_m12", "washer_m16", "washer_m20", "washer_m33", "nut_m12", "nut_m16", "nut_m20"):
        for dim, keyf in (("view", lambda x: x["view"]), ("profile", lambda x: x["profile"]),
                          ("state", lambda x: x["state"]),
                          ("px", lambda x: next(f"{a}-{b}" for a, b in bins if a <= x["px"] < b)),
                          ("clutter", lambda x: "clutter" if x["clutter"] else "task")):
            grp = defaultdict(lambda: defaultdict(list))
            for m in models:
                for x in G[m]:
                    if "bench" in x["set"] and x["frame"] == "s0" and x["cls"] == c:
                        grp[keyf(x)][m].append(x)
            for gk in sorted(grp):
                L.append(f"  {c:11s} {dim:7s} {gk:11s} " + " ".join(
                    f"{m[:14]}: {_wilson(sum(x['found_cls'] for x in grp[gk][m]), len(grp[gk][m]))} "
                    f"(n {len(grp[gk][m])})" for m in models))
    # paired object-level change vs base
    if base in models:
        L.append(f"\n### paired per-object change vs {base} (bench step-0, class-correct): gained / lost")
        idx = {m: {(x["frame_key"], x["cls"], x["px"]): x for x in G[m]} for m in models}
        for m in models:
            if m == base:
                continue
            for c in NAMES:
                keys = [k for k, x in idx[base].items() if x["cls"] == c and "bench" in x["set"]
                        and x["frame"] == "s0" and k in idx[m]]
                gain = sum(idx[m][k]["found_cls"] and not idx[base][k]["found_cls"] for k in keys)
                lost = sum(idx[base][k]["found_cls"] and not idx[m][k]["found_cls"] for k in keys)
                L.append(f"  {m:16s} {c:13s} n {len(keys):5d} +{gain:4d} -{lost:4d} net {gain - lost:+d} "
                         f"({(gain - lost) / max(len(keys), 1):+.3f})")
    # confusions of washers
    L.append("\n### bench step-0 washer predictions when found (wrong class counts)")
    for m in models:
        cnt = defaultdict(lambda: defaultdict(int))
        for x in G[m]:
            if "bench" in x["set"] and x["frame"] == "s0" and x["cls"].startswith(("washer", "nut_m12", "nut_m16", "nut_m20")):
                cnt[x["cls"]][x["pred"] or "MISS"] += 1
        L.append(f"  {m}: " + "; ".join(f"{c}: " + ", ".join(f"{p} {n}" for p, n in sorted(v.items(), key=lambda t: -t[1])[:4])
                                        for c, v in sorted(cnt.items())))
    return "\n".join(L)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "aug":
    # derived washer-clutter copies, validated by the engine itself (invalid copies are dropped)
    kind = sys.argv[2] if len(sys.argv) > 2 else "washer"
    made = write_aug_pack(random.Random(20261128 if kind == "washer" else 20261129), kind)
    AUG_DIR = AUG_DIR if kind == "washer" else AUG_DIR_N
    sys.path.insert(0, str(ROOT / "tools"))
    sys.path.insert(0, str(ROOT))
    from fastener_pack import _engine
    tabletop = _engine()
    bad = 0
    for tid in list(made):
        path = ROOT / AUG_DIR / f"{tid}.json"
        try:
            tabletop.TableTask.from_pack(json.loads(path.read_text()), path.parent)
        except (ValueError, KeyError, TypeError) as exc:
            print(f"drop {tid}: {exc}")
            path.unlink()
            bad += 1
    (ROOT / AUG_DIR / "_map.txt").write_text("".join(f"{n} {t}\n" for n, t in made.items()))
    print(f"{len(made) - bad} derived tasks in {AUG_DIR} ({bad} dropped)")

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "report":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("file")
    ap.add_argument("--base", default="det_alex_v1")
    ap.add_argument("--min-px", type=int, default=40)
    a = ap.parse_args()
    print(report(json.loads(Path(a.file).read_text()), a.base, a.min_px))
