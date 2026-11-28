"""Part-state head training data on Modal: engine-truth crops + labels per part per camera view (statehead).

Each Modal call renders one (mode, profile) group of scenes on an L40S (EGL, ~10 processes per GPU) and writes one
shard to the volume `alex-statehead` (naturefiaqueduct): shards/<name>/<shard>.tar holding
  crops/<id>.jpg      192x192 context crops (tools/statehead_labels.py: CTX x the visible-mask box)
  rows.jsonl          one label row per crop (schema in statehead_labels.py) + frame / scene keys
  frames.jsonl        per frame: cameras (K, T_world_cam) and every part's world head / tip / centre / axis / class
Split: val = scenes with crc32(task|seed) % 20 == 0 (5 %, never trained on; the offline gate's held-out set).

Modes
  s0       step-0 views (3 cameras) + 6 wrist close-ups at the teacher's look heights 0.05 / 0.08 / 0.14 / 0.22 m
           (+0.30) above random parts / seats (side views kept p 0.4) + 2 random arm poses (arm occlusion)
  seated   goal-state scenes: the engine's _seat_goals + settle (bolts head-up in bores, washers on bolts, nuts in
           pockets), p 0.3 one goal part left where it spawned; then as s0
  ep       privileged-teacher rollouts (truth state): frames every 30 steps and at push / relook / insert / release
           phase changes (parts in hand, mid-push, seated), max 600 steps
Profiles (process-global, so one per call): public | w20 (team stand-in eval profile: fixture 6 cm / 20 deg,
cameras 2.5 cm / 2.5 deg, 3 touching clutter) | cap (fixture 6 cm / 35 deg, cameras 5 cm / 4 deg, 4 touching
clutter, wide light: the eval-like cap profile).
Packs: public tasks, configs/fastener_tasks_v3 (incl. cov2 / cov3), configs/fastener_tasks_v4 (minus the 8 champion
gate stand-ins), configs/fastener_coverage_v1, configs/fastener_stress_v1 (G2). Never hl1 / jl1 / champion_gate.
Seeds from 5_000_000 (clear of every eval range).

    MODAL_PROFILE=naturefiaqueduct RC_ENGINE=<a4979fc>/engine modal run tools/gen_statehead_data.py::gen \
        --name sh_v1 --s0-scenes 12000 --seated-scenes 1500 --episodes 500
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

import modal

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ.get("RC_ENGINE", "/home/deploy/team/pack-new-1510/x/reality-check-practice/engine"))
IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4", "notes",
          "configs/fastener_tasks_hl1", "configs/fastener_tasks_jl1", "configs/judged_like_v1", "configs/champion_gate"]
GPU = os.environ.get("RC_SH_GPU", "L40S") or None
NPROC = int(os.environ.get("RC_SH_NPROC", "10"))
VOL = modal.Volume.from_name("alex-statehead", create_if_missing=True)
PACKS = {"v3": "configs/fastener_tasks_v3", "v4": "configs/fastener_tasks_v4", "cov": "configs/fastener_coverage_v1",
         "g2": "configs/fastener_stress_v1"}
GATE_STANDINS = {"v4_03_tray_nut_m12", "v4_09_tray_washer_m12", "v4_15_bore_bolt_m30x100",
                 "v4_21_over_washer_m33_bore_m30", "v4_26_onbolt_washer_m16_bolt_m16",
                 "v4_28_onbolt_washer_m33_bolt_m30", "v4_44_multi2o_0", "v4_45_multi2o_1"}
PUBLIC = ("bolt_to_tray", "bolt_and_nut_to_fixture")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                 "scipy==1.18.1", "pyyaml==6.0.4")
    .env({"RC_ENGINE": "/engine", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "1",
          "MUJOCO_GL": "egl" if GPU else "osmesa", "PYOPENGL_PLATFORM": "egl" if GPU else "osmesa",
          "RC_FASTENER": "/repo/submission/fastener_v3"})
    .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)
app = modal.App("alex-statehead-gen")
_W: dict = {}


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
    return "val" if zlib.crc32(f"{task}|{seed}".encode()) % 20 == 0 else "train"


# ------------------------------------------------------------------------------------------- worker process

def _setup(profile: str, only_pack: str = "") -> None:
    for p in ("/repo", "/repo/tools", os.environ["RC_FASTENER"]):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir("/repo")
    from fastener_pack import register_pack
    for p in ([only_pack] if only_pack else PACKS.values()):     # generated packs reuse v4-style ids: alone
        register_pack(p)
    doc = profile_doc(profile)
    if doc is not None:
        d = Path(f"/tmp/prof_{profile}_{os.getpid()}/profiles")   # per process: no read / write race
        d.mkdir(parents=True, exist_ok=True)
        (d / "eval.json").write_text(json.dumps(doc))
        from rc_engine.tasks import variation
        variation.load_eval_profile(d.parent)
    from rc.sim.tabletop_env import TabletopCell
    _W["cell"] = TabletopCell()
    _W["profile"] = profile
    _W["only_pack"] = Path(only_pack).name if only_pack else ""


def _held(cell) -> set:
    """Parts in the gripper: within 6 cm of the tool tip and off the table."""
    import numpy as np
    e = cell.env
    try:
        tip = np.asarray(e.data.site_xpos[e.tip], float)
    except Exception:  # noqa: BLE001
        return set()
    out = set()
    for n in e.part_body:
        p = np.asarray(e.part_pose(n)[0], float)
        if p[2] > 0.03 and float(np.linalg.norm(p - tip)) < 0.06:
            out.add(n)
    return out


def _emit(store: list, frames: list, key: dict, images: dict, rng: random.Random, side_keep: float) -> None:
    import statehead_labels as L
    from PIL import Image
    cell = _W["cell"]
    masks = cell.masks()
    cams = [c for c in ("left", "right", "wrist") if c == "wrist" or side_keep >= 1.0 or rng.random() < side_keep]
    held = _held(cell)
    fid = f"{key['mode']}|{key.get('gpack', '')}|{key['profile']}|{key['task']}|{key['seed']}|{key['frame']}"
    for row, crop in L.view_rows(cell, masks, images, cams=cams, held=held):
        buf = io.BytesIO()
        Image.fromarray(crop).save(buf, format="JPEG", quality=92)
        row.update(key)
        row["fid"] = fid
        row["id"] = f"{zlib.crc32(fid.encode()):08x}_{row['cam'][0]}_{row['part']}"
        store.append((row, buf.getvalue()))
    ft = L.frame_truth(cell, cams)
    ft.update(key)
    ft["fid"] = fid
    ft["held"] = sorted(held)
    frames.append(ft)


LOOK_H = (0.05, 0.08, 0.14, 0.22, 0.30)     # the teacher's wrist look heights (+ one higher survey height)


def _arm_poses(rng: random.Random, n_close: int, n_rand: int):
    """Wrist close-ups above random parts / seats at the teacher's look heights (+-1.5 cm, xy +-3 cm, any wrist yaw),
    then random perturbations of home (arm occlusion of the side cameras)."""
    import math
    import numpy as np
    from vlm_local.classical.kinematics import HOME_Q, BoundedDampedIK, down_mat  # type: ignore
    ik = BoundedDampedIK()
    e = _W["cell"].env
    active = [n for n in e.part_body if e.part_pose(n)[0][2] > -0.1]
    targets = [np.asarray(e.part_pose(n)[0], float) for n in active] * 2
    targets += [np.array([s.xy[0], s.xy[1], s.top_z]) for s in e.seats.values()]
    out = []
    for _ in range(n_close):
        t = rng.choice(targets)
        h = rng.choice(LOOK_H) + rng.uniform(-0.015, 0.015)
        p = np.array([t[0] + rng.uniform(-0.03, 0.03), t[1] + rng.uniform(-0.03, 0.03), t[2] + h])
        out.append(np.asarray(ik.solve(p, down_mat(rng.uniform(-math.pi, math.pi)), np.asarray(HOME_Q, float)).q, float))
    for _ in range(n_rand):
        out.append(np.asarray(HOME_Q, float) + np.array([rng.uniform(-0.6, 0.6), rng.uniform(-0.35, 0.25),
                                                          rng.uniform(-0.4, 0.4), rng.uniform(-0.5, 0.5),
                                                          rng.uniform(-0.4, 0.4), rng.uniform(-1.5, 1.5)]))
    return out


def _scene(mode: str, task: str, seed: int) -> tuple[list, list, str | None]:
    import mujoco
    import numpy as np
    cell = _W["cell"]
    rng = random.Random(seed * 7 + len(task))
    store, frames = [], []
    key = {"mode": mode, "profile": _W["profile"], "task": task, "seed": seed, "split": split_of(task, seed),
           "gpack": _W.get("only_pack", "")}
    try:
        cell._get(task).profile = "public" if _W["profile"] == "public" else "eval"
        if mode == "ep":
            from rc.oracle.fastener_sim import run_episode

            class Rec:
                last = ""
                n = 0

                def begin(self, c, obs, task_id, s):
                    _emit(store, frames, dict(key, frame="s0000", phase="reset"), obs.images, rng, 1.0)

                def add(self, dq, grip, res, phase, dq_clean=None):
                    self.n += 1
                    head = (phase or "").split(":", 1)[0]
                    changed = phase != self.last
                    self.last = phase
                    if self.n % 30 == 0 or (changed and head in {"push", "relook", "insert", "release", "verify",
                                                                  "centre", "stall", "carry", "lift"}):
                        _emit(store, frames, dict(key, frame=f"s{self.n:04d}", phase=head), res.obs.images, rng, 1.0)

                def end(self, result):
                    pass
            run_episode(cell, task, seed, nudge=True, recorder=Rec(), max_steps=600)
            return store, frames, None
        obs = cell.reset(task, seed, nudge=rng.random() < 0.2)
        e = cell.env
        if mode == "seated":
            import types  # noqa: F401
            keep = {}
            goals = list(getattr(getattr(e, "task", None), "goals", []) or [])
            if goals and rng.random() < 0.3:
                g = rng.choice(goals)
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
            images = {k: np.asarray(v) for k, v in e._obs().images.items()}
        else:
            images = obs.images
        _emit(store, frames, dict(key, frame="c00", phase="step0"), images, rng, 1.0)
        for ci, q in enumerate(_arm_poses(rng, 6, 2)):
            e.data.qpos[:6] = q
            e.data.qvel[:] = 0
            mujoco.mj_forward(e.model, e.data)
            images = {k: np.asarray(v) for k, v in e._obs().images.items()}
            _emit(store, frames, dict(key, frame=f"c{ci + 1:02d}", phase="close" if ci < 6 else "rand"), images,
                  rng, 0.4)
        return store, frames, None
    except Exception as exc:  # noqa: BLE001
        return store, frames, f"{type(exc).__name__}: {exc}"


def _job(args):
    mode, task, seed = args
    t0 = time.time()
    st, fr, err = _scene(mode, task, int(seed))
    return st, fr, err, task, seed, time.time() - t0


@app.function(image=image, gpu=GPU, cpu=float(NPROC + 2), memory=4096 * NPROC // 2 + 4096, timeout=3 * 3600,
              volumes={"/vol": VOL}, max_containers=int(os.environ.get("RC_SH_MAX", "8")), retries=1)
def render_chunk(name: str, mode: str, profile: str, jobs: list, shard: str, only_pack: str = "") -> dict:
    import tempfile
    from multiprocessing import get_context
    t0 = time.time()
    local = Path(tempfile.mkdtemp()) / f"{shard}.tar"
    n_crop, n_frame, errs, secs = 0, 0, [], []
    with tarfile.open(local, "w") as tar, get_context("spawn").Pool(NPROC, initializer=_setup,
                                                                       initargs=(profile, only_pack)) as pool:
        rows_buf, frames_buf = io.StringIO(), io.StringIO()
        for st, fr, err, task, seed, dt in pool.imap_unordered(_job, [(mode, t, s) for t, s in jobs]):
            secs.append(dt)
            if err:
                errs.append({"task": task, "seed": seed, "error": err})
            for row, jpg in st:
                ti = tarfile.TarInfo(f"crops/{row['id']}.jpg")
                ti.size = len(jpg)
                tar.addfile(ti, io.BytesIO(jpg))
                rows_buf.write(json.dumps(row) + "\n")
                n_crop += 1
            for f in fr:
                frames_buf.write(json.dumps(f) + "\n")
                n_frame += 1
        for nm, buf in (("rows.jsonl", rows_buf), ("frames.jsonl", frames_buf)):
            data = buf.getvalue().encode()
            ti = tarfile.TarInfo(nm)
            ti.size = len(data)
            tar.addfile(ti, io.BytesIO(data))
    out_dir = Path(f"/vol/shards/{name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copy2(local, out_dir / f"{shard}.tar")
    VOL.commit()
    return {"shard": shard, "mode": mode, "profile": profile, "crops": n_crop, "frames": n_frame,
            "n_err": len(errs), "errors": errs[:3], "scene_s_mean": round(sum(secs) / max(len(secs), 1), 1),
            "seconds": round(time.time() - t0)}


@app.local_entrypoint()
def gen(name: str = "sh_v1", s0_scenes: int = 12000, seated_scenes: int = 1500, episodes: int = 500,
        chunk: int = 60, ep_chunk: int = 20, seed0: int = 5_000_000, smoke: int = 0, gen_packs: str = "",
        gen_scenes: int = 0, gen_seated: int = 0, washer_boost: float = 3.0):
    sys.path.insert(0, str(ROOT / "tools"))
    from fastener_pack import pack_ids
    rng = random.Random(seed0)
    pools = {"pub": list(PUBLIC)}
    for k, p in PACKS.items():
        pools[k] = [t for t in pack_ids(ROOT / p) if t not in GATE_STANDINS]
    pack_w = {"pub": 0.2, "v3": 0.2, "v4": 0.25, "cov": 0.25, "g2": 0.1}
    prof_w = {"public": 0.5, "w20": 0.2, "cap": 0.3}

    def pick(wd):
        x, acc = rng.random(), 0.0
        for k, w in wd.items():
            acc += w
            if x < acc:
                return k
        return k

    groups: dict[tuple[str, str], list] = {}
    s = seed0
    for mode, n in (("s0", s0_scenes), ("seated", seated_scenes), ("ep", episodes)):
        for _ in range(n):
            pk = pick(pack_w)
            if mode == "seated" and pk == "g2":
                pk = "v4"
            groups.setdefault((mode, pick(prof_w)), []).append((rng.choice(pools[pk]), s))
            s += 1
    calls = []
    for (mode, prof), jobs in sorted(groups.items()):
        size = ep_chunk if mode == "ep" else chunk
        for i in range(0, len(jobs), size):
            calls.append((name, mode, prof, jobs[i:i + size], f"{mode}_{prof}_{len(calls):04d}", ""))
    # generated v4-style packs (tools/gen_standins.py --seed N: all 13 kit parts, adjacent sizes, decoys), one pack
    # per call; washer-goal tasks weighted up (thin flat washers: the sweep's top pickup misses)
    for gp in (p for p in gen_packs.split(",") if p):
        ids = pack_ids(ROOT / gp)
        w = [washer_boost if ("washer" in t or "over" in t or "onbolt" in t) else 1.0 for t in ids]
        tag = Path(gp).name
        for mode, n in (("s0", gen_scenes), ("seated", gen_seated)):
            gj: dict = {}
            for _ in range(n):
                gj.setdefault(pick(prof_w), []).append((rng.choices(ids, weights=w)[0], s))
                s += 1
            for prof, jobs in sorted(gj.items()):
                for i in range(0, len(jobs), chunk):
                    calls.append((name, mode, prof, jobs[i:i + chunk], f"{mode}{tag}_{prof}_{len(calls):04d}", gp))
    rng.shuffle(calls)
    if smoke:
        calls = [(n_, m, p, j[:smoke], sh, gp) for n_, m, p, j, sh, gp in calls[-3:]]
    print(f"[gen] {len(calls)} calls, {sum(len(c[3]) for c in calls)} scenes -> alex-statehead:/shards/{name}",
          flush=True)
    t0, nc, nerr = time.time(), 0, 0
    for i, r in enumerate(render_chunk.starmap(calls, order_outputs=False, return_exceptions=True)):
        if isinstance(r, Exception):
            print(f"[gen] call error {r!r}", flush=True)
            continue
        nc += r["crops"]
        nerr += r["n_err"]
        print(f"[gen] {i + 1}/{len(calls)} {r['shard']} crops {r['crops']} frames {r['frames']} err {r['n_err']} "
              f"scene_s {r['scene_s_mean']} call_s {r['seconds']} | total crops {nc} err {nerr} "
              f"{time.time() - t0:.0f}s {r['errors'][:1]}", flush=True)
    print(json.dumps({"name": name, "calls": len(calls), "crops": nc, "job_errors": nerr,
                      "seconds": round(time.time() - t0)}))
