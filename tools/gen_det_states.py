"""Detector data for the part states the camera path gets wrong (det_states_v1), plus the frozen bench det_bench_v1.

Same YOLO-pose schema as tools/gen_det_data.py (14 classes, 6 keypoints, team bolt convention, min_px 40, out-of-frame
keypoints vis=0): the label code is imported from there (`_label_rows`, `_W`), not copied. What is new is the state of
the parts and where the wrist camera is:

  place  no teacher. After the engine's reset (room, light, tints, camera and fixture jitter of the public profile, or
         of profiles/eval.json for 1 scene in 4) the state parts are set by qpos, then physics settles ~300 steps:
           washer_on_seat   a washer lying over a bore or a hex pocket (all 4 washers x all 6 seats)
           washer_on_bolt   a washer on a bolt standing on its head, resting on the head or jammed up the shank
           through_washer   a bolt seated in a bore through a washer lying over it
           nut_in_pocket    a nut in a hex pocket (its own size 3/4, a smaller nut 1/4)
           bolt_in_bore     a bolt standing in a bore (its own size 3/4, a smaller bolt 1/4)
           tilted           a nut or washer leaning on the fixture face or on another part, or on edge (nuts)
           held             a part in the closed gripper at the teacher's carry / place / verify heights
         Every task also has 1-2 free parts and the profile's clutter, so free-part recall stays in the mix. Wrist
         views: the gripperframe site U(0.04, 0.20) m above the target's top, or at 0.05 / 0.08 / 0.14 (relook_h) /
         0.22 m (VERIFY), gripper yaw on the grasp axis +-20 deg. Both tripods for every scene (at HOME, plus some
         arm-occluded ones). Truncated and finger-occluded instances are kept.
  roll   NoisyTruthSource teacher rollouts (public tasks, configs/fastener_tasks_v3 / _v4 / _hl1): frames at every
         teacher hint (hover = relook, grasped, place_pre, released, verify) and 60 % of the phase changes (approach,
         descend, close, lift, carry, insert, release, verify, push, ...), plus every 90 steps.

Every label row has a state tag MEASURED from the simulator after settling (`instance_state`, not the intended
state), written to states/<shard>.jsonl next to the shards: one JSON line per frame with the per-row tags in label
order. A place scene whose intended state did not survive the settle still keeps its frames, under the measured tags.

Shards (tar: images/<split>/*.jpg + labels/<split>/*.txt; split val = seed % 10 == 0) go to the Modal volume
alex-det:/team-det/data/<name>/shards/ (shard prefixes pl_ / ro_ for the `modes` filter of tools/gen_det_hard.py's
_assemble). Rendering: EGL on L40S, --procs processes per GPU.

    MODAL_PROFILE=jellyfishbound RC_ENGINE=<pack>/engine modal run tools/gen_det_states.py::gen \
        --name det_states_v1 --place-scenes 2100 --roll-episodes 300 --seed0 960000
    ... ::gen --name det_bench_v1 --bench 1 --place-scenes 400 --roll-episodes 100 --seed0 990000   # frozen bench
    ... ::merge --name det_states_v1            # states.jsonl + the per-state / per-class count table
    ... ::evaluate --name det_bench_v1 --models det_real_v3,<sweep model>
"""
from __future__ import annotations

import io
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
ENGINE = Path(os.environ.get("RC_ENGINE", "/home/deploy/team/pack-60b22ac/x/reality-check-practice/engine"))
CLASSES = Path(os.environ.get("RC_CLASSES", "/home/deploy/team/weights-det-real-v3/det_real_v3/perception/classes.json"))
# stand-in packs not on main yet (PR #61 v4, PR #55 hl1): a folder holding configs/fastener_tasks_v4 and _hl1
EXTRA_PACKS = Path(os.environ.get("RC_EXTRA_PACKS", "/home/deploy/team/dt0-packs"))
IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4", "notes"]
VOL = modal.Volume.from_name(os.environ.get("RC_DET_VOLUME", "alex-det"), create_if_missing=True)
BASE = "/vol/team-det"
GPU = [g for g in os.environ.get("RC_STATES_GPU", "L40S,A10G,L4").split(",") if g] or None   # fallbacks: L40S is often short

render_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.15.0", "torchvision==0.29.2", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                 "scipy==1.18.1", "pyyaml==6.0.4")
    .env({"RC_ENGINE": "/engine", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "1", "MUJOCO_GL": "egl",
          "PYOPENGL_PLATFORM": "egl", "RC_FASTENER": "/repo/submission/fastener_v3",
          "NVIDIA_DRIVER_CAPABILITIES": "all"})
    .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
    .add_local_file(str(CLASSES), "/classes.json")
    .add_local_dir(str(EXTRA_PACKS / "configs"), "/extra", ignore=IGNORE)
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)
eval_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.15.0", "torchvision==0.29.2")
    .pip_install("numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0", "scipy==1.18.1",
                 "pyyaml==6.0.4", "ultralytics==8.4.216", "pandas")
    .env({"YOLO_OFFLINE": "1"})
    .add_local_file(str(CLASSES), "/classes.json")
)
app = modal.App(os.environ.get("RC_STATES_APP", "dt0-det-states"))
_W: dict = {}

CAMS = ("wrist", "left", "right")
FAMILIES = ("washer_on_seat", "washer_on_bolt", "through_washer", "nut_in_pocket", "bolt_in_bore", "tilted", "held")
BOLTS = ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100")
NUTS = ("nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30", "nut_m36")
WASHERS = ("washer_m12", "washer_m16", "washer_m20", "washer_m33")
KIT = BOLTS + NUTS + WASHERS
BORE = {"bolt_m16x50": "bore_m16", "bolt_m24x70": "bore_m24", "bolt_m30x100": "bore_m30"}
POCKET = {"nut_m24": "hex_m24", "nut_m30": "hex_m30", "nut_m36": "hex_m36"}
SEATS = ("bore_m16", "bore_m24", "bore_m30", "hex_m24", "hex_m30", "hex_m36")
# washers whose hole clears the shank (inner diameters 13 / 17 / 21 / 34 mm; shanks 16 / 24 / 30 mm)
PAIRS = (("bolt_m16x50", "washer_m16"), ("bolt_m16x50", "washer_m20"), ("bolt_m16x50", "washer_m33"),
         ("bolt_m24x70", "washer_m33"), ("bolt_m30x100", "washer_m33"))
HEIGHTS = (0.05, 0.08, 0.14, 0.22)          # close re-look, pre-grasp, relook_h, VERIFY
SETTLE = 300                                # physics steps (5 ms) after setting the state
# spawn pads in the engine's reference layout (shifted with the fixture): used only by the free distractors
PADS = ((0.62, -0.30), (0.80, -0.30), (0.95, -0.18), (0.70, -0.12))


# ------------------------------------------------------------------------------------------- the place pack

def place_pack(out: Path) -> dict[str, tuple[str, ...]]:
    """Write the synthetic task pack the place scenes run on; return task_id -> state parts (ids == kit names).
    One task per state part set: 4 washer, 6 nut, 5 bolt+washer pair tasks, each with free distractors so that
    every kit part also appears free, and two clutter parts the profile may bring in."""
    tasks: dict[str, tuple[str, ...]] = {}
    for w in WASHERS:
        tasks[f"dst_{w}"] = (w,)
    for n in NUTS:
        tasks[f"dst_{n}"] = (n,)
    for b, w in PAIRS:
        tasks[f"dst_{b.split('_')[1].split('x')[0]}_{w}"] = (b, w)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(4242)
    for k, (tid, main) in enumerate(sorted(tasks.items())):
        others = [p for p in KIT if p not in main]
        rng.shuffle(others)
        # distractors: up to 4 parts in all (engine limit); bolts only as parts, nuts/washers also as clutter
        free = [others.pop(0)] + ([others.pop(0)] if len(main) == 1 else [])
        if len(main) == 1 and not any(p in BOLTS for p in (*main, *free)):
            free.append(BOLTS[k % 3])
        parts = [*main, *free][:4]
        clutter = [p for p in others if p not in BOLTS and p not in parts][:2]
        doc = {
            "task_id": tid, "kind": "tabletop", "visibility": "public",
            "instruction": f"Put the {main[0].split('_')[0]} in the tray.",
            "description": "det_states_v1 synthetic scene (parts are re-posed by tools/gen_det_states.py)",
            "parts": [{"id": p, "part": p, "spawn": {"xy": list(PADS[i]), "jitter": [0.02, 0.02], "yaw_deg": 0,
                                                     "yaw_jitter_deg": 180,
                                                     **({"pose": {"lying": 3, "standing": 1, "leaning": 1}}
                                                        if p in BOLTS else {"pose": {"lying": 4, "on_edge": 1}}
                                                        if p in NUTS else {})}}
                      for i, p in enumerate(parts)],
            "goals": [{"part": main[0], "seat": "tray"}],
            "clutter": [{"part": c} for c in clutter],
            "notes": "Our own synthetic detector-data scene, not organiser content.",
        }
        (out / f"{tid}.json").write_text(json.dumps(doc, indent=1))
    prof = ROOT / "configs/champion_gate/standins/profiles/eval.json"
    if prof.exists():
        (out / "profiles").mkdir(exist_ok=True)
        (out / "profiles" / "eval.json").write_text(prof.read_text())
    return tasks


# ------------------------------------------------------------------------------------------- per process setup

def _setup(pack: str) -> None:
    """Per process: one task pack (and its eval profile) registered before the cell exists."""
    for p in ("/repo", "/repo/tools", os.environ.get("RC_FASTENER", "")):
        if p and p not in sys.path:
            sys.path.insert(0, p)
    os.chdir("/repo" if Path("/repo").exists() else str(ROOT))
    import gen_det_data as G
    from eval_fastener import limit_threads
    from fastener_pack import register_pack
    limit_threads()
    if pack == "place":
        pdir = Path(os.environ.get("RC_DST_PACK", "/tmp/dst_pack"))
        _W["place_tasks"] = place_pack(pdir)
        pack = str(pdir)
    if pack:
        register_pack(pack)
    from rc.sim.tabletop_env import _import_engine
    _import_engine()
    from rc_engine.tasks import variation
    # the pack's own eval profile (v4 / hl1), else the champion gate's eval-like one (public tasks, v3, place)
    for d in (pack, "configs/champion_gate/standins"):
        if d and variation.load_eval_profile(d) is not None:
            break
    from rc.sim.tabletop_env import TabletopCell
    spec = json.loads(Path("/classes.json" if Path("/classes.json").exists() else CLASSES).read_text())
    G._W["name_to_id"] = spec["name_to_id"]
    G._W["fixture_kpts"] = spec["keypoints"]["fixture"]
    _W["G"] = G
    _W["cell"] = TabletopCell(render=False)
    _W["pack"] = pack


# ------------------------------------------------------------------------------------------- geometry helpers

def _np():
    import numpy as np
    return np


def _yaw_quat(yaw: float):
    np = _np()
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def _mat_quat(R):
    import mujoco
    np = _np()
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q


def _rot(axis, ang):
    np = _np()
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def _rz(yaw):
    return _rot((0, 0, 1), yaw)


def down_mat(x_yaw: float):
    """Gripperframe pointing down (team kinematics convention): +z down, +x at x_yaw, fingers open along +y."""
    np = _np()
    c, s = math.cos(x_yaw), math.sin(x_yaw)
    return np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])


def ik(e, p, R, q0, iters: int = 80):
    """Damped least squares on the engine model itself (so the 7pi/8 tool clocking is whatever the engine has).
    Returns q (6,) or None when the site misses the pose by more than 3 mm / 2 deg."""
    import mujoco
    np = _np()
    m = e.model
    d = _W.get("ik_data")
    if d is None or _W.get("ik_model") is not m:
        d = mujoco.MjData(m)
        _W["ik_data"], _W["ik_model"] = d, m
    d.qpos[:] = e.data.qpos
    d.qpos[:6] = q0
    lo, hi = m.jnt_range[:6, 0], m.jnt_range[:6, 1]
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(iters):
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        cur_p = d.site_xpos[e.tip].copy()
        cur_R = d.site_xmat[e.tip].reshape(3, 3)
        ep = p - cur_p
        Re = R @ cur_R.T
        ang = math.acos(max(-1.0, min(1.0, (np.trace(Re) - 1) / 2)))
        if ang < 1e-6:
            er = np.zeros(3)
        else:
            er = ang / (2 * math.sin(ang)) * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
        if np.linalg.norm(ep) < 0.001 and ang < 0.01:
            break
        mujoco.mj_jacSite(m, d, jp, jr, e.tip)
        J = np.vstack([jp[:, :6], jr[:, :6]])
        err = np.concatenate([ep, er])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
        n = np.linalg.norm(dq)
        if n > 0.3:
            dq *= 0.3 / n
        d.qpos[:6] = np.clip(d.qpos[:6] + dq, lo, hi)
    mujoco.mj_kinematics(m, d)
    ok = np.linalg.norm(p - d.site_xpos[e.tip]) < 0.003
    Re = R @ d.site_xmat[e.tip].reshape(3, 3).T
    ok = ok and math.acos(max(-1.0, min(1.0, (np.trace(Re) - 1) / 2))) < math.radians(2.0)
    # the camera must stay above the table and the elbow up (no flipped wrist through the table)
    if "robot_bodies" not in _W or _W.get("rb_model") is not m:
        root = int(m.body_rootid[m.site_bodyid[e.tip]])
        _W["robot_bodies"] = np.array([b for b in range(1, m.nbody) if int(m.body_rootid[b]) == root])
        _W["rb_model"] = m
    ok = ok and float(d.xpos[_W["robot_bodies"], 2].min()) > 0.005
    return d.qpos[:6].copy() if ok else None


def part_top(e, name: str) -> float:
    """Highest point of a part (its body-frame extremes rotated into the world)."""
    np = _np()
    tp = e._parts[name]
    part = tp.part
    pos, R = _pose(e, name)
    if part.shape == "bolt":
        r = 0.5 * part.across_flats
        ends = [pos + R[:, 0] * x for x in (part.tip_x, part.head_local_x + 0.5 * part.head_height)]
        return float(max(p[2] for p in ends) + r * math.sqrt(max(0.0, 1 - R[2, 0] ** 2)))
    r = 0.5 * (part.across_flats * 1.155 if part.shape == "nut" else part.outer_diameter)
    h = 0.5 * part.thickness
    return float(pos[2] + abs(R[2, 2]) * h + r * math.sqrt(max(0.0, 1 - R[2, 2] ** 2)))


def _pose(e, name: str):
    np = _np()
    p, q = e.part_pose(name)
    return np.asarray(p, float), np.asarray(q, float).reshape(3, 3) if np.asarray(q).size == 9 else _quat_mat(q)


def _quat_mat(q):
    import mujoco
    np = _np()
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def instance_state(e, name: str) -> str:
    """Measured state of one part from the simulator (used as the row tag in both modes)."""
    np = _np()
    part = e._parts[name].part
    pos, R = _pose(e, name)
    tip = e.data.site_xpos[e.tip]
    closed = float(e.data.ctrl[e.grip_act]) > 0.5 * (e.grip_open_ctrl + e.grip_closed_ctrl)
    if closed and np.linalg.norm(pos - tip) < 0.06 and pos[2] > 0.02 + part.lying_radius:
        return "held"
    if part.shape == "bolt":
        ax = R[:, 0]
        tilt = math.degrees(math.asin(min(1.0, abs(ax[2]))))       # 90 = vertical
        for sid, s in e.seats.items():
            if s.kind == "hole_vertical" and np.hypot(*(pos[:2] - np.asarray(s.xy))) < s.radius + 0.006 \
                    and tilt > 60 and pos[2] < s.top_z + part.length:
                under = []
                for w, tw in e._parts.items():
                    if tw.part.shape == "washer" and w != name:
                        pw = np.asarray(e.part_pose(w)[0])
                        if np.hypot(*(pw[:2] - np.asarray(s.xy))) < 0.012 and abs(pw[2] - s.top_z) < 0.012:
                            under.append(w)
                return "through_washer" if under else "bolt_in_bore"
        if tilt > 75:
            return "bolt_standing"
        return "bolt_lying" if tilt < 12 else "bolt_leaning"
    tilt = math.degrees(math.acos(min(1.0, abs(R[2, 2]))))           # 0 = flat
    for sid, s in e.seats.items():
        if s.kind == "tray":
            continue
        rad = s.radius if s.kind == "hole_vertical" else s.apothem
        if np.hypot(*(pos[:2] - np.asarray(s.xy))) < rad + 0.012 and s.floor_z - 0.005 < pos[2] < s.top_z + 0.03:
            if part.shape == "nut":
                return "nut_in_pocket" if s.kind == "hex_pocket" and pos[2] < s.top_z else "nut_on_seat"
            return "washer_on_seat"
    if part.shape == "washer":
        for b, tb in e._parts.items():
            if tb.part.shape == "bolt":
                pb, Rb = _pose(e, b)
                if abs(Rb[2, 0]) > 0.95:      # standing (either way up): washer around its shank?
                    if np.hypot(*(pos[:2] - pb[:2])) < 0.5 * part.hole + 0.004 and pos[2] > 0.0:
                        return "washer_on_bolt"
    if tilt > 75:
        return "on_edge"
    if tilt > 12:
        return "tilted"
    tr = e.seats.get("tray")
    if tr is not None:
        lx, ly = _rz(-tr.yaw)[:2, :2] @ (pos[:2] - np.asarray(tr.xy))
        if abs(lx) < tr.half[0] and abs(ly) < tr.half[1] and pos[2] < tr.top_z + 0.02:
            return "in_tray"
    return "free"


# ------------------------------------------------------------------------------------------- labelling

def label_frame(cell, masks, cam: str, w: int, h: int):
    """(rows, tags, unlabelled): rows from gen_det_data._label_rows, called one part at a time so each row is known
    to belong to one part (its state tag); `unlabelled` counts visible parts (>= 40 mask px) that got no row."""
    np = _np()
    G = _W["G"]
    e = cell.env
    cm = masks[cam]
    rows, tags, unl = [], [], 0
    empty = np.zeros_like(cm["fixture"])
    for name in e.part_body:
        if name not in cm:
            continue
        r = G._label_rows(cell, {cam: {name: cm[name], "fixture": empty}}, cam, w, h, 40)
        if r:
            rows += r
            tags.append((name, e._parts[name].part.part_id, _W["states"].get(name, "free")))
        elif int(cm[name].sum()) >= 40 and G._W["name_to_id"].get(e._parts[name].part.part_id) is not None:
            unl += 1
    fx = G._label_rows(cell, {cam: {"fixture": cm["fixture"]}}, cam, w, h, 40)
    if fx:
        rows += fx
        tags.append(("fixture", "fixture", "fixture"))
    return rows, tags, unl


def grab(e, cam: str):
    np = _np()
    c = next(c for c in e.spec.cameras if c.name == cam)
    return np.asarray(e._grab(e.data, cam, (c.width, c.height)))


class Writer:
    """Frames straight into one tar shard + the per-frame state lines."""

    def __init__(self, local_tar: str):
        self.tar = tarfile.open(local_tar, "w")
        self.lines: list[dict] = []
        self.n = 0

    def add(self, img, rows, meta: dict) -> None:
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=90, subsampling=0)
        split, stem = meta["split"], meta["stem"]
        txt = ("\n".join(rows) + ("\n" if rows else "")).encode()
        for nm, data in ((f"images/{split}/{stem}.jpg", buf.getvalue()), (f"labels/{split}/{stem}.txt", txt)):
            ti = tarfile.TarInfo(nm)
            ti.size = len(data)
            self.tar.addfile(ti, io.BytesIO(data))
        self.lines.append(meta)
        self.n += 1

    def close(self) -> None:
        self.tar.close()


def save_views(cell, wr: Writer, base: dict, cams, rng: random.Random, extra: dict | None = None) -> None:
    """Render + label the given cameras of the current state (one segmentation pass for all of them)."""
    e = cell.env
    import mujoco
    mujoco.mj_forward(e.model, e.data)
    _W["states"] = {n: instance_state(e, n) for n in e.part_body if e.part_pose(n)[0][2] > -0.1}
    masks = cell.masks()
    for cam in cams:
        img = grab(e, cam)
        h, w = img.shape[:2]
        rows, tags, unl = label_frame(cell, masks, cam, w, h)
        stem = f"{base['prefix']}_{base['seed']}_{base['k']:03d}_{cam}"
        meta = {"stem": stem, "split": "val" if base["seed"] % 10 == 0 else "train", "cam": cam, "mode": base["mode"],
                "task": base["task"], "seed": base["seed"], "profile": base["profile"], "family": base.get("family", ""),
                "rows": [t[1] + ":" + t[2] for t in tags], "unlabelled": unl, **(extra or {})}
        wr.add(img, rows, meta)
    base["k"] += 1


# ------------------------------------------------------------------------------------------- place mode

def _free_xy(e, rng: random.Random, r: float, avoid: list) -> tuple[float, float] | None:
    """A table spot inside the spawn area, clear of the fixture and of `avoid` [(xy, radius)]."""
    from rc_engine.tasks import tabletop as T
    np = _np()
    for _ in range(60):
        x, y = rng.uniform(T.SPAWN_X[0] + 0.03, 0.90), rng.uniform(T.SPAWN_Y[0] + 0.05, T.SPAWN_Y[1] - 0.02)
        if e.fixture_pose.distance((x, y)) < r + 0.02:
            continue
        if math.hypot(x, y) > 0.95:
            continue
        if all(np.hypot(x - a[0][0], y - a[0][1]) > r + a[1] + 0.012 for a in avoid):
            return x, y
    return None


def _occupied(e, skip: set[str]) -> list:
    out = []
    for n, tp in e._parts.items():
        p = e.part_pose(n)[0]
        if n not in skip and p[2] > -0.1:
            out.append(((float(p[0]), float(p[1])), tp.part.footprint))
    return out


def _set(e, name, pos, R) -> None:
    e._set_part(e.data, name, _np().asarray(pos, float), _mat_quat(R))


def _settle(e, steps: int = SETTLE, pin=None) -> None:
    """Physics with the arm held at its ctrl targets; `pin` parts are re-set every step (a jammed washer), or a
    callable giving them per step (a held part following the site)."""
    import mujoco
    for _ in range(steps):
        mujoco.mj_step(e.model, e.data)
        pins = pin() if callable(pin) else (pin or {})
        for n, (p, q) in pins.items():
            e._set_part(e.data, n, p, q)
    e._refresh_scene_kinematics()


def _held_pin(e):
    def f():
        n, (dp, dR) = _W["held_rel"]
        Rs = e.data.site_xmat[e.tip].reshape(3, 3)
        return {n: (e.data.site_xpos[e.tip] + Rs @ dp, _mat_quat(Rs @ dR))}
    return f


def _head_up_R():
    """Bolt body +x (toward the head) pointing up."""
    np = _np()
    return np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float)


def _head_down_R():
    np = _np()
    return np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)


def place_state(cell, family: str, main: tuple[str, ...], rng: random.Random) -> dict | None:
    """Set the family's state on the reset scene; return {targets: [part/seat names], yaw: grasp-axis yaws, info}."""
    from rc_engine.tasks.tabletop import Goal
    np = _np()
    e = cell.env
    seats = e.seats
    info: dict = {"family": family}
    yaw_fix = float(e.fixture_pose.yaw)
    if family == "washer_on_seat":
        w = main[0]
        sid = rng.choice(SEATS)
        s = seats[sid]
        part = e._parts[w].part
        off = rng.uniform(0, 0.004)
        a = rng.uniform(0, 2 * math.pi)
        top = s.top_z if (s.kind == "hole_vertical" or part.outer_diameter > 2 * s.apothem) else s.floor_z
        pos = [s.xy[0] + off * math.cos(a), s.xy[1] + off * math.sin(a), top + 0.5 * part.thickness + 0.001]
        _set(e, w, pos, _rz(rng.uniform(-math.pi, math.pi)))
        _settle(e)
        info["seat"] = sid
        return {"targets": [w], "info": info}
    if family in ("washer_on_bolt", "through_washer", "bolt_in_bore"):
        b = main[0]
        bp = e._parts[b].part
        if family == "bolt_in_bore":
            sid = BORE[b] if rng.random() < 0.75 or b == "bolt_m30x100" else rng.choice(
                [BORE[x] for x in BOLTS if BOLTS.index(x) > BOLTS.index(b)])
            pos, _ = e.seated_pose(Goal(part=b, seat=sid))
            pos = np.asarray(pos) + np.array([rng.uniform(-0.002, 0.002), rng.uniform(-0.002, 0.002), 0.002])
            _set(e, b, pos, _rz(rng.uniform(-math.pi, math.pi)) @ _head_up_R())
            _settle(e)                # the pair's washer stays where the reset put it (a free decoy)
            info["seat"] = sid
            return {"targets": [b], "info": info}
        w = main[1]
        wp = e._parts[w].part
        if family == "through_washer":
            sid = BORE[b]
            s = seats[sid]
            _set(e, w, [s.xy[0], s.xy[1], s.top_z + 0.5 * wp.thickness + 0.0005], _rz(rng.uniform(-math.pi, math.pi)))
            rest = s.top_z + wp.thickness
            yaw = rng.uniform(-math.pi, math.pi)
            Rb = _rz(yaw) @ _head_up_R()
            _set(e, b, [s.xy[0], s.xy[1], rest - bp.under_head_x + 0.001], Rb)
            _settle(e)
            info["seat"] = sid
            return {"targets": [b, w], "info": info}
        # washer on a bolt standing on its head on the table
        avoid = _occupied(e, set(main))
        xy = _free_xy(e, rng, bp.footprint * 0.5 + wp.outer_diameter * 0.5, avoid)
        if xy is None:
            return None
        Rb = _rz(rng.uniform(-math.pi, math.pi)) @ _head_down_R()
        zb = 0.5 * (bp.length + bp.head_height)
        _set(e, b, [xy[0], xy[1], zb + 0.0005], Rb)
        _settle(e, 60)
        jam = rng.random() < 0.4
        under = bp.head_height                            # bearing face height (head down, head top on the table)
        if jam:
            frac = rng.uniform(0.3, 0.8)
            z = under + frac * bp.length
            tilt = math.radians(rng.uniform(4, 10))
            Rw = _rz(rng.uniform(-math.pi, math.pi)) @ _rot((1, 0, 0), tilt)
            pw = np.array([xy[0], xy[1], z])
            _set(e, w, pw, Rw)
            _settle(e, pin={w: (pw, _mat_quat(Rw))})
            info["jammed"] = round(frac, 2)
        else:
            _set(e, w, [xy[0], xy[1], under + 0.5 * wp.thickness + 0.002], _rz(rng.uniform(-math.pi, math.pi)))
            _settle(e)
        return {"targets": [w, b], "info": info}
    if family == "nut_in_pocket":
        n = main[0]
        if n in POCKET and rng.random() < 0.75:
            sid = POCKET[n]
        else:
            sid = rng.choice([POCKET[x] for x in POCKET if NUTS.index(x) >= NUTS.index(n)] or list(POCKET.values()))
        pos, quat = e.seated_pose(Goal(part=n, seat=sid))
        R = _quat_mat(quat) @ _rz(math.radians(rng.uniform(-8, 8)) if rng.random() < 0.3 else 0.0)
        pos = np.asarray(pos) + np.array([0, 0, rng.uniform(0.0005, 0.004)])
        _set(e, n, pos, R)
        _settle(e)
        info["seat"] = sid
        return {"targets": [n], "info": info}
    if family == "tilted":
        n = main[0]
        part = e._parts[n].part
        rad = 0.5 * (part.across_flats * 1.155 if part.shape == "nut" else part.outer_diameter)
        mode = rng.choice(["fixture", "part", "edge"] if part.shape == "nut" else ["fixture", "part"])
        if mode == "edge":
            alpha = math.radians(90)
            xy = _free_xy(e, rng, rad, _occupied(e, {n}))
            if xy is None:
                return None
            yaw = rng.uniform(-math.pi, math.pi)
            Rn = _rz(yaw) @ _rot((1, 0, 0), alpha)
            _set(e, n, [xy[0], xy[1], rad + 0.001], Rn)
            _settle(e)
            info["lean"] = "edge"
            return {"targets": [n], "info": info}
        alpha = math.radians(rng.uniform(20, 80))
        if mode == "fixture":
            c = e.fixture_pose.corners()
            i = rng.randrange(4)
            a, b2 = c[i], c[(i + 1) % 4]
            t = rng.uniform(0.2, 0.8)
            pt = a + t * (b2 - a)
            edge = (b2 - a) / np.linalg.norm(b2 - a)
            nrm = np.array([edge[1], -edge[0]])
            if np.dot(nrm, pt - np.mean(c, 0)) < 0:
                nrm = -nrm
            base_xy = pt
        else:
            others = [x for x in e._parts if x != n and e.part_pose(x)[0][2] > -0.1 and e.part_pose(x)[0][2] < 0.06]
            if not others:
                return None
            o = rng.choice(others)
            po = np.asarray(e.part_pose(o)[0])
            ro = e._parts[o].part.footprint * (0.4 if e._parts[o].part.shape == "bolt" else 1.0)
            ang = rng.uniform(-math.pi, math.pi)
            nrm = np.array([math.cos(ang), math.sin(ang)])
            base_xy = po[:2] + nrm * ro
            edge = np.array([-nrm[1], nrm[0]])
        # disk normal tilted by alpha from vertical about the edge, top leaning toward the wall
        R = _rot((edge[0], edge[1], 0), -alpha) @ _rz(rng.uniform(-math.pi, math.pi))
        dist = rad * math.cos(alpha) + 0.5 * part.thickness * math.sin(alpha) + 0.002
        xy = base_xy + nrm * dist
        if e.fixture_pose.distance(xy) < 0.002 and mode != "fixture":
            return None
        z = rad * math.sin(alpha) + 0.5 * part.thickness * math.cos(alpha) + 0.002
        _set(e, n, [xy[0], xy[1], z], R)
        _settle(e)
        info["lean"] = mode
        return {"targets": [n], "info": info}
    if family == "held":
        n = main[-1] if rng.random() < 0.5 else main[0]
        part = e._parts[n].part
        kind = rng.choice(["transit", "place_pre", "verify", "lift"])
        if kind == "transit":
            p = np.array([rng.uniform(0.45, 0.85), rng.uniform(-0.35, 0.15), 0.30])
        elif kind in ("place_pre", "verify"):
            s = seats[rng.choice(list(seats))]
            p = np.array([s.xy[0], s.xy[1], s.top_z + (rng.uniform(0.04, 0.10) if kind == "place_pre" else 0.22)])
        else:
            xy = _free_xy(e, rng, 0.03, []) or (0.7, -0.2)
            p = np.array([xy[0], xy[1], rng.uniform(0.06, 0.12)])
        x_yaw = yaw_fix + rng.choice([0, math.pi / 2, math.pi, -math.pi / 2]) + math.radians(rng.uniform(-30, 30))
        Rs = down_mat(x_yaw)
        q = None
        from rc_engine.tasks.tabletop import HOME_Q
        for seed_q in (HOME_Q, np.asarray(HOME_Q) + np.array([0.4, 0, 0, 0, 0, 0]), np.asarray(HOME_Q) - np.array([0.4, 0, 0, 0, 0, 0])):
            q = ik(e, p, Rs, np.asarray(seed_q, float))
            if q is not None:
                break
        if q is None:
            return None
        e.data.qpos[:6] = q
        e.data.qvel[:6] = 0
        e.data.ctrl[:6] = q
        e.data.ctrl[e.grip_act] = e.grip_open_ctrl
        import mujoco
        mujoco.mj_forward(e.model, e.data)
        site = e.data.site_xpos[e.tip].copy()
        Rsite = e.data.site_xmat[e.tip].reshape(3, 3).copy()
        if part.shape == "bolt":
            if rng.random() < 0.5:     # lying across the fingers, gripped on the shank
                Rp = Rsite.copy()       # body +x along the site x, perpendicular to the finger axis (+y)
                gx = rng.uniform(part.tip_x + 0.012, part.under_head_x - 0.006)
                info["grip"] = "shank"
            else:                       # hanging head up, gripped on the head (bore insertion)
                Rp = np.column_stack([np.array([0, 0, 1.0]), Rsite[:, 0], np.cross([0, 0, 1.0], Rsite[:, 0])])
                gx = part.head_local_x
                info["grip"] = "head"
            pos = site - Rp[:, 0] * gx
        else:
            ax = Rsite[:, 1] if part.shape == "nut" else Rsite[:, 0]
            Rp = np.column_stack([ax, np.cross([0, 0, 1.0], ax), [0, 0, 1.0]])
            pos = site.copy()
            info["grip"] = "flat"
        # the part rides in the site frame (pinned) while the fingers close on it: the pose a grasp leaves
        _set(e, n, pos, Rp)
        e.data.ctrl[e.grip_act] = e.grip_closed_ctrl
        rel = (Rsite.T @ (pos - site), Rsite.T @ Rp)
        _W["held_rel"] = (n, rel)
        _settle(e, pin=_held_pin(e))
        info["carry"] = kind
        info["held_q"] = [round(float(x), 4) for x in q]
        return {"targets": [n], "info": info, "held": n, "q": q}
    raise ValueError(family)


def grasp_yaw(e, name: str) -> float:
    """Site x_yaw that lines the fingers up the way the teacher grasps this part (random where any yaw works)."""
    np = _np()
    if name not in e._parts:
        return float(np.random.uniform(-math.pi, math.pi))
    part = e._parts[name].part
    pos, R = _pose(e, name)
    if part.shape == "bolt" and abs(R[2, 0]) < 0.7:              # lying: fingers across the shank
        return math.atan2(R[1, 0], R[0, 0])
    if part.shape == "nut" and abs(R[2, 2]) > 0.7:               # flat nut: fingers on two flats (+x faces)
        return math.atan2(R[1, 0], R[0, 0]) + math.pi / 2
    if part.shape == "nut":                                      # on edge: fingers on the two faces
        return math.atan2(R[1, 2], R[0, 2]) + math.pi / 2
    return math.atan2(R[1, 0], R[0, 0])


def wrist_views(cell, wr: Writer, base: dict, targets: list[str], n: int, rng: random.Random) -> None:
    """n wrist poses over the targets (heights over the part top), the tripods now and then (arm occlusion)."""
    from rc_engine.tasks.tabletop import HOME_Q
    np = _np()
    e = cell.env
    import mujoco
    q_save = e.data.qpos[:6].copy()
    done = 0
    tries = 0
    while done < n and tries < 3 * n:
        tries += 1
        t = targets[done % len(targets)] if rng.random() < 0.8 else rng.choice(
            [x for x in e._parts if e.part_pose(x)[0][2] > -0.1] + list(SEATS))
        if t in e._parts:
            c = np.asarray(e.part_pose(t)[0], float)
            top = part_top(e, t)
        else:
            s = e.seats[t]
            c = np.array([s.xy[0], s.xy[1], s.top_z])
            top = s.top_z
        hh = rng.uniform(0.04, 0.20) if rng.random() < 0.5 else rng.choice(HEIGHTS)
        p = np.array([c[0] + rng.uniform(-0.015, 0.015), c[1] + rng.uniform(-0.015, 0.015), top + hh])
        yaw = (grasp_yaw(e, t) if t in e._parts else float(e.seats[t].yaw)) + math.radians(rng.uniform(-20, 20))
        if rng.random() < 0.5:
            yaw += math.pi                                        # both finger orders (the camera sits on -x)
        q = None
        for sq in (q_save, np.asarray(HOME_Q, float)):
            q = ik(e, p, down_mat(yaw), np.asarray(sq, float))
            if q is not None:
                break
        if q is None:
            continue
        e.data.qpos[:6] = q
        mujoco.mj_forward(e.model, e.data)
        cams = ["wrist"] + [c for c in ("left", "right") if rng.random() < 0.10]
        save_views(cell, wr, base, cams, rng, {"target": t, "height": round(hh, 3), "close": hh <= 0.10})
        done += 1
    e.data.qpos[:6] = q_save
    mujoco.mj_forward(e.model, e.data)


def place_scene(job: dict, wr: Writer) -> dict:
    """One place scene: reset (profile variation), set a state, settle, render the views."""
    np = _np()
    cell = _W["cell"]
    task, seed, profile, family = job["task"], int(job["seed"]), job["profile"], job["family"]
    rng = random.Random(seed * 31 + 7)
    cell._get(task).profile = profile
    cell.reset(task, seed)
    e = cell.env
    main = _W["place_tasks"][task]
    st = place_state(cell, family, main, rng)
    if st is None:
        return {"seed": seed, "frames": 0, "skipped": family}
    base = {"prefix": f"pl_{family}", "seed": seed, "k": 0, "mode": "place", "task": task, "profile": profile,
            "family": family}
    intended = {t: family for t in st["targets"]}
    extra = {"intended": intended, **{k: v for k, v in st["info"].items() if k not in ("family",)}}
    # tripods at the settled state (arm at HOME or holding the part)
    save_views(cell, wr, base, ["left", "right"] + (["wrist"] if st.get("held") else []), rng, extra)
    measured = {t: _W["states"].get(t) for t in st["targets"]}
    if st.get("held"):
        # carry the part to two more poses by driving the servo targets (physics keeps it in the hand)
        from rc_engine.tasks.tabletop import HOME_Q
        import mujoco
        q0 = np.asarray(st["q"], float)
        for _ in range(2):
            p = e.data.site_xpos[e.tip] + np.array([rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12),
                                                     rng.uniform(-0.06, 0.08)])
            p[2] = max(p[2], 0.14)
            yaw = math.atan2(e.data.site_xmat[e.tip].reshape(3, 3)[1, 0], e.data.site_xmat[e.tip].reshape(3, 3)[0, 0])
            q1 = ik(e, p, down_mat(yaw + math.radians(rng.uniform(-25, 25))), q0)
            if q1 is None:
                continue
            pin = _held_pin(e)
            for i in range(1, 101):
                e.data.ctrl[:6] = q0 + (q1 - q0) * i / 100
                mujoco.mj_step(e.model, e.data)
                for n, (pp, qq) in pin().items():
                    e._set_part(e.data, n, pp, qq)
            _settle(e, 40, pin=pin)
            q0 = q1
            cams = ["wrist"] + [c for c in ("left", "right") if rng.random() < 0.4]
            save_views(cell, wr, base, cams, rng, {**extra, "carry2": True})
    else:
        wrist_views(cell, wr, base, st["targets"], job.get("wrist", 8), rng)
    return {"seed": seed, "frames": base["k"], "family": family, "intended": intended, "measured": measured}


# ------------------------------------------------------------------------------------------- roll mode

class _HintTap:
    """Wraps the teacher's state source: forwards everything, tells the recorder about each hint."""

    def __init__(self, src, rec):
        self._src, self._rec = src, rec

    def hint(self, event, part, step):
        self._rec.pending.append(f"{event}:{part}")
        return self._src.hint(event, part, step)

    def __getattr__(self, k):
        return getattr(self._src, k)


class StateRecorder:
    """run_episode recorder: frames at hints, phase changes and every `every` steps; wrist always, tripods p_side."""

    def __init__(self, wr: Writer, base: dict, rng: random.Random, every: int = 90, p_side: float = 0.30,
                 max_frames: int = 10 ** 6, p_phase: float = 0.6):
        self.wr, self.base, self.rng, self.every, self.p_side, self.p_phase = wr, base, rng, every, p_side, p_phase
        self.pending: list[str] = []
        self.last_phase = ""
        self.step = 0
        self.max_frames = max_frames
        self.events: list[tuple[int, str]] = []

    def begin(self, cell, obs, task_id, seed) -> None:
        self.cell = cell
        self._save("reset", ["wrist", "left", "right"])

    def add(self, dq, grip, res, phase: str, dq_clean=None) -> None:
        self.step += 1
        why = ""
        if self.pending:
            why = self.pending[-1].split(":", 1)[0]
            self.pending.clear()
        elif phase != self.last_phase and self.rng.random() < self.p_phase:
            why = (phase or "").split(":", 1)[0] or "phase"
        elif self.step % self.every == 0:
            why = "every"
        self.last_phase = phase
        if why:
            cams = ["wrist"] + [c for c in ("left", "right") if self.rng.random() < self.p_side]
            self._save(why, cams)

    def end(self, result) -> None:
        self.result = result

    def _save(self, why: str, cams) -> None:
        if self.base["k"] >= self.max_frames:
            return
        self.events.append((self.step, why))
        save_views(self.cell, self.wr, self.base, cams, self.rng,
                   {"step": self.step, "event": why, "phase": self.last_phase})


def roll_episode(job: dict, wr: Writer) -> dict:
    from rc.oracle.fastener_noisy import NoisyTruthSource
    from rc.oracle.fastener_sim import run_episode
    cell = _W["cell"]
    task, seed, profile = job["task"], int(job["seed"]), job["profile"]
    rng = random.Random(seed * 17 + 3)
    cell._get(task).profile = profile
    base = {"prefix": f"ro_{task}", "seed": seed, "k": 0, "mode": "roll", "task": task, "profile": profile,
            "family": "roll"}
    rec = StateRecorder(wr, base, rng, max_frames=job.get("max_frames", 10 ** 6))
    r = run_episode(cell, task, seed, nudge=False, recorder=rec, max_steps=job.get("max_steps", 900),
                    source=lambda c: _HintTap(NoisyTruthSource(c), rec))
    return {"seed": seed, "task": task, "frames": base["k"], "success": bool(r.get("success")),
            "steps": r.get("steps"), "error": r.get("error")}


# ------------------------------------------------------------------------------------------- jobs and shards

def run_jobs(pack: str, jobs: list[dict], local_tar: str, bench: bool = False) -> dict:
    """Child process: all jobs of one shard (same pack) into one tar + its state lines."""
    if _W.get("pack_key") != pack:
        _setup(pack)
        _W["pack_key"] = pack
    wr = Writer(local_tar)
    out, errs = [], []
    t0 = time.time()
    for job in jobs:
        try:
            if bench:                                   # one frame per scene / episode: a temporary writer
                tmp = Writer(local_tar + ".tmp")
                r = (place_scene if job["mode"] == "place" else roll_episode)(job, tmp)
                tmp.close()
                if tmp.lines:
                    pick = random.Random(job["seed"]).randrange(len(tmp.lines))
                    with tarfile.open(local_tar + ".tmp") as t:
                        meta = tmp.lines[pick]
                        img = t.extractfile(f"images/{meta['split']}/{meta['stem']}.jpg").read()
                        lab = t.extractfile(f"labels/{meta['split']}/{meta['stem']}.txt").read()
                    for nm, data in ((f"images/{meta['split']}/{meta['stem']}.jpg", img),
                                     (f"labels/{meta['split']}/{meta['stem']}.txt", lab)):
                        ti = tarfile.TarInfo(nm)
                        ti.size = len(data)
                        wr.tar.addfile(ti, io.BytesIO(data))
                    wr.lines.append(meta)
                    wr.n += 1
                    r["frames"] = 1
            else:
                r = (place_scene if job["mode"] == "place" else roll_episode)(job, wr)
            out.append(r)
        except Exception as exc:  # noqa: BLE001
            import traceback
            errs.append({"job": job, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()[-600:]})
    wr.close()
    return {"frames": wr.n, "lines": wr.lines, "results": out, "errors": errs, "seconds": round(time.time() - t0)}


@app.function(image=render_image, gpu=GPU, cpu=12.0, memory=40960, timeout=3 * 3600, volumes={"/vol": VOL},
              max_containers=int(os.environ.get("RC_STATES_MAX", "4")), retries=0)
def render_group(name: str, shards: list, procs: int = 10, bench: bool = False) -> dict:
    """One container (one GPU): `procs` spawn processes, each rendering whole shards (pack, jobs, shard name)."""
    import shutil
    import tempfile
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context
    t0 = time.time()
    out_dir = Path(f"{BASE}/data/{name}/shards")
    st_dir = Path(f"{BASE}/data/{name}/states")
    out_dir.mkdir(parents=True, exist_ok=True)
    st_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp())
    summary = {"shards": 0, "frames": 0, "errors": [], "results": []}
    with ProcessPoolExecutor(procs, mp_context=get_context("spawn")) as ex:
        futs = {ex.submit(run_jobs, pack, jobs, str(tmp / f"{sh}.tar"), bench): sh for pack, jobs, sh in shards}
        for f in as_completed(futs):
            sh = futs[f]
            try:
                r = f.result()
            except Exception as exc:  # noqa: BLE001
                summary["errors"].append({"shard": sh, "error": repr(exc)})
                continue
            shutil.copy2(tmp / f"{sh}.tar", out_dir / f"{sh}.tar")
            (st_dir / f"{sh}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in r["lines"]))
            (tmp / f"{sh}.tar").unlink()
            summary["shards"] += 1
            summary["frames"] += r["frames"]
            summary["errors"] += [{"shard": sh, **x} for x in r["errors"][:3]]
            summary["results"] += r["results"]
            VOL.commit()
            print(f"[render] {sh}: {r['frames']} frames, {len(r['errors'])} errors, {r['seconds']}s "
                  f"(container {time.time() - t0:.0f}s)", flush=True)
    summary["seconds"] = round(time.time() - t0)
    return summary


def plan(seed0: int, place_scenes: int, roll_episodes: int, shard_size: int, roll_shard: int,
         eval_frac: float = 0.25, wrist: int = 8, roll_seed0: int = 0, families: str = "", tag: str = "") -> list:
    """(pack, jobs, shard) triples. Place: family uniform, then the family's sizes uniform; roll: public x6 + v3 + v4
    + hl1 tasks. Seeds run up from seed0 (place) and seed0 + 6000 (roll); profile eval for 1 in 4."""
    sys.path.insert(0, str(ROOT))
    from tools.fastener_pack import pack_ids
    rng = random.Random(seed0)
    import tempfile
    tasks = place_pack(Path(tempfile.mkdtemp()))
    by_family = {
        "washer_on_seat": [f"dst_{w}" for w in WASHERS],
        "washer_on_bolt": [t for t, m in tasks.items() if len(m) == 2],
        "through_washer": [t for t, m in tasks.items() if len(m) == 2],
        "nut_in_pocket": [f"dst_{n}" for n in NUTS],
        "bolt_in_bore": {b: [t for t, m in tasks.items() if len(m) == 2 and m[0] == b] for b in BOLTS},
        "tilted": [f"dst_{p}" for p in NUTS + WASHERS],
        "held": sorted(tasks),
    }
    fams = [f for f in families.split(",") if f] or list(FAMILIES)
    place = []
    for i in range(place_scenes):
        fam = fams[i % len(fams)]
        opts = by_family[fam]
        task = rng.choice(opts[rng.choice(BOLTS)]) if isinstance(opts, dict) else rng.choice(opts)
        place.append({"mode": "place", "task": task, "seed": seed0 + i, "family": fam, "wrist": wrist,
                      "profile": "eval" if rng.random() < eval_frac else "public"})
    calls = []
    # group by task so a process rebuilds the engine env rarely
    place.sort(key=lambda j: (j["task"], j["seed"]))
    for i in range(0, len(place), shard_size):
        calls.append(("place", place[i:i + shard_size], f"pl{tag}_{len(calls):04d}"))
    packs = {"": ["bolt_to_tray", "bolt_and_nut_to_fixture"],
             "/repo/configs/fastener_tasks_v3": pack_ids(ROOT / "configs/fastener_tasks_v3"),
             "/extra/fastener_tasks_v4": pack_ids(EXTRA_PACKS / "configs/fastener_tasks_v4"),
             "/extra/fastener_tasks_hl1": pack_ids(EXTRA_PACKS / "configs/fastener_tasks_hl1")}
    weights = {"": 0.2, "/repo/configs/fastener_tasks_v3": 0.2, "/extra/fastener_tasks_v4": 0.3,
               "/extra/fastener_tasks_hl1": 0.3}
    roll = {k: [] for k in packs}
    for i in range(roll_episodes):
        pk = rng.choices(list(weights), weights=list(weights.values()))[0]
        roll[pk].append({"mode": "roll", "task": rng.choice(packs[pk]), "seed": (roll_seed0 or seed0 + 6000) + i,
                         "profile": "eval" if rng.random() < eval_frac else "public"})
    for pk, jobs in roll.items():
        for i in range(0, len(jobs), roll_shard):
            calls.append((pk, jobs[i:i + roll_shard], f"ro{tag}_{len(calls):04d}"))
    return calls


@app.local_entrypoint()
def gen(name: str = "det_states_v1", place_scenes: int = 2100, roll_episodes: int = 220, seed0: int = 960000,
        shard_size: int = 24, roll_shard: int = 4, gpus: int = 4, procs: int = 10, bench: int = 0, wrist: int = 8,
        only: str = "", roll_seed0: int = 0, dry: int = 0, families: str = "", tag: str = ""):
    calls = plan(seed0, place_scenes, roll_episodes, shard_size, roll_shard, wrist=wrist, roll_seed0=roll_seed0,
                 families=families, tag=tag)
    seeds = sorted(j["seed"] for c in calls for j in c[1])
    print(f"[gen] seeds {seeds[0]}-{seeds[-1]} ({len(seeds)} jobs, {len(set(seeds))} distinct)", flush=True)
    if dry:
        from collections import Counter
        print(Counter(j.get("family", j["mode"]) for c in calls for j in c[1]))
        print(Counter(j["profile"] for c in calls for j in c[1]))
        return
    if only:
        calls = [c for c in calls if c[2].startswith(only)]
    # interleave place and roll shards over the containers (roll shards are the slow ones)
    groups = [calls[g::gpus] for g in range(gpus)]
    print(f"[gen] {name}: {len(calls)} shards ({sum(len(c[1]) for c in calls)} jobs) on {gpus} x {GPU}, "
          f"{procs} procs each -> alex-det:/team-det/data/{name}", flush=True)
    t0 = time.time()
    tot, errs, results = 0, [], []
    for r in render_group.starmap([(name, g, procs, bool(bench)) for g in groups if g], order_outputs=False,
                                  return_exceptions=True):
        if isinstance(r, Exception):
            print(f"[gen] container error {r!r}", flush=True)
            continue
        tot += r["frames"]
        errs += r["errors"]
        results += r["results"]
        print(f"[gen] container done: {r['shards']} shards, {r['frames']} frames, {len(r['errors'])} errors, "
              f"{r['seconds']}s", flush=True)
    Path(f"/tmp/{name}_results.json").write_text(json.dumps({"results": results, "errors": errs}, default=str))
    print(json.dumps({"name": name, "frames": tot, "errors": len(errs), "error_samples": errs[:4],
                      "seconds": round(time.time() - t0)}, default=str))


# ------------------------------------------------------------------------------------------- merge + counts

@app.function(image=eval_image, cpu=4.0, memory=8192, timeout=1800, volumes={"/vol": VOL})
def merge_remote(name: str) -> dict:
    from collections import Counter, defaultdict
    root = Path(f"{BASE}/data/{name}")
    lines = []
    for p in sorted((root / "states").glob("*.jsonl")):
        lines += [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    (root / "states.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    inst = Counter()
    per_state_cls = defaultdict(Counter)
    frames = Counter()
    cams = Counter()
    close = Counter()
    unl = 0
    for x in lines:
        frames[x["mode"]] += 1
        cams[x["cam"]] += 1
        if x["cam"] == "wrist":
            close["close_or_episode" if (x["mode"] == "roll" or x.get("close")) else "far"] += 1
        unl += int(x.get("unlabelled", 0))
        for r in x["rows"]:
            cls, state = r.split(":", 1)
            inst[cls] += 1
            per_state_cls[state][cls] += 1
    tot = sum(v for k, v in inst.items() if k != "fixture")
    table = {s: dict(c) for s, c in sorted(per_state_cls.items())}
    out = {"frames": len(lines), "by_mode": dict(frames), "by_cam": dict(cams), "wrist_close": dict(close),
           "unlabelled_visible": unl, "instances_per_class": dict(inst),
           "class_share": {k: round(v / max(tot, 1), 4) for k, v in inst.items() if k != "fixture"},
           "instances_per_state": {s: sum(c.values()) for s, c in per_state_cls.items()}, "state_x_class": table}
    (root / "counts.json").write_text(json.dumps(out, indent=1))
    VOL.commit()
    return out


@app.local_entrypoint()
def merge(name: str = "det_states_v1", out: str = ""):
    r = merge_remote.remote(name)
    if out:
        Path(out).write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k != "state_x_class"}, indent=1))
    names = sorted({c for v in r["state_x_class"].values() for c in v})
    print(f"{'state':16s} " + " ".join(f"{n.replace('bolt_', 'b').replace('nut_', 'n').replace('washer_', 'w')[:7]:>7s}"
                                       for n in names) + "   total")
    for s, c in r["state_x_class"].items():
        print(f"{s:16s} " + " ".join(f"{c.get(n, 0):7d}" for n in names) + f" {sum(c.values()):7d}")


# ------------------------------------------------------------------------------------------- offline metric

def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


@app.function(image=eval_image, gpu=os.environ.get("RC_EVAL_GPU", "L40S") or None, cpu=8.0, memory=32768, timeout=3600,
              volumes={"/vol": VOL})
def eval_remote(name: str, models: list[str], conf: float = 0.20) -> dict:
    """Per-instance recall / class accuracy on a states dataset (det_bench_v1), by measured state x view."""
    import numpy as np
    from ultralytics import YOLO
    root = Path(f"{BASE}/data/{name}")
    data = Path("/tmp/data")
    meta = {}
    for sh in sorted((root / "shards").glob("*.tar")):
        st = root / "states" / f"{sh.stem}.jsonl"
        if not st.exists():             # another lane's frames in a shared folder (no state tags): not ours to score
            continue
        with tarfile.open(sh) as t:
            t.extractall(data, filter="data")
        for x in (json.loads(l) for l in st.read_text().splitlines() if l.strip()):
            meta[x["stem"]] = x
    names = json.loads(Path("/classes.json").read_text())["names"]
    imgs = sorted(data.glob("images/*/*.jpg"))
    import torch
    dev = 0 if torch.cuda.is_available() else "cpu"
    out = {}
    for mname in models:
        model = YOLO(f"{BASE}/weights/{mname}/perception/detector.pt", task="pose")
        rows = []
        for i in range(0, len(imgs), 64):
            batch = imgs[i:i + 64]
            res = model.predict([str(p) for p in batch], device=dev, verbose=False, conf=conf, iou=0.55)
            for p, r in zip(batch, res):
                h, w = r.orig_shape
                m = meta.get(p.stem, {})
                tags = m.get("rows", [])
                lab = (p.parent.parent.parent / "labels" / p.parent.name / (p.stem + ".txt")).read_text().split("\n")
                lab = [ln for ln in lab if len(ln.split()) >= 5]
                bx = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
                cl = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else np.zeros(0, int)
                kp = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else np.zeros((0, 6, 2))
                for li, ln in enumerate(lab):
                    v = ln.split()
                    c, cx, cy, bw, bh = int(v[0]), *map(float, v[1:5])
                    k = np.array(list(map(float, v[5:]))).reshape(-1, 3) * np.array([w, h, 1.0])
                    if bw * w * bh * h < 150:
                        continue
                    b = ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
                    ious = [_iou(b, tuple(bb)) for bb in bx]
                    j = int(np.argmax(ious)) if ious else -1
                    st = tags[li].split(":", 1)[1] if li < len(tags) else "?"
                    rec = {"cls": names[c], "state": st, "cam": m.get("cam", "?"), "mode": m.get("mode", "?"),
                           "step": m.get("step", 0), "family": m.get("family", "")}
                    if j >= 0 and ious[j] >= 0.5:
                        rec["found"], rec["pred"] = 1, names[cl[j]]
                        if k[0, 2] == 2:
                            rec["k0"] = float(np.hypot(*(kp[j, 0] - k[0, :2])))
                    else:
                        rec["found"] = 0
                    rows.append(rec)
        out[mname] = rows
    return out


def bench_summary(rows: list) -> dict:
    """The B1 pass-bar metrics plus the full state x view recall table."""
    from collections import defaultdict
    def rate(xs, f):
        return (round(sum(f(x) for x in xs) / len(xs), 3), len(xs)) if xs else (None, 0)
    side = [x for x in rows if x["cam"] != "wrist"]
    wrist_late = [x for x in rows if x["cam"] == "wrist" and x["found"] and (x["mode"] == "place" or x["step"] > 0)]
    out = {
        "seated_washer_side_recall": rate([x for x in side if x["cls"].startswith("washer")
                                           and x["state"] in ("washer_on_seat", "washer_on_bolt")], lambda x: x["found"]),
        "free_part_recall": rate([x for x in rows if x["state"] in ("free", "bolt_lying")], lambda x: x["found"]),
    }
    for c in ("nut_m36", "nut_m24", "bolt_m30x100"):
        out[f"wrist_late_cls_acc_{c}"] = rate([x for x in wrist_late if x["cls"] == c], lambda x: x["pred"] == x["cls"])
    g = defaultdict(list)
    for x in rows:
        g[(x["state"], "wrist" if x["cam"] == "wrist" else "side")].append(x)
    out["state_view"] = {f"{s}/{v}": {"n": len(xs), "recall": rate(xs, lambda x: x["found"])[0],
                                      "cls_acc": rate([x for x in xs if x["found"]], lambda x: x["pred"] == x["cls"])[0]}
                         for (s, v), xs in sorted(g.items())}
    return out


@app.local_entrypoint()
def evaluate(name: str = "det_bench_v1", models: str = "det_real_v3", out: str = ""):
    res = eval_remote.remote(name, models.split(","))
    summ = {m: bench_summary(rows) for m, rows in res.items()}
    if out:
        Path(out).write_text(json.dumps({"summary": summ, "rows": res}, default=str))
    print(json.dumps(summ, indent=1))
