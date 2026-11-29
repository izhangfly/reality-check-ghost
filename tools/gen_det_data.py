"""Generate a YOLO-pose training set for the fastener detector from the official engine (perfect labels).

Schema = the organiser detector's (`perception/classes.json`): 14 classes, 6 keypoints each.
  bolt:    0 shank_axis_centre, 1 head_top_centre, 2 tip_centre (along the bolt axis, engine local +x = toward head)
  nut:     0 centre, 1 centre + 0.5*across_flats along local x, 2 ... along local y
  washer:  0 centre, 1 centre + 0.5*outer_diameter along local x, 2 ... along local y
  fixture: the top centres of bore_m16, bore_m24, bore_m30, hex_m24, hex_m30, hex_m36
Boxes come from the simulator's segmentation masks; a keypoint is visible (2) when it falls on its object's mask,
labelled-but-occluded (1) when in frame but off the mask, and absent (0) when outside the image.

Views per scene: the step-0 cameras, then arm poses that look down at random parts from 0.15-0.35 m (wrist close-ups
like the controller's) and random joint perturbations (arm occlusion of the side cameras).

    python tools/gen_det_data.py --out $RC_STORE/det/fast_v1 --scenes 400 --workers 6
    python tools/gen_det_data.py --out /tmp/det --scenes 400 --fast --force-workers 16    # big box / Modal

--fast writes byte-identical files (same seeds -> same JPEG and label sha256) about 1.3-2x faster: the side-view
skip draws are made before rendering (same RNG order), only the kept cameras are rendered and segmented (with the
engine's own renderer, part + fixture masks only), and keypoint visibility reads a 5x5 window instead of dilating
the whole mask. tools/modal_gen_det.py runs it on Modal GPUs and checks the identity.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))
sys.path.insert(0, os.environ.get("RC_FASTENER", str(HERE / "submission" / "fastener_v2")))

TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
CAMS = ("left", "right", "wrist")
_W: dict = {}

from eval_fastener import MAX_WORKERS, limit_threads  # noqa: E402


def _init(classes_path: str) -> None:
    limit_threads()
    from rc.sim.tabletop_env import TabletopCell
    _W["env"] = TabletopCell()
    spec = json.loads(Path(classes_path).read_text())
    _W["name_to_id"] = spec["name_to_id"]
    _W["fixture_kpts"] = spec["keypoints"]["fixture"]


def _keypoints_world(env, name: str) -> tuple[str, np.ndarray] | None:
    """(kit class, (3,3) world keypoints) of one part."""
    e = env.env
    tp = e._parts[name]
    part = tp.part
    pos, R = e.part_pose(name)
    pos = np.asarray(pos, float)
    R = np.asarray(R, float).reshape(3, 3)
    if part.shape == "bolt":
        head, tip = float(part.head_local_x), float(part.tip_x)
        mid = 0.5 * (head + tip)
        local = np.array([[mid - 0.5 * part.head_height, 0, 0], [head, 0, 0], [tip, 0, 0]])
    elif part.shape == "nut":
        r = 0.5 * part.across_flats
        local = np.array([[0, 0, 0], [r, 0, 0], [0, r, 0]])
    else:
        r = 0.5 * part.outer_diameter
        local = np.array([[0, 0, 0], [r, 0, 0], [0, r, 0]])
    return part.part_id, pos + local @ R.T


def _label_rows(env, masks: dict, cam: str, w: int, h: int, min_px: int, fast: bool = False,
                visible_kp_only: bool = False) -> list[str]:
    import cv2
    rows = []
    cm = masks[cam]
    e = env.env

    def row(cls_id: int, mask: np.ndarray, kw: np.ndarray) -> str | None:
        ys, xs = np.nonzero(mask)
        if len(xs) < min_px:
            return None
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        uv, front = env.project(cam, kw)
        dil = None if fast else cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        k = []
        for (u, v), f in zip(uv, front):
            if not f or not (0 <= u < w and 0 <= v < h):
                k += [0.0, 0.0, 0]
                continue
            iv, iu = int(v), int(u)
            if fast:   # == the 5x5 dilation read at (iv, iu); cv2 ignores pixels outside the image the same way
                on = mask[max(iv - 2, 0):iv + 3, max(iu - 2, 0):iu + 3].any()
            else:
                on = dil[iv, iu]
            vis = 2 if on else 1
            if vis == 1 and visible_kp_only:      # leaning scenes: a keypoint off the visible mask is absent
                k += [0.0, 0.0, 0]
                continue
            k += [u / w, v / h, vis]
        k += [0.0, 0.0, 0] * (6 - len(kw))
        cx, cy, bw, bh = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h
        return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} " + " ".join(
            f"{x:.6f}" if i % 3 != 2 else str(int(x)) for i, x in enumerate(k))

    for name in e.part_body:
        if name not in cm:
            continue
        kp = _keypoints_world(env, name)
        if kp is None:
            continue
        kit, kw = kp
        cid = _W["name_to_id"].get(kit)
        if cid is None:
            continue
        r = row(int(cid), cm[name], kw)
        if r:
            rows.append(r)
    # fixture: the six seat mouths, in the schema's order
    seats = e.seats
    kw = np.array([[seats[s].xy[0], seats[s].xy[1], seats[s].top_z] for s in _W["fixture_kpts"]])
    r = row(int(_W["name_to_id"]["fixture"]), cm["fixture"], kw)
    if r:
        rows.append(r)
    return rows


def _poses(env, rng: random.Random, n_close: int, n_rand: int) -> list[np.ndarray]:
    """Arm joint configurations: wrist looking down at random parts, plus random perturbations of home."""
    from vlm_local.classical.kinematics import HOME_Q, BoundedDampedIK, down_mat  # type: ignore
    ik = BoundedDampedIK()
    e = env.env
    active = [n for n in e.part_body if e.part_pose(n)[0][2] > -0.1]
    targets = [np.asarray(e.part_pose(n)[0], float) for n in active]
    targets += [np.array([s.xy[0], s.xy[1], s.top_z]) for s in e.seats.values()]
    out = []
    for _ in range(n_close):
        t = rng.choice(targets)
        p = np.array([t[0] + rng.uniform(-0.04, 0.04), t[1] + rng.uniform(-0.04, 0.04), t[2] + rng.uniform(0.15, 0.35)])
        q = ik.solve(p, down_mat(rng.uniform(-math.pi, math.pi)), np.asarray(HOME_Q, float)).q
        out.append(np.asarray(q, float))
    for _ in range(n_rand):
        out.append(np.asarray(HOME_Q, float) + np.array([rng.uniform(-0.6, 0.6), rng.uniform(-0.35, 0.25),
                                                          rng.uniform(-0.4, 0.4), rng.uniform(-0.5, 0.5),
                                                          rng.uniform(-0.4, 0.4), rng.uniform(-1.5, 1.5)]))
    return out


def _prepare(job: tuple) -> tuple:
    """Job = (task, seed, out, n_close, n_rand, pack[, profile[, profile_dir]]). Registers the job's pack once per
    process (several packs can share a process) and, for profile "eval", mounts <profile_dir>/profiles/eval.json
    once. Selects the profile the engine plays for this episode. Returns (task, seed, out, n_close, n_rand)."""
    task, seed, out, n_close, n_rand, pack = job[:6]
    profile = job[6] if len(job) > 6 and job[6] else ""
    profile_dir = job[7] if len(job) > 7 else ""
    if pack and pack not in _W.setdefault("packs", set()):
        from fastener_pack import register_pack
        register_pack(pack)
        _W["packs"].add(pack)
    env = _W["env"]
    if profile:
        if profile == "eval" and not _W.get("eval_profile"):
            from rc_engine.tasks.variation import load_eval_profile
            assert profile_dir and load_eval_profile(profile_dir), f"no profiles/eval.json in {profile_dir!r}"
            _W["eval_profile"] = True
        env._get(task).profile = profile   # a reset without options plays this profile
    return task, seed, out, n_close, n_rand


def scene(job: tuple) -> dict:
    import mujoco
    from PIL import Image
    task, seed, out, n_close, n_rand = _prepare(job)
    env = _W["env"]
    rng = random.Random(seed * 7 + len(task))
    n_img = 0
    try:
        obs = env.reset(task, seed, nudge=rng.random() < 0.2)
        e = env.env
        configs: list[np.ndarray | None] = [None] + _poses(env, rng, n_close, n_rand)
        for ci, q in enumerate(configs):
            if q is not None:
                e.data.qpos[:6] = q
                e.data.qvel[:] = 0
                mujoco.mj_forward(e.model, e.data)
                images = {k: np.asarray(v) for k, v in e._obs().images.items()}
            else:
                images = obs.images
            masks = env.masks()
            for cam in CAMS:
                if ci > 0 and cam != "wrist" and rng.random() < 0.6:
                    continue  # side views repeat a lot across arm poses; keep some for arm occlusion
                img = images[cam]
                h, w = img.shape[:2]
                rows = _label_rows(env, masks, cam, w, h, 40)
                tag = {"bolt_to_tray": "tray", "bolt_and_nut_to_fixture": "fixt"}.get(task, task.replace("cov_", ""))
                stem = f"{tag}_{seed}_{ci}_{cam}"
                split = "val" if seed % 10 == 0 else "train"
                Image.fromarray(img).save(f"{out}/images/{split}/{stem}.jpg", quality=90, subsampling=0)
                Path(f"{out}/labels/{split}/{stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
                n_img += 1
        return {"task": task, "seed": seed, "images": n_img}
    except Exception as exc:  # noqa: BLE001
        return {"task": task, "seed": seed, "images": n_img, "error": f"{type(exc).__name__}: {exc}"}


def scene_fast(job: tuple) -> dict:
    """scene() with the same outputs, byte for byte: the side-view skip draws come first (same RNG order: left,
    then right, for every arm pose ci > 0), then only the kept cameras are rendered and segmented."""
    import mujoco
    from PIL import Image
    if len(job) > 8 and job[8]:
        return (scene_lean if job[8] == "leaning" else scene_edge)(job)
    task, seed, out, n_close, n_rand = _prepare(job)
    env = _W["env"]
    rng = random.Random(seed * 7 + len(task))
    n_img = 0
    try:
        obs = env.reset(task, seed, nudge=rng.random() < 0.2)
        e = env.env
        configs: list[np.ndarray | None] = [None] + _poses(env, rng, n_close, n_rand)
        wanted = {"fixture", *e.part_body}
        for ci, q in enumerate(configs):
            keep = [cam for cam in CAMS if not (ci > 0 and cam != "wrist" and rng.random() < 0.6)]
            if q is not None:
                e.data.qpos[:6] = q
                e.data.qvel[:] = 0
                mujoco.mj_forward(e.model, e.data)
                images = {c.name: e._grab(e.data, c.name, (c.width, c.height)) for c in e.spec.cameras
                          if c.name in keep}
            else:
                images = obs.images
            masks = env.masks(cams=keep, names=wanted, shared_renderer=True)
            for cam in keep:
                img = np.asarray(images[cam])
                h, w = img.shape[:2]
                rows = _label_rows(env, masks, cam, w, h, 40, fast=True)
                tag = {"bolt_to_tray": "tray", "bolt_and_nut_to_fixture": "fixt"}.get(task, task.replace("cov_", ""))
                stem = f"{tag}_{seed}_{ci}_{cam}"
                split = "val" if seed % 10 == 0 else "train"
                Image.fromarray(img).save(f"{out}/images/{split}/{stem}.jpg", quality=90, subsampling=0)
                Path(f"{out}/labels/{split}/{stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
                n_img += 1
        return {"task": task, "seed": seed, "images": n_img}
    except Exception as exc:  # noqa: BLE001
        return {"task": task, "seed": seed, "images": n_img, "error": f"{type(exc).__name__}: {exc}"}


# ------------------------------------------------------------------ edge-nut scenes (job[8] == "edge_nuts")
EDGE_NUTS = ("nut_m12", "nut_m16", "nut_m20", "nut_m24")
EDGE_SIDE, EDGE_FAR, EDGE_WRIST = 3, 1, 4      # tripod placements near a side edge, of which far-side, wrist poses


def _touches_border(row: str, eps: float = 2e-4) -> bool:
    """A label row whose box touches the image border (the mask was cut by the frame)."""
    v = row.split()
    cx, cy, bw, bh = (float(x) for x in v[1:5])
    return cx - bw / 2 <= eps or cx + bw / 2 >= 1 - eps or cy - bh / 2 <= eps or cy + bh / 2 >= 1 - eps


def _place_on_edge(env, name: str, xy, yaw: float) -> None:
    """Teleport part `name` to table point xy as an ON-EDGE nut (the engine's own start pose), at rest."""
    import mujoco
    e = env.env
    tp = e._parts[name]
    st = e._start(tp, "on_edge", np.asarray(xy, float), yaw, e.fixture_pose)
    e._set_part(e.data, name, st.pos, st.quat)
    mujoco.mj_forward(e.model, e.data)


def _free_xy(env, name: str, xy, clear: float = 0.07) -> bool:
    """xy keeps `clear` m from every other active part and out of every seat (tray margin +5 cm)."""
    e = env.env
    for n in e.part_body:
        if n != name:
            p = e.part_pose(n)[0]
            if p[2] > -0.1 and np.hypot(p[0] - xy[0], p[1] - xy[1]) < clear:
                return False
    for s in e.seats.values():
        if s.kind == "tray":
            u, v = s.local(np.array([xy[0], xy[1], 0.0]))[:2]
            if abs(u) < s.half[0] + 0.05 and abs(v) < s.half[1] + 0.05:
                return False
        elif np.hypot(s.xy[0] - xy[0], s.xy[1] - xy[1]) < 0.06:
            return False
    return True


def _px_radius(env, cam: str, xyz, af: float) -> float:
    c = env._camera(cam)
    z = -((np.asarray(xyz, float) - c["T_world_cam"][:3, 3]) @ c["T_world_cam"][:3, :3])[2]
    return c["K"][0, 0] * 0.58 * af / max(z, 1e-3)


def _side_xy(env, rng, name: str, af: float, far: bool):
    """Table point where the nut sits partly across a tripod camera's left/right image edge (centre within about
    +-0.6 radius of the edge). far: x 0.80-0.90 m. Returns (xy, cam) or None."""
    w = env.mask_size[1]
    h = env.mask_size[0]
    for _ in range(60):
        xy = (rng.uniform(0.80, 0.90) if far else rng.uniform(0.42, 0.92), rng.uniform(-0.55, 0.55))
        cam = rng.choice(("left", "right"))
        pt = np.array([[xy[0], xy[1], 0.5 * af]])
        (u, v), front = (a[0] for a in env.project(cam, pt))
        if not front or not 0.04 * h < v < 0.96 * h:
            continue
        r = _px_radius(env, cam, pt[0], af)
        d = min(u, w - u) if 0 <= u <= w else (u if u < 0 else w - u)
        if -0.6 * r <= d <= 0.6 * r and _free_xy(env, name, xy):
            return xy, cam
    return None


def _wrist_top_q(env, rng, name: str):
    """Arm configuration whose wrist camera sees nut `name` across the TOP image edge (centre within +-0.6 radius
    of the top border, horizontally inside the frame), or None. The view is aimed straight at the nut from
    0.15-0.35 m, then slid along the camera's image-down axis by about half the view height."""
    import mujoco
    from vlm_local.classical.kinematics import HOME_Q, BoundedDampedIK, down_mat  # type: ignore
    e = env.env
    ik = BoundedDampedIK()
    tp = e._parts[name]
    af = tp.part.across_flats
    t = np.asarray(e.part_pose(name)[0], float)
    h, w = env.mask_size
    ci = e.model.camera("wrist").id
    half_tan = math.tan(math.radians(float(e.model.cam_fovy[ci])) / 2)
    for _ in range(8):
        zc = t[2] + rng.uniform(0.15, 0.35)
        yaw = rng.uniform(-math.pi, math.pi)
        q0 = np.asarray(ik.solve(np.array([t[0], t[1], zc]), down_mat(yaw), np.asarray(HOME_Q, float)).q, float)
        e.data.qpos[:6] = q0
        e.data.qvel[:] = 0
        mujoco.mj_forward(e.model, e.data)
        up = np.asarray(e.data.cam_xmat[ci]).reshape(3, 3)[:, 1].copy()
        depth = zc - t[2]
        shift = -up[:2] / max(np.linalg.norm(up[:2]), 1e-6) * depth * half_tan * rng.uniform(0.9, 1.1)
        q = np.asarray(ik.solve(np.array([t[0] + shift[0] - rng.uniform(-0.02, 0.02), t[1] + shift[1], zc]),
                                down_mat(yaw), q0).q, float)
        e.data.qpos[:6] = q
        mujoco.mj_forward(e.model, e.data)
        pt = np.array([[t[0], t[1], t[2]]])
        (u, v), front = (a[0] for a in env.project("wrist", pt))
        r = _px_radius(env, "wrist", pt[0], af)
        if front and -0.6 * r <= v <= 0.6 * r and 0.08 * w < u < 0.92 * w:
            return q
    return None


def scene_edge(job: tuple) -> dict:
    """Frames of ON-EDGE M12/M16/M20/M24 nuts partly cut by the image border (the detector reads them as bolts):
    the scene's nut is moved to table points where a tripod camera's left/right edge cuts it (one of them on the
    far side, x 0.80-0.90 m) and the wrist camera looks at it across its top edge. Written: every frame where an
    M12-M24 nut label touches the border, plus 1 in 4 of the other frames of the moved nut (context). All labels
    are the usual ones (mask box clipped by the frame, keypoints outside it absent)."""
    import mujoco
    from PIL import Image
    task, seed, out, n_close, n_rand = _prepare(job)
    env = _W["env"]
    rng = random.Random(seed * 7 + len(task) + 4242)
    n_img, n_cut = 0, 0
    try:
        env.reset(task, seed, nudge=rng.random() < 0.2)
        e = env.env
        nuts = [n for n in e.part_body if e._parts[n].part.part_id in EDGE_NUTS and e.part_pose(n)[0][2] > -0.1]
        if not nuts:
            return {"task": task, "seed": seed, "images": 0}
        ids = {int(_W["name_to_id"][k]) for k in EDGE_NUTS}
        tag = {"bolt_to_tray": "tray", "bolt_and_nut_to_fixture": "fixt"}.get(task, task.replace("cov_", ""))
        split = "val" if seed % 10 == 0 else "train"
        wanted = {"fixture", *e.part_body}
        home = np.asarray(e.data.qpos[:6]).copy()

        def emit(ci: int, cams: list[str], moved: str) -> None:
            nonlocal n_img, n_cut
            images = {c.name: e._grab(e.data, c.name, (c.width, c.height)) for c in e.spec.cameras if c.name in cams}
            masks = env.masks(cams=cams, names=wanted, shared_renderer=True)
            for cam in cams:
                img = np.asarray(images[cam])
                h, w = img.shape[:2]
                rows = _label_rows(env, masks, cam, w, h, 40, fast=True)
                cut = any(int(r.split()[0]) in ids and _touches_border(r) for r in rows)
                if not cut and rng.random() > 0.25:
                    continue
                n_cut += cut
                stem = f"{tag}_{seed}_{ci}_{cam}"
                Image.fromarray(img).save(f"{out}/images/{split}/{stem}.jpg", quality=90, subsampling=0)
                Path(f"{out}/labels/{split}/{stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
                n_img += 1

        for k in range(EDGE_SIDE):
            name = rng.choice(nuts)
            af = e._parts[name].part.across_flats
            hit = _side_xy(env, rng, name, af, far=k < EDGE_FAR)
            if hit is None:
                continue
            _place_on_edge(env, name, hit[0], rng.uniform(-math.pi, math.pi))
            e.data.qpos[:6] = home
            mujoco.mj_forward(e.model, e.data)
            emit(100 + k, ["left", "right"], name)
        for k in range(EDGE_WRIST):
            name = rng.choice(nuts)
            for _ in range(20):
                xy = (rng.uniform(0.45, 0.86), rng.uniform(-0.45, 0.45))
                if _free_xy(env, name, xy):
                    break
            else:
                continue
            _place_on_edge(env, name, xy, rng.uniform(-math.pi, math.pi))
            q = _wrist_top_q(env, rng, name)
            if q is None:
                continue
            emit(200 + k, ["wrist"], name)
        return {"task": task, "seed": seed, "images": n_img, "cut": n_cut}
    except Exception as exc:  # noqa: BLE001
        return {"task": task, "seed": seed, "images": n_img, "error": f"{type(exc).__name__}: {exc}"}


# ------------------------------------------------------------------ leaning scenes (job[8] == "leaning")
LEAN_BOLTS = ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100")
LEAN_HOVERS = 3


def _face(spec: dict, pose, k: int, u: float):
    """fixture.lean_face for block face k (0..3 = +x, +y, -x, -y in fixture coordinates): world xy of the point u
    along it, horizontal unit normal INTO the face (xy), and the face's extent in u."""
    from rc_engine.tasks.fixture import MM
    out = np.array([(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)][k])
    (x0, x1), (y0, y1) = ((v * MM for v in spec["block"][a]) for a in ("x", "y"))
    depth = (x1, y1, -x0, -y0)[k]
    span = (y0, y1) if k % 2 == 0 else (x0, x1)
    local = depth * out + u * np.abs(out[::-1])
    return pose.to_world(local), -pose.to_world(out) + pose.to_world((0.0, 0.0)), span


def _quat(x, y, z) -> np.ndarray:
    import mujoco
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.column_stack([x, y, z]).ravel())
    return q


def _lean_bolt_pose(part, point, n2, theta: float, skew: float):
    """Bolt on its head leaning theta from vertical against a wall (face point, inward normal n2): engine
    tabletop.lean_pose geometry for any face, then turned `skew` about the vertical through the tip's contact."""
    gap = 0.0005
    n = np.append(n2, 0.0)
    up = np.array([0.0, 0.0, 1.0])
    c, s = math.cos(theta), math.sin(theta)
    x = -c * up - s * n
    z = (n + s * x) / c
    full = part.length + part.head_height
    out = s * full - c * 0.5 * (part.across_flats - part.diameter) + gap
    edge = np.append(point, 0.0) - out * n + gap * up
    pos = edge - 0.5 * full * x - 0.5 * part.across_flats * z
    y = np.cross(z, x)
    cs, sn = math.cos(skew), math.sin(skew)
    rot = np.array([[cs, -sn, 0], [sn, cs, 0], [0, 0, 1.0]])
    p0 = np.append(point, 0.0)
    pos = p0 + rot @ (pos - p0)
    return pos, _quat(rot @ x, rot @ y, rot @ z), (rot @ x)


def _prop_pose(radius: float, wall_xy, n2, phi: float, psi: float):
    """Nut / washer standing on its rim, leaning phi from vertical with its top rim on a vertical wall at wall_xy
    (unit n2 points into the wall); psi turns it in its own plane. Body z = the hole axis."""
    nn = np.append(n2, 0.0)
    up = np.array([0.0, 0.0, 1.0])
    d = up * math.cos(phi) + nn * math.sin(phi)
    zb = -nn * math.cos(phi) + up * math.sin(phi)
    t = np.cross(up, nn)
    xb = math.cos(psi) * t + math.sin(psi) * d
    yb = np.cross(zb, xb)
    c = np.append(np.asarray(wall_xy, float) - n2 * radius * math.sin(phi), radius * math.cos(phi))
    return c, _quat(xb, yb, zb)


def _clear_of(env, name: str, pts, clear: float, skip=()) -> bool:
    e = env.env
    for n in e.part_body:
        if n == name or n in skip:
            continue
        p = e.part_pose(n)[0]
        if p[2] > -0.1 and any(np.hypot(p[0] - q[0], p[1] - q[1]) < clear for q in pts):
            return False
    return True


def _amodal(env, cam: str, bodies: dict) -> dict:
    """name -> HxW bool mask of each body alone (everything else hidden), same camera and size as env.masks."""
    import mujoco
    e, m = env.env, env.env.model
    h, w = env.mask_size
    saved = m.geom_group.copy()
    bod = np.asarray(m.geom_bodyid)
    m.geom_group[(saved < 3) & ~np.isin(bod, list(bodies.values()))] = 4
    try:
        r = e._renderer(w, h)
        r.enable_segmentation_rendering()
        r.update_scene(e.data, camera=cam, scene_option=mujoco.MjvOption())
        seg = r.render()
        r.disable_segmentation_rendering()
    finally:
        m.geom_group[:] = saved
    gid = seg[..., 0].astype(np.int64)
    body = np.where((seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (gid >= 0), bod[np.clip(gid, 0, m.ngeom - 1)], -1)
    return {n: body == b for n, b in bodies.items()}


def scene_lean(job: tuple) -> dict:
    """Parts LEANING against the fixture block (any of its four faces, tilts 15-70 deg for bolts, yaw skew) or propped
    on their rim against the block / against other parts, so they are partly or fully hidden in some cameras.
    Views: both tripods and the wrist from HOME, then wrist hovers above a leaning part (tripods render too: the
    arm changes the occlusion). Labels: the usual ones, from the VISIBLE mask only (fully hidden = no box), keypoints
    off the visible mask absent. meta/<split>/<stem>.json has, per moved part, visible_px, amodal_px (the part alone
    in the frame) and visible_frac. Frames written: any with a moved part under 90% visible or fully hidden, plus
    1 in 3 of the rest."""
    import mujoco
    from PIL import Image
    from rc_engine.tasks.fixture import FIXTURE_SPEC
    from rc_engine.tasks.tabletop import SPAWN_X, SPAWN_Y
    from vlm_local.classical.kinematics import HOME_Q, BoundedDampedIK, down_mat  # type: ignore
    task, seed, out, n_close, n_rand = _prepare(job)
    env = _W["env"]
    rng = random.Random(seed * 7 + len(task) + 777)
    n_img = n_occ = 0
    try:
        env.reset(task, seed, nudge=rng.random() < 0.2)
        e = env.env
        spec = e.task.fixture_spec or FIXTURE_SPEC
        pose = e.fixture_pose
        act = [n for n in e.part_body if e.part_pose(n)[0][2] > -0.1]
        kind = {n: e._parts[n].part.part_id for n in act}
        bolts = [n for n in act if kind[n] in LEAN_BOLTS]
        flats = [n for n in act if kind[n].startswith(("nut_", "washer_"))]
        moved: dict[str, dict] = {}
        picks = (rng.sample(bolts, min(len(bolts), rng.choice((1, 1, 2)))) if bolts else []) + \
            rng.sample(flats, min(len(flats), rng.choice((1, 2, 3))))
        for name in picks:
            part = e._parts[name].part
            for _ in range(25):
                if kind[name] in LEAN_BOLTS:
                    k, theta = rng.randrange(4), math.radians(rng.uniform(15, 70))
                    lo, hi = None, None
                    pt0, n2, span = _face(spec, pose, k, 0.0)
                    u = rng.uniform(span[0] + 0.03, span[1] - 0.03)
                    pt, n2, _ = _face(spec, pose, k, u)
                    skew = math.radians(rng.uniform(-35, 35))
                    pos, quat, ax = _lean_bolt_pose(part, pt, n2, theta, skew)
                    full = part.length + part.head_height
                    tip = pos + ax * (part.tip_x if hasattr(part, "tip_x") else 0.5 * full)
                    pts = [pos[:2], pos[:2] + ax[:2] * 0.5 * full, pos[:2] - ax[:2] * 0.5 * full]
                    top = pose_top(spec)
                    ok = tip[2] <= top + 0.005 and all(
                        SPAWN_X[0] <= q[0] <= SPAWN_X[1] + 0.05 and SPAWN_Y[0] <= q[1] <= SPAWN_Y[1] for q in pts) \
                        and _clear_of(env, name, pts, 0.05, tuple(moved)) and pose.distance(pos[:2]) > 0.01
                    meta = {"mode": "lean_block", "face": k, "tilt_deg": round(math.degrees(theta), 1),
                            "skew_deg": round(math.degrees(skew), 1)}
                else:
                    R = (0.5 * part.outer_diameter if part.shape == "washer" else part.across_flats / math.sqrt(3))
                    phi, psi = math.radians(rng.uniform(8, 38)), rng.uniform(0, 2 * math.pi)
                    others = [n for n in act if n != name and n not in moved]
                    if rng.random() < 0.5 or not others:
                        k = rng.randrange(4)
                        _, _, span = _face(spec, pose, k, 0.0)
                        pt, n2, _ = _face(spec, pose, k, rng.uniform(span[0] + 0.03, span[1] - 0.03))
                        meta = {"mode": "prop_block", "face": k, "tilt_deg": round(math.degrees(phi), 1)}
                    else:
                        o = rng.choice(others)
                        po, Ro = e.part_pose(o)
                        ax = Ro[:2, 0]
                        ax = ax / max(np.linalg.norm(ax), 1e-6) if np.linalg.norm(ax) > 0.3 else np.array([1.0, 0.0])
                        side = rng.choice((-1.0, 1.0))
                        n2 = side * np.array([-ax[1], ax[0]])      # from the prop toward the part
                        rad = float(e._parts[o].part.lying_radius)
                        pt = po[:2] - n2 * rad + ax * rng.uniform(-0.02, 0.02)
                        meta = {"mode": "prop_part", "against": kind[o], "tilt_deg": round(math.degrees(phi), 1)}
                    pos, quat = _prop_pose(R, pt, n2, phi, psi)
                    ok = _clear_of(env, name, [pos[:2]], 0.04, tuple(moved) + (meta.get("against") and o or "",)) \
                        and SPAWN_X[0] <= pos[0] <= SPAWN_X[1] + 0.05 and SPAWN_Y[0] <= pos[1] <= SPAWN_Y[1]
                if ok:
                    e._set_part(e.data, name, pos, quat)
                    moved[name] = {"cls": kind[name], **meta}
                    break
        if not moved:
            return {"task": task, "seed": seed, "images": 0}
        ik = BoundedDampedIK()
        home = np.asarray(HOME_Q, float)
        e.data.qpos[:6] = home
        e.data.qvel[:] = 0
        mujoco.mj_forward(e.model, e.data)
        ids = {n: int(e.part_body[n]) for n in moved}
        wanted = {"fixture", *e.part_body}
        tag = {"bolt_to_tray": "tray", "bolt_and_nut_to_fixture": "fixt"}.get(task, task.replace("cov_", ""))
        split = "val" if seed % 10 == 0 else "train"
        Path(f"{out}/meta/{split}").mkdir(parents=True, exist_ok=True)
        views = [("home", home, ["left", "right", "wrist"])]
        for j in range(LEAN_HOVERS):
            t = np.asarray(e.part_pose(rng.choice(list(moved)))[0], float)
            p = np.array([t[0] + rng.uniform(-0.04, 0.04), t[1] + rng.uniform(-0.04, 0.04), t[2] + rng.uniform(0.15, 0.35)])
            q = np.asarray(ik.solve(p, down_mat(rng.uniform(-math.pi, math.pi)), home).q, float)
            views.append((f"hover{j}", q, ["wrist", "left", "right"]))
        for vi, (vname, q, cams) in enumerate(views):
            e.data.qpos[:6] = q
            e.data.qvel[:] = 0
            mujoco.mj_forward(e.model, e.data)
            images = {c.name: e._grab(e.data, c.name, (c.width, c.height)) for c in e.spec.cameras if c.name in cams}
            masks = env.masks(cams=cams, names=wanted, shared_renderer=True)
            for cam in cams:
                if vi > 0 and cam != "wrist" and rng.random() < 0.6:
                    continue
                img = np.asarray(images[cam])
                h, w = img.shape[:2]
                am = _amodal(env, cam, ids)
                vis = []
                for n in moved:
                    a, v = int(am[n].sum()), int(masks[cam][n].sum()) if n in masks[cam] else 0
                    if a >= 20:
                        vis.append({"part": n, **moved[n], "visible_px": v, "amodal_px": a,
                                    "visible_frac": round(min(1.0, v / a), 3), "labelled": v >= 40})
                occ = any(x["visible_frac"] < 0.9 for x in vis)
                if not vis or (not occ and rng.random() > 1 / 3) or (
                        not any(x["labelled"] for x in vis) and rng.random() > 1 / 3):
                    continue          # nothing of the moved parts left to label: keep only 1 in 3 such frames
                rows = _label_rows(env, masks, cam, w, h, 40, fast=True, visible_kp_only=True)
                n_occ += occ
                stem = f"{tag}_{seed}_{vi}_{cam}"
                Image.fromarray(img).save(f"{out}/images/{split}/{stem}.jpg", quality=90, subsampling=0)
                Path(f"{out}/labels/{split}/{stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
                Path(f"{out}/meta/{split}/{stem}.json").write_text(json.dumps(
                    {"task": task, "seed": seed, "view": vname, "cam": cam, "moved": vis}))
                n_img += 1
        return {"task": task, "seed": seed, "images": n_img, "occluded": n_occ}
    except Exception as exc:  # noqa: BLE001
        import traceback
        return {"task": task, "seed": seed, "images": n_img, "error": f"{type(exc).__name__}: {exc} {traceback.format_exc()[-300:]}"}


def pose_top(spec: dict) -> float:
    from rc_engine.tasks.fixture import FIXTURE_ORIGIN, MM
    return FIXTURE_ORIGIN[2] + spec["block"]["top_z"] * MM


def write_meta(out: Path, classes_path: str) -> dict:
    """images/labels split folders, data.yaml (path = out) and classes.json; returns the class spec."""
    for s in ("train", "val"):
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)
    spec = json.loads(Path(classes_path).read_text())
    (out / "data.yaml").write_text(
        f"path: {out}\ntrain: images/train\nval: images/val\nkpt_shape: [6, 3]\nflip_idx: [0, 1, 2, 3, 4, 5]\n"
        + "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(spec["names"])))
    (out / "classes.json").write_text(json.dumps(spec, indent=2))
    return spec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenes", type=int, default=300, help="per task")
    ap.add_argument("--seed0", type=int, default=100000, help="first seed (practice seeds are 0-3; stay clear)")
    ap.add_argument("--close", type=int, default=4, help="wrist close-up arm poses per scene")
    ap.add_argument("--rand", type=int, default=2, help="random arm poses per scene")
    ap.add_argument("--workers", type=int, default=6, help=f"capped at MAX_WORKERS={MAX_WORKERS} (Mac safety)")
    ap.add_argument("--force-workers", type=int, default=0,
                    help="exact pool size, bypassing the MAX_WORKERS cap (Modal / big Linux boxes only)")
    ap.add_argument("--fast", action="store_true", help="byte-identical output, fewer renders (see the docstring)")
    ap.add_argument("--pack", default="", help="also render the tasks of this stand-in folder (configs/fastener_tasks)")
    ap.add_argument("--classes", default=os.path.expandvars("$RC_STORE/weights/w3joe_perception/perception/classes.json"))
    a = ap.parse_args()
    out = Path(a.out)
    write_meta(out, a.classes)
    tasks = list(TASKS)
    if a.pack:
        from fastener_pack import pack_ids
        tasks += pack_ids(a.pack)
    jobs = [(t, a.seed0 + i, str(out), a.close, a.rand, a.pack) for t in tasks for i in range(a.scenes)]
    t0, n, errs = time.time(), 0, []
    n_workers = a.force_workers if a.force_workers > 0 else min(a.workers, MAX_WORKERS)
    with get_context("spawn").Pool(n_workers, initializer=_init, initargs=(a.classes,)) as pool:
        for i, r in enumerate(pool.imap(scene_fast if a.fast else scene, jobs, chunksize=4)):
            if (i + 1) % 20 == 0:
                from eval_fastener import memory_ok
                waited = 0
                while not memory_ok(20) and waited < 600:          # let the Mac breathe instead of swapping
                    time.sleep(10)
                    waited += 10
            n += r["images"]
            if "error" in r:
                errs.append(r)
            if (i + 1) % 50 == 0:
                print(f"[gen] {i + 1}/{len(jobs)} scenes, {n} images, {time.time() - t0:.0f}s, errors {len(errs)}", flush=True)
    summary = {"scenes": len(jobs), "images": n, "errors": len(errs), "error_samples": errs[:5], "seconds": round(time.time() - t0)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
