"""KitNet v1 data on the event engine (a4979fc / 60b22ac, clocked tool mount): hover-height wrist looks at every part.

Per (task, seed): reset the task (public tasks plus the v3 / v4 / hl1 stand-in packs, 1 in 4 on the pack's harder
`eval` scene profile), then teleport the arm to N look-down poses over random parts and seats (the teacher's
re-look: TCP 3-20 cm above the part, random tool yaw, +-3 cm off centre) and render the wrist camera. With p=0.35 a
look first moves another nut / washer / bolt so it TOUCHES the target (touching clutter; the engine itself never
spawns touching parts). Every visible table / seated part gives one metric-rectified crop (rc/perception/kitnet.py,
STORE px at RES m/px, centred on the ray through the true body origin, support plane = table or block top), plus one
"no part centred" crop per look. Two baselines are measured on the SAME looks for the offline comparison:
  det:   the class of the wrist detector box (det_real_v3) matched to the part (the current wrist evidence),
  geom:  the outline measurement (nut across-flats as in Estimator._nut_af, washer outer diameter by the same
         radial-edge method, lying-bolt length from detector keypoints), raw mm, calibrated later on the train split.

    MODAL_PROFILE=jellyfishbound RC_ENGINE=... RC_WEIGHTS_DIR=.../det_real_v3 KN_PACKS=/path/packs \
        modal run tools/kitnet_gen.py --seeds 985000-988999 --split train
    ... --seeds 989000-989999 --split heldout          # never trained on

Writes /vol/<root>/<split>/<seed>.npz (jpeg buffer + offsets) and <seed>.jsonl (one row per crop) on the volume.
"""
from __future__ import annotations

import io
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOOKS = int(os.environ.get("KN_LOOKS", "6"))
TOUCH_P = 0.35
EVAL_SHARE = 0.25
_W: dict = {}


# ----------------------------------------------------------------------------------------------- worker side
def _init(packs_root: str) -> None:
    for p in (str(ROOT), str(ROOT / "tools"), str(ROOT / "submission" / "fastener_v3")):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault("RC_VLM_LOCAL", str(ROOT / "submission" / "fastener_v3"))
    from rc.sim.tabletop_env import TabletopCell
    from fastener_pack import register_pack
    tasks = ["bolt_to_tray", "bolt_and_nut_to_fixture"]
    for d in sorted(Path(packs_root).iterdir()) if packs_root and Path(packs_root).is_dir() else []:
        if d.is_dir() and list(d.glob("*.json")):
            tasks += register_pack(d)
            if (d / "profiles" / "eval.json").is_file() and "eval_loaded" not in _W:
                from rc_engine.tasks import variation
                variation.load_eval_profile(d)
                _W["eval_loaded"] = str(d)
    _W["tasks"] = sorted(set(tasks))
    _W["cell"] = TabletopCell()
    from vlm_local.classical import detector as D  # type: ignore
    _W["D"] = D
    _W["det"] = D.get_detector()


class _Cam:
    """vision.Camera-like adapter over the simulator's true wrist camera (for Estimator._nut_af)."""

    def __init__(self, cell):
        c = cell._camera("wrist")
        self.R, self.pos = c["T_world_cam"][:3, :3], c["T_world_cam"][:3, 3]
        self.f, self.w, self.h = c["K"][0, 0], c["w"], c["h"]
        self.mat = self.R

    def project(self, pts):
        pc = (np.asarray(pts, float) - self.pos) @ self.R
        z = -pc[..., 2]
        zs = np.where(z > 1e-4, z, 1e-4)
        return self.w / 2 + self.f * pc[..., 0] / zs, self.h / 2 - self.f * pc[..., 1] / zs, z

    def unproject_ray(self, u, v):
        d = np.array([(u - self.w / 2) / self.f, -(v - self.h / 2) / self.f, -1.0])
        d /= np.linalg.norm(d)
        return self.pos.copy(), self.R @ d


def _radius(part, R) -> float | None:
    """Footprint radius of a part resting flat / standing (None for lying or tilted bolts)."""
    if part.shape == "nut":
        return 0.5 * part.across_flats / math.cos(math.pi / 6)
    if part.shape == "washer":
        return 0.5 * part.outer_diameter
    if abs(float(np.asarray(R).reshape(3, 3)[2, 0])) > 0.95:
        return 0.5 * part.across_flats / math.cos(math.pi / 6)
    return None


def _edge_radius(img, cam, centre, z_top, r0=0.006, r1=0.040) -> float | None:
    """Median outer-edge radius on the plane z_top around `centre` (Estimator._nut_af's radial method)."""
    import cv2
    g = cv2.GaussianBlur(cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY).astype(np.float32), (3, 3), 0)
    h, w = g.shape
    rs = np.arange(r0, r1, 0.0005)
    phis = np.linspace(0, 2 * math.pi, 72, endpoint=False)
    pts = np.stack([np.stack([centre[0] + rs * math.cos(p), centre[1] + rs * math.sin(p), np.full_like(rs, z_top)], 1)
                    for p in phis])
    u, v, depth = cam.project(pts.reshape(-1, 3))
    ok = (depth > 0) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
    if ok.mean() < 0.8:
        return None
    vals = cv2.remap(g, u.astype(np.float32).reshape(1, -1), v.astype(np.float32).reshape(1, -1),
                     cv2.INTER_LINEAR).reshape(len(phis), len(rs))
    d = np.diff(vals, axis=1)
    edge = [0.5 * (rs[j] + rs[j + 1]) for i in range(len(phis)) for j in [int(np.argmin(d[i]))] if d[i, j] < -8.0]
    return float(np.median(edge)) if len(edge) >= 36 else None


def _body_samples(part) -> np.ndarray:
    """Points inside a part's body (body frame): they project onto its own visible surface unless something else
    (gripper, fixture, another part) is in front, so the share that lands on the part's own segmentation is its
    visible fraction."""
    pts = []
    if part.shape == "nut":
        for r in np.linspace(0.5 * part.hole + 0.001, 0.48 * part.across_flats, 3):
            for a in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                for z in (-0.3, 0.0, 0.3):
                    pts.append((r * math.cos(a), r * math.sin(a), z * part.thickness))
    elif part.shape == "washer":
        for r in np.linspace(0.5 * part.hole + 0.0007, 0.5 * part.outer_diameter - 0.0007, 2):
            for a in np.linspace(0, 2 * math.pi, 18, endpoint=False):
                pts.append((r * math.cos(a), r * math.sin(a), 0.0))
    else:
        rr = 0.35 * float(getattr(part, "diameter", 0.0) or 0.016)
        for x in np.linspace(float(part.tip_x) * 0.95, float(part.head_local_x) * 0.95, 9):
            for dy, dz in ((0, 0), (rr, 0), (-rr, 0), (0, rr), (0, -rr)):
                pts.append((x, dy, dz))
    return np.asarray(pts, float)


class _Seg:
    """Wrist-camera segmentation: body id per pixel (the TabletopCell.masks recipe, one camera)."""

    def __init__(self, e):
        import mujoco
        m = e.model
        self.m, self.e = m, e
        self.r = mujoco.Renderer(m, 360, 640)
        self.r.enable_segmentation_rendering()
        self.bog = np.asarray(m.geom_bodyid)
        self.mj = mujoco

    def bodies(self) -> np.ndarray:
        self.r.update_scene(self.e.data, camera="wrist")
        seg = self.r.render()
        gid = seg[..., 0].astype(np.int64)
        is_geom = (seg[..., 1] == int(self.mj.mjtObj.mjOBJ_GEOM)) & (gid >= 0)
        return np.where(is_geom, self.bog[np.clip(gid, 0, self.m.ngeom - 1)], -1)


def _visible_fraction(bodies, proj, part, pos, R, body_id) -> float:
    pw = pos + _body_samples(part) @ np.asarray(R, float).T
    u, v, d = proj(pw)
    h, w = bodies.shape
    ok = (d > 0.01) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    if not ok.any():
        return 0.0
    hits = bodies[v[ok].astype(int), u[ok].astype(int)] == body_id
    return float(hits.sum()) / float(len(pw))      # samples off the image count as not visible


def _seats_xy(e) -> list[np.ndarray]:
    return [np.asarray(s.xy, float) for k, s in e.seats.items() if s.kind != "tray"]


def _look(job_rng, cell, e, ik, down_mat, home, targets):
    t = job_rng.choice(targets)
    p = np.array([t[0] + job_rng.uniform(-0.03, 0.03), t[1] + job_rng.uniform(-0.03, 0.03),
                  t[2] + job_rng.uniform(0.03, 0.20)])
    q = ik.solve(p, down_mat(job_rng.uniform(-math.pi, math.pi)), home).q
    return np.asarray(q, float)


def gen_job(job: tuple) -> dict:
    """job = (task, seed, profile, split). Returns {"meta": [...], "jpeg": bytes, "offsets": [...]} for one seed."""
    import cv2
    import mujoco
    from rc.perception import kitnet as KN
    from vlm_local.classical.kinematics import HOME_Q, BoundedDampedIK, down_mat  # type: ignore
    task, seed, profile, split = job
    rng = random.Random(seed * 1009 + 17)
    cell = _W["cell"]
    det = _W["det"]
    meta, bufs = [], []
    t0 = time.time()
    try:
        env = cell._get(task)
        env.profile = profile
        cell.reset(task, seed)
        e = cell.env
        ik = BoundedDampedIK()
        home = np.asarray(HOME_Q, float)
        names = [n for n in e.part_body if e.part_pose(n)[0][2] > -0.1]
        parts = {n: e._parts[n].part for n in names}
        seats = _seats_xy(e)
        seg = _W.get("seg")
        if seg is None or seg.m is not e.model:
            seg = _W["seg"] = _Seg(e)
        targets = [np.asarray(e.part_pose(n)[0], float) for n in names] * 3
        targets += [np.array([s[0], s[1], 0.115]) for s in seats][:2]
        if not targets:
            return {"task": task, "seed": seed, "meta": [], "error": "no parts"}
        for li in range(LOOKS):
            q = _look(rng, cell, e, ik, down_mat, home, targets)
            moved = None
            if rng.random() < TOUCH_P and len(names) >= 2:
                tn, nn = rng.sample(names, 2)
                ptn, Rtn = e.part_pose(tn)
                pnn, Rnn = e.part_pose(nn)
                rt, rn = _radius(parts[tn], Rtn), _radius(parts[nn], Rnn)
                if rt and rn and ptn[2] < 0.06 and pnn[2] < 0.06:
                    adr = e.part_qpos[nn]
                    moved = (nn, e.data.qpos[adr:adr + 7].copy())
                    a = rng.uniform(-math.pi, math.pi)
                    gap = rt + rn + rng.uniform(0.0, 0.003)
                    e.data.qpos[adr:adr + 2] = [ptn[0] + gap * math.cos(a), ptn[1] + gap * math.sin(a)]
            e.data.qpos[:6] = q
            e.data.qvel[:] = 0
            mujoco.mj_forward(e.model, e.data)
            img = e._grab(e.data, "wrist", (640, 360))
            bodies = seg.bodies()
            cam = _Cam(cell)
            proj = cam.project
            dets = det.predict_views({"wrist": img}).get("wrist", []) if det is not None else []
            # truth of every part in this look
            truth = []
            for n in names:
                pos, R = e.part_pose(n)
                pos, R = np.asarray(pos, float), np.asarray(R, float).reshape(3, 3)
                if pos[2] < -0.05:
                    continue
                seated = pos[2] > 0.03 and any(np.linalg.norm(pos[:2] - s) < 0.03 for s in seats)
                zpl = KN.BLOCK_TOP_Z if seated else 0.0
                truth.append((n, parts[n], pos, R, zpl, seated))
            for n, part, pos, R, zpl, seated in truth:
                u, v, dep = proj(pos[None])
                u, v = float(u[0]), float(v[0])
                if not (dep[0] > 0.03 and 16 <= u < 624 and 16 <= v < 344):
                    continue
                crop, sc, okf = KN.rectify(img, proj, cam.pos, pos, zpl, size=KN.STORE)
                if okf < 0.45:
                    continue
                c = KN.plane_centre(cam.pos, pos, zpl)
                near = min([float(np.linalg.norm(c[:2] - KN.plane_centre(cam.pos, p2, z2)[:2]))
                            for n2, _, p2, _, z2, _ in truth if n2 != n] + [1.0])
                # detector baseline: the box whose centre keypoint (or box centre) is nearest the part, within 30 px
                dcls, dbest, dobj = "miss", 30.0, None
                for d in dets:
                    du, dv = (d.kpts_xy[0] if d.kpts_conf[0] > 0.3 else
                              ((d.xyxy[0] + d.xyxy[2]) / 2, (d.xyxy[1] + d.xyxy[3]) / 2))
                    dd = math.hypot(float(du) - u, float(dv) - v)
                    if dd < dbest and d.kind != "fixture":
                        dcls, dbest, dobj = d.class_name, dd, d
                pose = KN.pose_label(part.shape, R)
                vis = _visible_fraction(bodies, proj, part, pos, R, e.part_body[n])
                geom = None
                if pose == "flat" and part.shape in ("nut", "washer") and not seated:
                    ztop = pos[2] + 0.5 * part.thickness
                    r = _edge_radius(img, cam, pos, ztop, 0.006 if part.shape == "washer" else 0.010, 0.040)
                    geom = None if r is None else (r / 0.5245 if part.shape == "nut" else 2 * r)
                elif pose == "lying" and part.shape == "bolt" and dobj is not None:
                    hit = []
                    for k in (1, 2):
                        if dobj.kpts_conf[k] > 0.3:
                            o, rv = cam.unproject_ray(float(dobj.kpts_xy[k, 0]), float(dobj.kpts_xy[k, 1]))
                            if abs(rv[2]) > 1e-6:
                                hit.append(o + (0.5 * part.across_flats - o[2]) / rv[2] * rv)
                    if len(hit) == 2:
                        geom = float(np.linalg.norm(hit[0][:2] - hit[1][:2]))
                ok_, jb = cv2.imencode(".jpg", crop[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 94])
                bufs.append(jb.tobytes())
                meta.append({"src": "a49", "split": split, "task": task, "seed": seed, "profile": profile, "look": li,
                             "kit": part.part_id, "pose": pose, "seated": bool(seated), "none": False,
                             "sc": [round(float(x), 5) for x in sc], "cam_h": round(float(cam.pos[2] - zpl), 4),
                             "near_m": round(near, 4), "touch": bool(moved and n in (moved[0],) or near < 0.045),
                             "det": dcls, "det_px": round(dbest, 1), "geom_m": None if geom is None else round(geom, 5),
                             "valid": round(okf, 3), "vis": round(vis, 3)})
            # one "no part centred" crop per look: a table point >= 30 mm from every part (plane distance)
            for _ in range(20):
                x, y = rng.uniform(0.35, 0.95), rng.uniform(-0.55, 0.40)
                pt = np.array([x, y, 0.0])
                u, v, dep = proj(pt[None])
                if not (dep[0] > 0.03 and 40 <= u[0] < 600 and 40 <= v[0] < 320):
                    continue
                if min([float(np.linalg.norm(pt[:2] - KN.plane_centre(cam.pos, p2, 0.0)[:2]))
                        for _, _, p2, _, _, _ in truth] + [1.0]) < 0.030:
                    continue
                crop, sc, okf = KN.rectify(img, proj, cam.pos, pt, 0.0, size=KN.STORE)
                ok_, jb = cv2.imencode(".jpg", crop[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 94])
                bufs.append(jb.tobytes())
                meta.append({"src": "a49", "split": split, "task": task, "seed": seed, "profile": profile, "look": li,
                             "kit": "none", "pose": "", "seated": False, "none": True,
                             "sc": [round(float(s), 5) for s in sc], "cam_h": round(float(cam.pos[2]), 4),
                             "near_m": None, "touch": False, "det": "", "det_px": None, "geom_m": None,
                             "valid": round(okf, 3)})
                break
            if moved is not None:
                adr = e.part_qpos[moved[0]]
                e.data.qpos[adr:adr + 7] = moved[1]
        off = np.cumsum([0] + [len(b) for b in bufs]).tolist()
        return {"task": task, "seed": seed, "meta": meta, "jpeg": b"".join(bufs), "offsets": off,
                "seconds": round(time.time() - t0, 1)}
    except Exception as exc:  # noqa: BLE001
        import traceback
        return {"task": task, "seed": seed, "meta": [], "error": f"{type(exc).__name__}: {exc}",
                "tb": traceback.format_exc()[-1500:]}


def write_job(r: dict, out_dir: Path) -> int:
    if not r.get("meta"):
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"{r['seed']}.npz", jpeg=np.frombuffer(r["jpeg"], np.uint8),
             offsets=np.asarray(r["offsets"], np.int64))
    with open(out_dir / f"{r['seed']}.jsonl", "w") as f:
        for m in r["meta"]:
            f.write(json.dumps(m) + "\n")
    return len(r["meta"])


# ----------------------------------------------------------------------------------------------- Modal side
try:
    import modal
except ImportError:  # local import for tests
    modal = None

if modal is not None:
    ENGINE = os.environ.get("RC_ENGINE", "/home/deploy/team/pack-60b22ac/x/reality-check-practice/engine")
    WEIGHTS = os.environ.get("RC_WEIGHTS_DIR", "/home/deploy/team/weights-det-real-v3/det_real_v3")
    PACKS = os.environ.get("KN_PACKS", "")
    IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4", "**/.cache"]
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
        .pip_install("torch==2.15.0", "torchvision==0.29.2", index_url="https://download.pytorch.org/whl/cpu")
        .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                     "scipy==1.18.1", "pyyaml==6.0.4", "ultralytics==8.4.216")
        .env({"RC_ENGINE": "/engine", "RC_WEIGHTS_DIR": "/weights", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "1",
              "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", "YOLO_OFFLINE": "1",
              "RC_VLM_LOCAL": "/repo/submission/fastener_v3"})
        .add_local_dir(ENGINE, "/engine", ignore=IGNORE)
        .add_local_dir(WEIGHTS, "/weights", ignore=IGNORE)
        .add_local_dir(PACKS or str(ROOT / "configs" / "fastener_tasks_v3"), "/packs", ignore=IGNORE)
        .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
    )
    vol = modal.Volume.from_name(os.environ.get("KN_VOLUME", "alex-det"))
    app = modal.App(os.environ.get("KN_APP", "alex-kitnet-gen"), image=image)

    @app.function(cpu=2.0, memory=4096, timeout=3600, max_containers=int(os.environ.get("KN_MAX", "80")),
                  volumes={"/vol": vol})
    def chunk(jobs: list, root: str) -> dict:
        import multiprocessing as mp
        os.chdir("/repo")
        sys.path[:0] = ["/repo", "/repo/tools"]
        with mp.get_context("spawn").Pool(2, initializer=_init, initargs=("/packs",)) as pool:
            n, errs = 0, []
            for r in pool.imap_unordered(gen_job, [tuple(j) for j in jobs]):
                if r.get("error"):
                    errs.append({k: r.get(k) for k in ("task", "seed", "error", "tb")})
                n += write_job(r, Path("/vol") / root / jobs[0][3])
        vol.commit()
        return {"crops": n, "errors": errs}

    @app.function(cpu=1.0, memory=2048, timeout=600, volumes={"/vol": vol})
    def list_tasks() -> list:
        os.chdir("/repo")
        sys.path[:0] = ["/repo", "/repo/tools"]
        from fastener_pack import pack_ids
        ids = ["bolt_to_tray", "bolt_and_nut_to_fixture"]
        for d in sorted(Path("/packs").iterdir()):
            if d.is_dir() and list(d.glob("*.json")):
                ids += pack_ids(d)
        return sorted(set(ids))

    @app.local_entrypoint()
    def main(seeds: str = "985000-985009", split: str = "train", root: str = "team-det/data/kitnet_v1/a49",
             per_chunk: int = 20):
        lo, hi = (int(x) for x in seeds.split("-"))
        tasks = list_tasks.remote()
        rng = random.Random(lo)
        jobs = []
        for i, s in enumerate(range(lo, hi + 1)):
            t = tasks[(i * 7919 + lo) % len(tasks)]
            jobs.append([t, s, "eval" if rng.random() < EVAL_SHARE else "public", split])
        chunks = [jobs[i:i + per_chunk] for i in range(0, len(jobs), per_chunk)]
        print(f"[kitnet-gen] {len(jobs)} seeds over {len(tasks)} tasks, {len(chunks)} chunks -> {root}/{split}",
              flush=True)
        t0, n, errs = time.time(), 0, []
        for r in chunk.map(chunks, kwargs={"root": root}, order_outputs=False, return_exceptions=True):
            if isinstance(r, Exception):
                print("[kitnet-gen] chunk error", repr(r)[:300], flush=True)
                continue
            n += r["crops"]
            errs += r["errors"]
            print(f"[kitnet-gen] crops {n} errors {len(errs)} {time.time() - t0:.0f}s", flush=True)
        print(json.dumps({"crops": n, "errors": len(errs), "error_samples": errs[:5]}, indent=1))
