"""How much of the camera-vs-truth gap is the detector? Episode-level oracle-detector ablation on Modal.

Runs the judged-like package path (`tools/eval_teacher_submission.run_one`, --state perception) with the YOLO-pose
detector swapped at its single entry point (`vlm_local.classical.detector._YOLOPartDetector.predict_views`, used by the
step-0 scene estimate, the wrist re-looks and the wrist fixture refinement). Everything else (camera self-calibration,
classical fixture fit, triangulation, pose classes, planner, teacher) is the unchanged package code.

Arms (``--arms``):
    plain         the real detector, no truth bookkeeping (camera-path A/B of detector weights)
    truth         eval-only truth state (no cameras): the controller ceiling for the same jobs
    oracle_mid    the real detector at step 0, the oracle afterwards (mid-episode frames: re-looks, verifies)
    yolo          the real detector (the baseline; also logs the detector-vs-truth stats below on every call)
    oracle        perfect 2D detector: true class, box from the sim segmentation mask, keypoints projected from the
                  true part pose (exactly the training-label schema of tools/gen_det_data.py), conf 0.95
    oracle_parts  oracle for parts, the real detector's fixture detections (separates the wrist fixture refinement)
    oracle_cls    the real detector's boxes and keypoints, class replaced by the true class of the best-IoU mask
                  (isolates size / kind confusion)

Detector stats (yolo and oracle_cls arms, every predict_views call = exactly the frames the policy saw): per true
object with >= MIN_PX visible mask pixels, the best-IoU detection (IoU >= 0.5) -> found / class / keypoint pixel
errors (visible keypoints only); detections with no true object at IoU >= 0.3 are false positives.

    RC_ENGINE=<pack>/engine RC_WEIGHTS_DIR=<weights> modal run tools/diag_det_attrib.py \
        --pack configs/fastener_tasks_v3 --tasks all --seeds 500-511 --arms yolo,oracle,oracle_parts,oracle_cls
    python tools/diag_det_attrib.py report OUT.json         # tables only
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_PX = 150          # visible mask pixels for an object to count in recall
CONF_ORACLE = 0.95

try:
    import modal
except ImportError:            # report mode only
    modal = None

if modal is not None:
    STORE = Path(os.environ.get("RC_STORE", str(Path.home() / "rc_store")))
    ENGINE = Path(os.environ.get("RC_ENGINE", str(STORE / "org" / "reality-check-practice-f864e36" / "engine")))
    WEIGHTS = Path(os.environ.get("RC_WEIGHTS_DIR", str(STORE / "weights" / "det_real_v2" / "det_real_v2")))
    GPU = os.environ.get("RC_MODAL_GPU", "") or None
    WEIGHTS_ALT = os.environ.get("RC_WEIGHTS_ALT", "")      # arm "pair": both detectors in the same container
    IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4"]
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
        .pip_install("torch==2.15.0", "torchvision==0.29.2", index_url="https://download.pytorch.org/whl/cpu"
                     if GPU is None else None)
        .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                     "scipy==1.18.1", "pyyaml==6.0.4", "ultralytics==8.4.216")
        .env({"RC_ENGINE": "/engine", "RC_WEIGHTS_DIR": "/weights", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "2",
              "MUJOCO_GL": "egl" if GPU else "osmesa", "PYOPENGL_PLATFORM": "egl" if GPU else "osmesa",
              "YOLO_OFFLINE": "1"})
        .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
        .add_local_dir(str(WEIGHTS), "/weights", ignore=IGNORE)
        .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
    )
    if WEIGHTS_ALT:
        image = image.add_local_dir(WEIGHTS_ALT, "/weights_alt", ignore=IGNORE)
    app = modal.App("alex-det-attrib", image=image)
_READY: dict = {}


# ----------------------------------------------------------------------------------------------- truth labels

def _truth_objects(cell, cam: str, name_to_id: dict, fixture_kpts: list[str]) -> list[dict]:
    """True objects visible in `cam` now: class, mask, box, keypoints (u, v, vis) in the training-label schema."""
    import cv2
    import numpy as np
    sys.path.insert(0, str(ROOT / "tools"))
    import gen_det_data as G
    masks = _W_MASKS(cell)[cam]
    e = cell.env
    h, w = cell.mask_size
    out = []

    tip = np.asarray(e.data.site_xpos[e.tip], float) if hasattr(e, "tip") else None

    def where(n):
        pos = np.asarray(e.part_pose(n)[0], float)
        if tip is not None and float(np.linalg.norm(pos - tip)) < 0.09:
            return "held"
        for st in e.seats.values():
            if st.kind != "tray" and math.hypot(pos[0] - st.xy[0], pos[1] - st.xy[1]) < 0.012:
                return "seated"
        return "free"

    def obj(cid, name, mask, kw, pose):
        ys, xs = np.nonzero(mask)
        if len(xs) < 40:
            return
        uv, front = cell.project(cam, kw)
        dil = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        k = np.zeros((6, 3))
        for i, ((u, v), f) in enumerate(zip(uv, front)):
            if f and 0 <= u < w and 0 <= v < h:
                k[i] = (u, v, 2 if dil[int(v), int(u)] else 1)
        out.append({"cid": int(cid), "name": name, "px": int(len(xs)), "pose": pose, "mask": mask,
                    "where": "fixture" if name == "fixture" else where(name),
                    "box": (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)), "kp": k})

    for n in e.part_body:
        if n not in masks:
            continue
        kit, kw = G._keypoints_world(cell, n)
        cid = name_to_id.get(kit)
        if cid is None:
            continue
        part = e._parts[n].part
        _, R = e.part_pose(n)
        R = np.asarray(R, float).reshape(3, 3)
        if part.shape == "bolt":
            az = abs(float(R[2, 0]))
            pose = "standing" if az > 0.9 else ("lying" if az < 0.25 else "leaning")
        else:
            pose = "flat" if abs(float(R[2, 2])) > 0.9 else "on_edge"
        obj(cid, n, masks[n], kw, pose)
    seats = e.seats
    kw = np.array([[seats[s].xy[0], seats[s].xy[1], seats[s].top_z] for s in fixture_kpts])
    obj(name_to_id["fixture"], "fixture", masks["fixture"], kw, "fixture")
    return out


def _W_MASKS(cell):
    """Segmentation masks of the current sim state, cached per step (several predict_views calls per step)."""
    key = (id(cell.env), int(cell.env.step_count), float(cell.env.data.time))
    if _READY.get("mkey") != key:
        _READY["mkey"] = key
        _READY["masks"] = cell.masks()
    return _READY["masks"]


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


# ----------------------------------------------------------------------------------------------- the patch

def _install(arm: str) -> None:
    import numpy as np
    import eval_teacher_submission as m
    from policy.teacher import TeacherPolicy
    TeacherPolicy().load()                       # imports the vendored vlm_local exactly as the policy does
    mods = [mod for k, mod in list(sys.modules.items()) if k.endswith("classical.detector")
            and hasattr(mod, "_YOLOPartDetector")]
    for D in mods:
        cls = D._YOLOPartDetector
        if getattr(cls, "_attrib_orig", None) is None:
            cls._attrib_orig = cls.predict_views
        orig = cls._attrib_orig

        def predict_views(self, imgs_rgb, _orig=orig, _D=D):
            if _READY.get("arm") == "plain":         # A/B mode: the real detector, no truth bookkeeping
                return _orig(self, imgs_rgb)
            cell = m._W["cell"]
            views = [v for v in ("left", "right", "wrist") if isinstance(imgs_rgb.get(v), np.ndarray)]
            name_to_id = {n: i for i, n in enumerate(self.class_names)}
            fks = self.fixture_kpt_seats or {}
            fk = [fks[i] for i in sorted(fks)] if isinstance(fks, dict) else list(fks)
            fk = fk or ["bore_m16", "bore_m24", "bore_m30", "hex_m24", "hex_m30", "hex_m36"]
            _READY["step"] = int(cell.env.step_count)
            truth = {}
            for v in views:
                try:
                    truth[v] = _truth_objects(cell, v, name_to_id, fk)
                except Exception as exc:  # noqa: BLE001
                    _READY.setdefault("errs", []).append(repr(exc))
                    truth[v] = []
            arm_ = _READY["arm"]
            if arm_ == "oracle_mid":                 # oracle only after step 0 (wrist re-looks, verifies, pushes)
                arm_ = "yolo" if int(cell.env.step_count) == 0 else "oracle"
            real = _orig(self, imgs_rgb) if arm_ != "oracle" else {}
            out = {}
            for v in views:
                img = imgs_rgb[v]
                sx, sy = img.shape[1] / cell.mask_size[1], img.shape[0] / cell.mask_size[0]
                tobj = truth[v]
                if arm_ in ("yolo", "oracle_cls"):
                    _log_stats(v, tobj, real.get(v, []), sx, sy, self.class_names)
                if arm_ in ("oracle", "oracle_parts"):
                    dets = [_oracle_det(_D, v, t, self.class_names, sx, sy) for t in tobj
                            if not (arm_ == "oracle_parts" and t["name"] == "fixture")]
                    if arm_ == "oracle_parts":
                        dets += [d for d in real.get(v, []) if d.kind == "fixture"]
                    out[v] = dets
                elif arm_ == "oracle_cls":
                    dets = []
                    for d in real.get(v, []):
                        box = (d.xyxy[0] / sx, d.xyxy[1] / sy, d.xyxy[2] / sx, d.xyxy[3] / sy)
                        best = max(tobj, key=lambda t: _iou(box, t["box"]), default=None)
                        if best is not None and _iou(box, best["box"]) >= 0.5 and best["cid"] != d.class_id:
                            cn = self.class_names[best["cid"]]
                            from dataclasses import replace
                            d = replace(d, class_id=best["cid"], class_name=cn, kind=_D.canonical_kind(cn))
                        dets.append(d)
                    out[v] = dets
                else:
                    out[v] = real.get(v, [])
            return out

        cls.predict_views = predict_views


def _oracle_det(D, view, t, names, sx, sy):
    import numpy as np
    cn = names[t["cid"]]
    kp = t["kp"]
    kxy = np.zeros((6, 2))
    kcf = np.zeros(6)
    for i in range(6):
        if kp[i, 2] > 0:
            kxy[i] = (kp[i, 0] * sx, kp[i, 1] * sy)
            kcf[i] = 0.95 if kp[i, 2] == 2 else 0.6
    b = t["box"]
    return D.Detection2D(view=view, class_id=t["cid"], class_name=cn, kind=D.canonical_kind(cn), conf=CONF_ORACLE,
                         xyxy=(b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy), kpts_xy=kxy, kpts_conf=kcf)


def _log_stats(view, tobj, dets, sx, sy, names) -> None:
    import numpy as np
    st = _READY.setdefault("stats", [])
    boxes = [(d.xyxy[0] / sx, d.xyxy[1] / sy, d.xyxy[2] / sx, d.xyxy[3] / sy) for d in dets]
    used = set()
    for t in tobj:
        if t["px"] < MIN_PX:
            continue
        cands = sorted(((_iou(b, t["box"]), i) for i, b in enumerate(boxes)), reverse=True)
        rec = {"v": view, "cls": names[t["cid"]], "pose": t["pose"], "px": t["px"], "step": _READY.get("step", -1),
               "where": t.get("where", "?")}
        if cands and cands[0][0] >= 0.5:
            iou, i = cands[0]
            used.add(i)
            d = dets[i]
            rec.update(found=1, pred=d.class_name, conf=round(d.conf, 3), iou=round(iou, 3))
            errs = []
            nk = 6 if t["name"] == "fixture" else 3
            for k in range(nk):
                if t["kp"][k, 2] == 2 and d.kpts_conf[k] >= 0.3:
                    errs.append(round(float(np.hypot(d.kpts_xy[k, 0] / sx - t["kp"][k, 0],
                                                     d.kpts_xy[k, 1] / sy - t["kp"][k, 1])), 2))
                elif t["kp"][k, 2] == 2:
                    errs.append(None)        # visible but the detector gave no usable keypoint
            rec["kerr"] = errs
            ke = {}
            for k in range(nk):
                if t["kp"][k, 2] == 2:
                    ke[k] = (round(float(np.hypot(d.kpts_xy[k, 0] / sx - t["kp"][k, 0],
                                                  d.kpts_xy[k, 1] / sy - t["kp"][k, 1])), 2)
                             if d.kpts_conf[k] >= 0.3 else None)
            rec["ke"] = ke
            if t["name"] != "fixture" and all(t["kp"][k, 2] > 0 for k in (0, 1)) and d.kpts_conf[0] >= 0.3 \
                    and d.kpts_conf[1] >= 0.3:         # projected radius / half-length: the size cue (symmetry-free)
                rt = float(np.hypot(*(t["kp"][1, :2] - t["kp"][0, :2])))
                rp = float(np.hypot((d.kpts_xy[1, 0] - d.kpts_xy[0, 0]) / sx, (d.kpts_xy[1, 1] - d.kpts_xy[0, 1]) / sy))
                rec["r_true"], rec["r_pred"] = round(rt, 2), round(rp, 2)
        else:
            rec.update(found=0, pred=None, best_iou=round(cands[0][0], 3) if cands else 0.0)
        st.append(rec)
    for i, d in enumerate(dets):
        if i in used:
            continue
        if max((_iou(boxes[i], t["box"]) for t in tobj), default=0.0) < 0.3:
            st.append({"v": view, "fp": 1, "pred": d.class_name, "conf": round(d.conf, 3),
                       "step": _READY.get("step", -1)})


# ----------------------------------------------------------------------------------------------- Modal

def _install_perturb(spec_text: str) -> None:
    """PR #20's camera perturbations (rc/robust/fastener_perturb.py) on every observation the policy is sent:
    obs_to_envelope is wrapped, so the package sees the corrupted images exactly as under --perturb there."""
    import rc.common.types as T
    from rc.robust.fastener_perturb import parse_spec
    _READY["pspec"] = parse_spec(spec_text)
    if getattr(T, "_attrib_o2e", None) is None:
        T._attrib_o2e = T.obs_to_envelope

        def o2e(obs, *a, **k):
            pert = _READY.get("pert")
            if pert is not None:
                obs = pert.obs(obs)
            return T._attrib_o2e(obs, *a, **k)
        T.obs_to_envelope = o2e


def _run_episode(job: tuple, arm: str, pack: str, profile: str = "", perturb: str = "", stress: float = 0.0) -> dict:
    """One episode with the chosen detector arm (worker side; the cell and patch are set up once per process)."""
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools", "/repo/submission/teacher"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import eval_teacher_submission as m
    state = "truth" if arm == "truth" else "perception"
    if _READY.get("key") != (pack, state):
        m._init(state, pack, state == "perception", "official", True, "")
        if pack:                          # the pack's harder scene profile (<pack>/profiles/eval.json), if any
            from rc_engine.tasks import variation
            variation.load_eval_profile(pack)
        if stress > 0:
            from rc.robust.fastener_perturb import apply_scene_stress
            apply_scene_stress(stress)
        if perturb:
            _install_perturb(perturb)
        _READY["key"] = (pack, state)
        _install(arm)
        _install_fixture_log()
    if perturb:
        from rc.robust.fastener_perturb import Perturber
        _READY["pert"] = Perturber(_READY["pspec"], int(job[1]))
    if profile:
        m._W["cell"]._get(job[0]).profile = profile
    _READY["arm"] = arm
    _READY["stats"] = []
    _READY["errs"] = []
    _READY["fix"] = {}
    t0 = time.time()
    try:
        r = m.run_one(tuple(job))
    except Exception as exc:  # noqa: BLE001
        r = {"task": job[0], "seed": job[1], "error": repr(exc), "points": 0.0, "success": False, "steps": 0}
    try:                                     # true fixture (static body) in the same base frame as perception
        from rc.oracle.fastener_state import TruthSource
        f = TruthSource(m._W["cell"])._fixture
        fx = {"true": [f.x, f.y, f.yaw]} | _READY.get("fix", {})
        for k in ("first", "last"):
            if k in fx:
                e = fx[k]
                fx[k + "_err_mm"] = round(1000 * math.hypot(e[0] - f.x, e[1] - f.y), 2)
                fx[k + "_err_deg"] = round(abs((math.degrees(e[2] - f.yaw) + 180) % 360 - 180), 2)
        r["fixture"] = fx
    except Exception as exc:  # noqa: BLE001
        r["fixture"] = {"error": repr(exc)}
    r["arm"] = arm
    r["profile"] = profile or "public"
    r["perturb"], r["stress"] = perturb, stress
    r["det_stats"] = _READY.get("stats", [])
    r["attrib_errs"] = _READY.get("errs", [])[:5]
    r["host"] = os.uname().nodename
    r["wall_s"] = round(time.time() - t0, 1)
    return r


def _install_fixture_log() -> None:
    """Record the policy's fixture estimate after its first and last perception update."""
    from policy.teacher import TeacherPolicy
    if getattr(TeacherPolicy, "_attrib_act", None) is not None:
        return
    TeacherPolicy._attrib_act = TeacherPolicy.act

    def act(self, req):
        out = TeacherPolicy._attrib_act(self, req)
        st = getattr(self, "state", None)
        fx = getattr(st, "fixture", None)
        if fx is not None:
            v = [float(fx.x), float(fx.y), float(fx.yaw)]
            _READY.setdefault("fix", {}).setdefault("first", v)
            _READY["fix"]["last"] = v
        return out
    TeacherPolicy.act = act


def _run_pair(job, arm, pack, profile="", perturb="", stress=0.0, extra=None):
    """Arm "pair": the same job with /weights (arm "base") and /weights_alt (arm "alt") back to back in one
    container; the order alternates with the seed so neither detector always runs first."""
    out = []
    order = ("base", "alt") if int(job[1]) % 2 == 0 else ("alt", "base")
    for a in order:
        if a == "alt":
            os.environ["RC_DETECTOR_PATH"] = "/weights_alt/perception/detector.pt"
        else:
            os.environ.pop("RC_DETECTOR_PATH", None)
        r = _run_episode(job, "plain", pack, profile, perturb, stress)
        r["arm"] = a
        r["detector"] = os.environ.get("RC_DETECTOR_PATH", "/weights/perception/detector.pt")
        r.update(extra or {})
        out.append(r)
    os.environ.pop("RC_DETECTOR_PATH", None)
    return out


def _pool_run(args):
    if args[1] == "pair":
        return _run_pair(*args)
    return _run_episode(*args[:6])


if modal is not None:
    PROCS = int(os.environ.get("RC_MODAL_PROCS", "12"))
    GPUS = int(os.environ.get("RC_MODAL_GPUS", "4"))

    @app.function(cpu=2.0, memory=6144, timeout=2400, gpu=GPU,
                  max_containers=int(os.environ.get("RC_MODAL_MAX", "64")))
    def episode(job: tuple, arm: str, pack: str, profile: str = "", perturb: str = "", stress: float = 0.0,
                extra: dict | None = None):
        if arm == "pair":
            return _run_pair(job, arm, pack, profile, perturb, stress, extra)
        r = _run_episode(job, arm, pack, profile, perturb, stress)
        r.update(extra or {})
        return r

    @app.function(cpu=float(PROCS + 2), memory=4096 * PROCS, timeout=6 * 3600, gpu=GPU, max_containers=GPUS)
    def batch(items: list):
        """GPU mode: PROCS episode processes share one GPU (EGL rendering + the detector); yields rows."""
        from multiprocessing import get_context
        with get_context("spawn").Pool(PROCS, maxtasksperchild=6) as pool:
            for r in pool.imap_unordered(_pool_run, items):
                for x in (r if isinstance(r, list) else [r]):
                    yield x

    @app.local_entrypoint()
    def main(tasks: str = "all", pack: str = "configs/fastener_tasks_v3", seeds: str = "500-511",
             arms: str = "yolo,oracle", out: str = "", profile: str = "", jobs_file: str = "", skip: str = "",
             perturb: str = "", stress: float = 0.0, plan: str = ""):
        sys.path.insert(0, str(ROOT / "tools"))
        sys.path.insert(0, str(ROOT))
        from eval_fastener import parse_seeds
        task_list = tasks.split(",")
        if pack and task_list == ["all"]:
            from tools.fastener_pack import pack_ids
            task_list = pack_ids(pack)
        if jobs_file:                            # [[task, seed, profile?], ...]
            pairs = [(j[0], int(j[1]), j[2] if len(j) > 2 else profile) for j in json.loads(Path(jobs_file).read_text())]
        else:
            pairs = [(t, s, profile) for t in task_list for s in parse_seeds(seeds)]
        jobs = [((t, s, False), a, pr) for a in arms.split(",") for t, s, pr in pairs]
        print(f"[det-attrib] {len(jobs)} episodes, arms={arms}, engine={ENGINE}, weights={WEIGHTS}", flush=True)
        t0 = time.time()
        rows = []
        path = Path(out or f"/tmp/det_attrib_{int(t0)}.json")
        items = [(list(j), a, pack, pr, perturb, stress) for j, a, pr in jobs]
        if plan:      # mixed packs / arms / profiles in ONE app: [[task, seed, profile, pack, arm(, extra row fields)]]
            items = [([x[0], int(x[1]), False], x[4], x[3], x[2], perturb, stress, x[5] if len(x) > 5 else None)
                     for x in json.loads(Path(plan).read_text())]
            jobs = items
        if skip:                                 # rows already in these result files (resume)
            done = {(r["task"], int(r["seed"]), r.get("profile", "public"), r["arm"]) for f in skip.split(",")
                    for r in json.loads(Path(f).read_text())["episodes"] if "arm" in r and not r.get("error")}
            items = [it for it in items if not (
                (it[0][0], int(it[0][1]), it[3] or "public", it[1]) in done
                or (it[1] == "pair" and all((it[0][0], int(it[0][1]), it[3] or "public", a) in done
                                            for a in ("base", "alt"))))]
            print(f"[det-attrib] {len(items)} to run after skipping {len(done)} done", flush=True)
        if GPU:
            import random as _r
            _r.Random(0).shuffle(items)
            n = max(1, min(GPUS, len(items) // PROCS))
            chunks = [items[i::n] for i in range(n)]
            it = _iter_batches(batch, chunks)
        else:
            it = (x for rr in episode.starmap(items, order_outputs=False, return_exceptions=True)
                  for x in (rr if isinstance(rr, list) else [rr]))
        for r in it:
            if isinstance(r, Exception):
                print(f"[det-attrib] container error: {r!r}", flush=True)
                continue
            rows.append(r)
            print(f"[det-attrib] {len(rows)}/{len(jobs)} {r.get('arm')} {r['task']:28s} s{r['seed']} "
                  f"{'OK ' if r['success'] else 'no '} {r['points']:6.1f} {r.get('error', '')}", flush=True)
            if len(rows) % 50 == 0:
                path.write_text(json.dumps({"episodes": rows}, default=str))
        path.write_text(json.dumps({"episodes": rows, "args": {"tasks": tasks, "pack": pack, "seeds": seeds,
                                                                 "arms": arms, "profile": profile, "perturb": perturb,
                                                                 "stress": stress, "engine": str(ENGINE),
                                                                 "weights": str(WEIGHTS)}}, default=str))
        print(f"wrote {path} in {time.time() - t0:.0f}s")
        report(str(path))


def _iter_batches(fn, chunks):
    """Rows from generator calls of `fn` over chunks, as they arrive (one spawned call per chunk)."""
    import queue
    import threading
    q: queue.Queue = queue.Queue()

    def pump(ch):
        try:
            for r in fn.remote_gen(ch):
                q.put(r)
        except Exception as exc:  # noqa: BLE001
            q.put(exc)
        q.put(None)
    ts = [threading.Thread(target=pump, args=(ch,), daemon=True) for ch in chunks]
    for t in ts:
        t.start()
    left = len(ts)
    while left:
        r = q.get()
        if r is None:
            left -= 1
            continue
        yield r


# ----------------------------------------------------------------------------------------------- report

def report(path: str) -> None:
    d = json.loads(Path(path).read_text())
    rows = [r for r in d["episodes"] if "arm" in r]
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["task"] + ("" if r.get("profile", "public") == "public" else "@" + r["profile"])][r["arm"]].append(r)
    arms = sorted({r["arm"] for r in rows},
                  key=["truth", "plain", "yolo", "oracle_cls", "oracle_mid", "oracle_parts", "oracle"].index)
    print("\n## Episode outcome by arm (success/n, mean points)")
    print(f"{'task':38s} " + " ".join(f"{a:>16s}" for a in arms))
    tot = defaultdict(lambda: [0, 0, 0.0])
    for t in sorted(by):
        cells = []
        for a in arms:
            rr = by[t].get(a, [])
            s, n, p = sum(x["success"] for x in rr), len(rr), sum(x["points"] for x in rr)
            tot[a][0] += s
            tot[a][1] += n
            tot[a][2] += p
            cells.append(f"{s:2d}/{n:<2d} {p / max(n, 1):6.1f}".rjust(16))
        print(f"{t[:38]:38s} " + " ".join(cells))
    print(f"{'TOTAL':38s} " + " ".join(f"{s:3d}/{n:<3d} {p / max(n, 1):5.1f}".rjust(16) for s, n, p in
                                       (tot[a] for a in arms)))
    # paired per-episode deltas vs yolo
    if "yolo" in arms:
        base = {(r["task"], r["seed"], r.get("profile")): r for r in rows if r["arm"] == "yolo"}
        for a in arms:
            if a == "yolo":
                continue
            ds = [r["points"] - base[(r["task"], r["seed"], r.get("profile"))]["points"] for r in rows
                  if r["arm"] == a and (r["task"], r["seed"], r.get("profile")) in base]
            if ds:
                import statistics as S
                m = S.mean(ds)
                se = S.pstdev(ds) / math.sqrt(len(ds)) if len(ds) > 1 else 0.0
                print(f"paired {a} - yolo: {m:+.2f} pts/ep [{m - 1.96 * se:+.2f}, {m + 1.96 * se:+.2f}] n={len(ds)}")
    # per profile x arm totals and the fixture estimate error (first / last perception update)
    import statistics as S
    print("\n## totals by profile x arm (success/n, mean pts [95% CI]) and fixture error (first update)")
    pa = defaultdict(list)
    for r in rows:
        pa[(r.get("profile", "public"), r["arm"])].append(r)
    for (pr, a), rr in sorted(pa.items()):
        pts = [x["points"] for x in rr]
        m = S.mean(pts)
        ci = 1.96 * (S.pstdev(pts) / math.sqrt(len(pts))) if len(pts) > 1 else 0.0
        fe = sorted(x["fixture"]["first_err_mm"] for x in rr if "first_err_mm" in (x.get("fixture") or {}))
        fy = sorted(x["fixture"]["first_err_deg"] for x in rr if "first_err_deg" in (x.get("fixture") or {}))
        q = lambda v, p: v[int(p * (len(v) - 1))] if v else float("nan")  # noqa: E731
        stops = sum(1 for x in rr if x.get("protective_stop"))
        print(f"{pr:8s} {a:11s} {sum(x['success'] for x in rr):4d}/{len(rr):<4d} {m:6.1f} [{m - ci:6.1f},{m + ci:6.1f}]"
              f"  fixture mm med {q(fe, .5):5.1f} p90 {q(fe, .9):5.1f} | deg med {q(fy, .5):4.1f} p90 {q(fy, .9):4.1f}"
              f" max {q(fy, 1.0):5.1f}  stops {stops}")
    _det_tables([s for r in rows if r["arm"] == "yolo" for s in r.get("det_stats", [])])


def _det_tables(st: list[dict], title: str = "") -> None:
    import statistics as S
    if not st:
        return
    objs = [s for s in st if "fp" not in s]
    print(f"\n## det stats{title}: {len(objs)} true-object views, {sum(1 for s in st if 'fp' in s)} false positives")
    has_where = any("where" in s for s in objs)
    if has_where:
        print("\n### class accuracy by part state (held = in the gripper, seated = in a fixture seat)")
        wg = defaultdict(list)
        for s in objs:
            if s["cls"] != "fixture":
                wg[(s.get("where", "?"), s["v"] if s["v"] == "wrist" else "side")].append(s)
        for k, g in sorted(wg.items()):
            f = [s for s in g if s["found"]]
            print(f"{'/'.join(k):16s} n={len(g):6d} recall={len(f) / len(g):.3f} "
                  f"cls_ok={sum(s['pred'] == s['cls'] for s in f) / max(len(f), 1):.3f}")
    for scope in (["free"] if has_where else []) + ["all"]:
        sel = [s for s in objs if scope == "all" or s.get("where") in (scope, "fixture")]
        print(f"\n### per class, {scope} parts (kp0 = centre / shank keypoint px error; r = projected radius "
              f"or half-length pred/true, the size cue)")
        print(f"{'class':14s} {'view':6s} {'n':>6s} {'recall':>7s} {'cls_ok':>7s} {'kp0_med':>7s} {'kp0_p90':>7s} "
              f"{'kp_med':>7s} {'r_ratio':>7s}  top confusions")
        groups = defaultdict(list)
        for s in sel:
            groups[(s["cls"], s["v"] if s["v"] == "wrist" else "side")].append(s)
        for (c, v), g in sorted(groups.items()):
            f = [s for s in g if s["found"]]
            ok = [s for s in f if s["pred"] == c]
            ke = sorted(e for s in f for e in (s.get("ke") or {}).values() if e is not None) if has_where else \
                sorted(e for s in f for e in s.get("kerr", []) if e is not None)
            k0 = sorted(s["ke"].get("0", s["ke"].get(0)) for s in f if s.get("ke") and
                        s["ke"].get("0", s["ke"].get(0)) is not None)
            rr = [s["r_pred"] / s["r_true"] for s in f if s.get("r_true", 0) > 3]
            conf = defaultdict(int)
            for s in f:
                if s["pred"] != c:
                    conf[s["pred"]] += 1
            q = lambda a, p: a[int(p * (len(a) - 1))] if a else float("nan")  # noqa: E731
            print(f"{c:14s} {v:6s} {len(g):6d} {len(f) / len(g):7.3f} {len(ok) / max(len(f), 1):7.3f} "
                  f"{q(k0, .5):7.1f} {q(k0, .9):7.1f} {q(ke, .5):7.1f} {(S.median(rr) if rr else float('nan')):7.3f}  "
                  + ", ".join(f"{k}:{n}" for k, n in sorted(conf.items(), key=lambda x: -x[1])[:3]))
    print("\n### recall / class accuracy by pose (parts" + (", free only)" if has_where else ")"))
    pg = defaultdict(list)
    for s in objs:
        if s["cls"] != "fixture" and (not has_where or s.get("where") == "free"):
            pg[(s["cls"].split("_")[0], s["pose"], s["v"] if s["v"] == "wrist" else "side")].append(s)
    for k, g in sorted(pg.items()):
        f = [s for s in g if s["found"]]
        print(f"{'/'.join(k):28s} n={len(g):6d} recall={len(f) / len(g):.3f} "
              f"cls_ok={sum(s['pred'] == s['cls'] for s in f) / max(len(f), 1):.3f}")
    fps = defaultdict(int)
    for s in st:
        if "fp" in s:
            fps[(s["pred"], s["v"] if s["v"] == "wrist" else "side", s["conf"] >= 0.5)] += 1
    print("\n### false positives (class, view, conf>=0.5): "
          + ", ".join(f"{k}:{n}" for k, n in sorted(fps.items(), key=lambda x: -x[1])[:12]))


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] == "report":
    report(sys.argv[2])
