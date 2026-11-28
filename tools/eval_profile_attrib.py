"""Eval-profile attribution and paired A/B: which scene axis of the judged 'eval' profile costs the camera path points.

1 of 4 judged reps of every task (public and hidden) plays the organisers' private `eval` scene profile. This tool runs
the judged-like package path (tools/eval_teacher_submission.run_one, --state perception, plus --state truth for the
points perception costs) on the same tasks and seeds under scene VARIANTS that widen ONE axis of the public profile
(engine/rc_engine/assets/variation/public.json) at a time, and the full eval-like profile:

    public        public.json (baseline)
    fixture       fixture pose +-6 cm / +-35 deg (the engine's bounds)
    camera        tripod jitter +-3 cm / +-3 deg
    camera5       tripod jitter +-5 cm / +-5 deg (the engine allows camera pos up to +-5 cm)
    clutter       up to 4 clutter parts, some touching a task part (the task's own clutter pool)
    clutter_alien as clutter, plus eval-only `clutter_parts`: every kit nut/washer of a shape no goal part has
    light         the eval-like light / tint / shade ranges (configs/champion_gate/standins/profiles/eval.json)
    eval          configs/champion_gate/standins/profiles/eval.json (all axes)
    evalmax       eval + camera5 + clutter_alien

Every variant is mounted as the engine's `eval` profile (variation.load_eval_profile) right before its episode, so the
seed's draws are paired across variants (same uniform fractions, scaled ranges). Per rep it logs, on top of the
perception atlas (tools/perception_atlas.py: step-0 part errors, misses, phantoms, fixture/seat error, re-looks):

* the true fixture pose and the estimate, and which fixture path ran (wrist seat keypoints, n seats, or the tripod
  silhouette fallback with its +-55 mm / +-20 deg grid);
* per tripod: the true jitter, the self-calibration result (dpos/drot, whether it sat on a search bound), and the
  table-plane error of a 5x5 grid of table points seen through the calibrated vs the nominal camera (mm);
* `_clean` merges (dedup) at every look, with the nearest true part and whether that part was then missed;
* /act time per call (max) and per rep (total; the judged budget is 60 s per rep).

Arms (A/B): each job runs every arm in the SAME worker process, back to back (cross-container pairs are noisy). An arm
is a set of environment variables (the perception flags read them per call).

    # attribution: camera + truth, every variant
    RC_ENGINE=<engine> RC_WEIGHTS_DIR=<det weights> MODAL_PROFILE=... \
        modal run tools/eval_profile_attrib.py --seeds 2600-2611 --out /home/deploy/team/results/evalprof_attr
    # A/B of flags, eval + public only
    modal run tools/eval_profile_attrib.py --seeds 2612-2623 --variants public,eval \
        --arms 'base:;fix:RC_FIXTURE_WIDE=1' --out .../evalprof_ab
    # local smoke
    python tools/eval_profile_attrib.py run --tasks bolt_to_tray --seeds 2600 --variants fixture --out /tmp/x
    python tools/eval_profile_attrib.py report --cam X_cam.jsonl --truth X_truth.jsonl
Measurement only: nothing here changes what the policy does.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import tempfile
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "tools").is_dir() and Path("/repo/tools").is_dir():     # Modal runs the entry file as /root/<name>.py
    ROOT = Path("/repo")
for _p in (str(ROOT), str(ROOT / "tools"), str(ROOT / "submission" / "teacher")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

EVAL_LIKE = ROOT / "configs" / "champion_gate" / "standins" / "profiles" / "eval.json"
STANDIN_PACK = "configs/champion_gate/standins"
HL1_PACK = os.environ.get("RC_HL1_PACK", "/home/deploy/team/wt-evalsuite/configs/fastener_tasks_hl1")
PUBLIC_TASKS = ["bolt_to_tray", "bolt_and_nut_to_fixture"]
VARIANTS = ["public", "fixture", "camera", "camera5", "clutter", "clutter_alien", "light", "eval", "evalmax"]
LIGHT_KEYS = ("light", "table_tint", "fixture_shade", "part_shade")


# ------------------------------------------------------------------ profiles


def _public_doc() -> dict:
    eng = Path(os.environ.get("RC_ENGINE", "/engine"))
    return json.loads((eng / "rc_engine" / "assets" / "variation" / "public.json").read_text())


def variant_doc(variant: str, alien: dict | None = None) -> dict | None:
    """The profile document of a variant (None = the engine's public profile)."""
    if variant == "public":
        return None
    pub, ev = _public_doc(), json.loads(EVAL_LIKE.read_text())
    d = copy.deepcopy(pub)
    if variant == "fixture":
        d["fixture_pose"] = {"xy_m": 0.06, "yaw_deg": 35}
    elif variant == "camera":
        d["camera_jitter"] = {"pos_m": 0.03, "rot_deg": 3.0}
    elif variant == "camera5":
        d["camera_jitter"] = {"pos_m": 0.05, "rot_deg": 5.0}
    elif variant in ("clutter", "clutter_alien"):
        d["clutter"] = {"max": 4, "touching": True}
    elif variant == "light":
        for k in LIGHT_KEYS:
            d[k] = copy.deepcopy(ev[k])
    elif variant in ("eval", "evalmax"):
        d = copy.deepcopy(ev)
        if variant == "evalmax":
            d["camera_jitter"] = {"pos_m": 0.05, "rot_deg": 5.0}
    else:
        raise ValueError(f"unknown variant {variant!r}")
    if variant in ("clutter_alien", "evalmax") and alien:
        d["clutter_parts"] = alien
    d["profile"] = "eval"
    d["notes"] = f"eval_profile_attrib variant {variant}"
    return d


def alien_clutter(task_ids: list[str]) -> dict:
    """task_id -> every kit nut/washer of a shape that no goal part has (and not a part kind already in the scene)."""
    from rc_engine.tasks import tabletop as tt
    out = {}
    for tid in task_ids:
        task = tt.TASKS.get(tid)
        if task is None:
            continue
        kinds = {tp.part.part_id for tp in (*task.parts, *task.clutter)}
        names = {tp.name: tp.part for tp in task.parts}
        goal_shapes = {names[n].shape for g in task.goals for n in (g.part, g.on) if n and n in names}
        pool = [pid for pid, p in tt.KIT.items() if p.shape in ("nut", "washer") and p.shape not in goal_shapes
                and pid not in kinds]
        # the engine takes at most 4 clutter parts per list: alternate shapes, smallest and largest first
        by_shape = [sorted([q for q in pool if tt.KIT[q].shape == sh], key=lambda q: tt.KIT[q].width if hasattr(
            tt.KIT[q], "width") else q) for sh in ("washer", "nut")]
        pick = []
        for lst in by_shape:
            while lst and len(pick) < 4:
                pick.append(lst.pop(0))
                if lst and len(pick) < 4:
                    pick.append(lst.pop(-1))
                break
        rest = [q for lst in by_shape for q in lst]
        pick += rest[: 4 - len(pick)]
        if pick:
            out[tid] = [{"part": pid} for pid in pick[:4]]
    return out


_PROFILE_DIRS: dict[str, Path] = {}


def mount_variant(variant: str, alien: dict | None) -> str:
    """Make `variant` the engine's eval profile; returns the reset profile name."""
    from rc_engine.tasks import variation
    if variant == "public":
        return "public"
    if variant not in _PROFILE_DIRS:
        root = Path(tempfile.mkdtemp(prefix=f"evalprof_{variant}_"))
        (root / "profiles").mkdir()
        (root / "profiles" / "eval.json").write_text(json.dumps(variant_doc(variant, alien)))
        _PROFILE_DIRS[variant] = root
    if variation.load_eval_profile(_PROFILE_DIRS[variant]) is None:
        raise RuntimeError(f"variant {variant}: profile did not mount")
    return "eval"


# ------------------------------------------------------------------ eval-only hooks (on top of the atlas hooks)

_X: dict = {}      # per-rep extra record
_W: dict = {}


def _np():
    import numpy as np
    return np


def _true_cams() -> dict:
    """World pose of the tripod cameras as rendered this episode (perception Camera convention = MuJoCo's)."""
    np = _np()
    env = _W["m"]._W["cell"].env
    m, d = env.model, env.data
    import mujoco
    mujoco.mj_forward(m, d)
    out = {}
    for name in ("left", "right"):
        try:
            i = m.camera(name).id
        except Exception:  # noqa: BLE001
            continue
        out[name] = (np.array(d.cam_xpos[i], float), np.array(d.cam_xmat[i], float).reshape(3, 3),
                     float(m.cam_fovy[i]))
    return out


def _ground_err_mm(V, est_cam, true_pose) -> float:
    """Median table-plane error (mm) of a 5x5 grid of table points: true pixel -> ray of the estimated camera."""
    np = _np()
    pos, mat, fovy = true_pose
    tc = V.Camera("t", pos, mat, fovy, est_cam.width, est_cam.height)
    errs = []
    for x in np.linspace(0.45, 0.95, 5):
        for y in np.linspace(-0.35, 0.35, 5):
            p = np.array([x, y, 0.02])
            u, v, dep = tc.project(p[None])
            if dep[0] <= 0.05 or not (0 <= u[0] < est_cam.width and 0 <= v[0] < est_cam.height):
                continue
            q = est_cam.intersect_z(float(u[0]), float(v[0]), 0.02)
            if q is not None:
                errs.append(float(np.linalg.norm(q[:2] - p[:2])) * 1000)
    return round(float(np.median(errs)), 1) if errs else -1.0


def _patch_extra() -> None:
    from ghost import perception as gp
    from vlm_local.classical import vision as V  # type: ignore
    _W["V"] = V
    E = gp.Estimator
    if getattr(E, "_evalprof", False):
        return
    E._evalprof = True
    o_full = E._full

    def _full(self, obs, step, first):
        _X["est"] = self
        _X["in_first"] = bool(first)
        n0 = len(self.log)
        try:
            o_full(self, obs, step, first)
        finally:
            _X["in_first"] = False
        try:
            _rec_dedup(self, self.log[n0:], step, first)
        except Exception as exc:  # noqa: BLE001
            _X.setdefault("hook_errors", []).append(f"dedup {exc!r}")
    E._full = _full

    o_hint = V._wrist_fixture_hint

    def _hint(obs):
        r = o_hint(obs)
        try:
            _rec_hint(r)
        except Exception as exc:  # noqa: BLE001
            _X.setdefault("hook_errors", []).append(f"hint {exc!r}")
        return r

    def _rec_hint(r):
        if _X.get("in_first") and "fixture_path" not in _X:
            if r is None:
                _X["fixture_path"] = {"src": "silhouette"}
            else:
                _X["fixture_path"] = {"src": "wrist", "n_seats": len(r.get("observed_seats") or {}), "rimfit": r.get("rimfit"),
                                      "pose": [round(float(r["fixture_position"][0]), 4),
                                               round(float(r["fixture_position"][1]), 4),
                                               round(math.degrees(float(r["fixture_yaw"])), 2)]}
    V._wrist_fixture_hint = _hint

    o_fit = V._fit_fixture_pose

    def _fit(views):
        pose, conf = o_fit(views)
        if _X.get("in_first") and len(_X.get("silhouette_fits", [])) < 4:
            _X.setdefault("silhouette_fits", []).append([round(float(pose[0]), 4), round(float(pose[1]), 4),
                                                          round(math.degrees(float(pose[2])), 2), round(conf, 3)])
        return pose, conf
    V._fit_fixture_pose = _fit

    o_cal = V._calibrate_side_camera

    def _cal(img, name, maps, rmask, fixture_xyyaw, **kw):
        cam, info = o_cal(img, name, maps, rmask, fixture_xyyaw, **kw)
        if _X.get("in_first") and fixture_xyyaw is not None and not kw.get("_wide"):
            try:
                tp = _X.get("true_cams", {}).get(name)
                np = _np()
                nom_pos, nom_mat = V.side_camera_pose(name)
                nom = V.Camera(name, np.asarray(nom_pos, float), np.asarray(nom_mat, float), cam.fovy_deg,
                               cam.width, cam.height)
                dp, dr = info.get("dpos", [0, 0, 0]), info.get("drot_deg", [0, 0, 0])
                row = {"dpos_mm": [round(v * 1000, 1) for v in dp], "drot_deg": [round(v, 2) for v in dr],
                       "at_bound": bool(any(abs(v) >= 0.0395 for v in dp) or any(abs(v) >= 4.45 for v in dr)),
                       "score": round(float(info.get("score", 0.0)), 3),
                       "wide_from": info.get("wide_from_score"), "wide_rejected": info.get("wide_rejected_score")}
                if tp is not None:
                    row["pos_err_mm"] = round(float(np.linalg.norm(cam.pos - tp[0])) * 1000, 1)
                    row["ground_mm"] = _ground_err_mm(V, cam, tp)
                    row["ground_nominal_mm"] = _ground_err_mm(V, nom, tp)
                _X.setdefault("calib", {})[name] = row
            except Exception as exc:  # noqa: BLE001
                _X.setdefault("hook_errors", []).append(f"calib {exc!r}")
        return cam, info
    V._calibrate_side_camera = _cal


def _rec_dedup(est, entries, step: int, first: bool) -> None:
    np = _np()
    ded = [e for e in entries if str(e.get("kind", "")).startswith("dedup")]
    if not ded:
        return
    from tools.perception_atlas import _truth
    tr = _truth(step)
    for e in ded:
        p = np.asarray(e.get("pos") or [9, 9, 9], float)
        near = sorted((float(np.linalg.norm(t.pos[:2] - p[:2])), tn, t.kit_id) for tn, t in tr.parts.items())
        row = {"step": step, "first": first, "kind": e["kind"], "kit": e.get("kit") or e.get("kind_est")}
        if near:
            row.update(near_true=near[0][1], near_kit=near[0][2], near_mm=round(near[0][0] * 1000, 1))
            # a second true part within 4 cm of the deleted detection = two real parts close together (touching)
            row["second_true_mm"] = round(near[1][0] * 1000, 1) if len(near) > 1 else None
        _X.setdefault("dedup", []).append(row)


def _wrap_act() -> None:
    from policy.teacher import TeacherPolicy
    if getattr(TeacherPolicy, "_evalprof", False):
        return
    TeacherPolicy._evalprof = True
    o = TeacherPolicy.act

    def act(self, req):
        t = time.perf_counter()
        try:
            return o(self, req)
        finally:
            dt = time.perf_counter() - t
            _X["act_n"] = _X.get("act_n", 0) + 1
            _X["act_total_s"] = _X.get("act_total_s", 0.0) + dt
            _X["act_max_s"] = max(_X.get("act_max_s", 0.0), dt)
    TeacherPolicy.act = act


# ------------------------------------------------------------------ worker


def init_worker(state: str, packs: list[str]) -> None:
    import eval_teacher_submission as m
    m._init(state, packs[0], state == "perception", "official", False, "")
    from tools.fastener_pack import register_pack
    for p in packs[1:]:
        register_pack(p)
    import tools.perception_atlas as PA
    PA._W.update(m=m, state=state)
    _W.update(m=m, state=state, PA=PA)
    if state == "perception":
        sys.path.insert(0, str(ROOT / "submission" / "teacher" / "ghost" / "perception"))
        PA._patch()
        _patch_extra()
    _wrap_act()


def _set_env(arm_env: dict) -> dict:
    old = {k: os.environ.get(k) for k in arm_env}
    for k, v in arm_env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    return old


def _evict(cell, task: str) -> None:
    env = cell._envs.pop(task, None)
    if env is None:
        return
    if cell.env is env:
        cell.env = None
    seg = getattr(cell, "_seg", None)
    if seg is not None and seg[0] is getattr(env, "model", None):
        try:
            seg[1].close()
        except Exception:  # noqa: BLE001
            pass
        cell._seg = None
    try:
        env.close()
    except Exception:  # noqa: BLE001
        pass


def run_one_arm(task: str, seed: int, variant: str, arm: str, arm_env: dict, alien: dict) -> dict:
    m, PA = _W["m"], _W["PA"]
    cell = m._W["cell"]
    t0 = time.time()
    old = _set_env(arm_env)
    try:
        prof = mount_variant(variant, alien)
        key = (variant if variant in ("clutter_alien", "evalmax") else "std")
        env = cell._envs.get(task)
        if env is not None and getattr(env, "_evalprof_key", None) != key:
            _evict(cell, task)               # the eval clutter pool is built into the model at construction
        env = cell._get(task)
        env._evalprof_key = key
        env.profile = prof
        m._W["profile"] = prof               # newer run_one (sub5-build) re-applies _W["profile"] at reset
        env._goal_episode = None             # the goal picture cache is keyed by (seed, 'eval'): not per variant
        _X.clear()
        PA._REC = {} if _W["state"] == "perception" else None
        rec = None
        try:
            if _W["state"] == "perception":
                _X["_pending_cams"] = True
                # true tripod poses are only known after reset: run_one resets, so take them at the first look
                o_reset = cell.reset

                def reset(*a, **k):
                    r = o_reset(*a, **k)
                    try:
                        _X["true_cams"] = _true_cams()
                    except Exception as exc:  # noqa: BLE001
                        _X.setdefault("hook_errors", []).append(f"true_cams {exc!r}")
                    return r
                cell.reset = reset
                try:
                    r = _probe0(cell, task, seed) if _W.get("probe") else m.run_one((task, seed, False))
                finally:
                    del cell.reset
            else:
                r = m.run_one((task, seed, False))
        finally:
            rec, PA._REC = PA._REC, None
    finally:
        _set_env({k: v for k, v in old.items()})
    r.update(variant=variant, arm=arm, state=_W["state"], profile=variant, wall_s=round(time.time() - t0, 1))
    try:
        e = cell.env
        fp = e.fixture_pose
        r["fixture_true"] = [round(float(fp.x), 4), round(float(fp.y), 4), round(math.degrees(float(fp.yaw)), 2)]
        ep = getattr(e, "episode", None)
        if ep is not None:
            r["cam_jitter"] = {k: {"dpos_mm": [round(float(x) * 1000, 1) for x in v[0]],
                                   "drot_deg": [round(math.degrees(float(x)), 2) for x in v[1]]}
                               for k, v in ep.camera_offset.items()}
        r["clutter_active"] = list(getattr(e, "active_clutter", ()) or ())
        r["clutter_kits"] = [e._parts[n].part.part_id for n in r["clutter_active"] if n in e._parts]
        r["truth_goals"] = [{"part": g.part, "seat": g.seat or "", "on": g.on or "",
                             "kit": e._parts[g.part].part.part_id if g.part in e._parts else ""} for g in e.task.goals]
    except Exception as exc:  # noqa: BLE001
        r["meta_error"] = repr(exc)
    r["act_total_s"] = round(_X.get("act_total_s", 0.0), 2)
    r["act_max_s"] = round(_X.get("act_max_s", 0.0), 3)
    if rec is not None:
        rec.pop("_src", None)
        r["atlas"] = rec
        r["evalprof"] = {k: v for k, v in _X.items() if k not in ("est", "in_first", "_pending_cams", "true_cams",
                                                                  "act_n", "act_total_s", "act_max_s")}
    return r


def _probe0(cell, task: str, seed: int) -> dict:
    """Step 0 only (reset + the first /act call: the full tripod + wrist look and the plan), for the perception part
    of the attribution without rendering a whole episode (CPU containers, ~10 s)."""
    from policy.teacher import TeacherPolicy
    from rc.common.types import obs_to_envelope
    t0 = time.time()
    pol = TeacherPolicy()
    pol.load()
    obs = cell.reset(task, seed, nudge=False)
    env_d = obs_to_envelope(obs, f"{task}-{seed}-p0", cameras=("wrist", "left", "right"), goal_camera="goal")
    t1 = time.perf_counter()
    pol.act(env_d)
    return {"task": task, "seed": seed, "probe": True, "act0_s": round(time.perf_counter() - t1, 3),
            "points": 0.0, "success": False, "steps": 0, "policy_errors": pol.errors, "wall_s": round(time.time() - t0, 1)}


def run_job(job) -> list[dict]:
    """job = [task, seed, variant, arms, alien]; arms = [[name, {env}], ...]; one row per arm, same process."""
    task, seed, variant, arms, alien = job[0], int(job[1]), job[2], job[3], job[4]
    out = []
    for name, env in arms:
        try:
            out.append(run_one_arm(task, seed, variant, name, env, alien))
        except Exception as exc:  # noqa: BLE001
            out.append({"task": task, "seed": seed, "variant": variant, "profile": variant, "arm": name,
                        "state": _W.get("state"), "error": f"worker {exc!r}", "trace": traceback.format_exc()[-1500:],
                        "points": 0.0, "success": False, "steps": 0})
    return out


def parse_arms(text: str) -> list:
    """'base:;fix:RC_A=1,RC_B=0' -> [['base', {}], ['fix', {'RC_A': '1', 'RC_B': '0'}]]."""
    arms = []
    for chunk in (text or "base:").split(";"):
        if not chunk.strip():
            continue
        name, _, kv = chunk.partition(":")
        env = dict(x.split("=", 1) for x in kv.split(",") if "=" in x)
        arms.append([name.strip(), env])
    return arms


def hl1_tasks(per_family: int = 2) -> list[str]:
    idx = json.loads((Path(HL1_PACK) / "meta" / "index.json").read_text())["tasks"]
    fam = defaultdict(list)
    for tid, t in sorted(idx.items()):
        if t.get("band") in ("bit_harder", "public_level") and int(t["factors"].get("n_goals", 1)) <= 2:
            fam[t["family"]].append(tid)
    return [tid for f in sorted(fam) for tid in fam[f][:per_family]]


def make_jobs(seeds_public: list[int], seeds_standin: list[int], variants: list[str], arms: list,
              tasks: str = "", hl1_per_family: int = 2) -> list[list]:
    from tools.fastener_pack import pack_ids
    standins = list(pack_ids(ROOT / STANDIN_PACK)) + (hl1_tasks(hl1_per_family) if hl1_per_family else [])
    pub = list(PUBLIC_TASKS)
    if tasks:
        want = tasks.split(",")
        standins = [t for t in standins if t in want]
        pub = [t for t in pub if t in want]
    out = []
    for v in variants:
        for t in pub:
            out += [[t, s, v, arms] for s in seeds_public]
        for t in standins:
            out += [[t, s, v, arms] for s in seeds_standin]
    return out


# ------------------------------------------------------------------ Modal fan-out

try:
    import modal  # type: ignore
except ImportError:
    modal = None

if modal is not None:
    ENGINE = Path(os.environ.get("RC_ENGINE", "/home/deploy/team/pack-new-1510/x/reality-check-practice/engine"))
    WEIGHTS = Path(os.environ.get("RC_WEIGHTS_DIR", "/home/deploy/team/weights-det-real-v3/det_real_v3"))
    GPU = os.environ.get("RC_MODAL_GPU", "L40S") or None
    PROCS = int(os.environ.get("RC_MODAL_PROCS", "12"))
    GPUS = int(os.environ.get("RC_MODAL_GPUS", "6"))
    CPU_MAX = int(os.environ.get("RC_MODAL_MAX", "100"))
    APP = os.environ.get("RC_MODAL_APP", "alex-evalprof-attrib")
    IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4", ".cache",
              "**/.cache", "notes"]

    def _image(gpu: bool):
        return (modal.Image.debian_slim(python_version="3.12")
                .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
                .pip_install("torch==2.15.0", "torchvision==0.29.2",
                             index_url=None if gpu else "https://download.pytorch.org/whl/cpu")
                .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                             "scipy==1.18.1", "pyyaml==6.0.4", "ultralytics==8.4.216")
                .env({"RC_ENGINE": "/engine", "RC_WEIGHTS_DIR": "/weights", "RC_STORE": "/tmp/rc",
                      "RC_HL1_PACK": "/hl1", "OMP_NUM_THREADS": "2", "MUJOCO_GL": "egl" if gpu else "osmesa",
                      "PYOPENGL_PLATFORM": "egl" if gpu else "osmesa", "YOLO_OFFLINE": "1"})
                .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
                .add_local_dir(str(WEIGHTS), "/weights", ignore=IGNORE)
                .add_local_dir(HL1_PACK, "/hl1", ignore=IGNORE)
                .add_local_dir(str(ROOT), "/repo", ignore=IGNORE))

    app = modal.App(APP)
    _READY: dict = {}

    def _remote_init(state, packs):
        os.chdir("/repo")
        for p in ("/repo", "/repo/tools", "/repo/submission/teacher"):
            if p not in sys.path:
                sys.path.insert(0, p)
        init_worker(state, packs)

    def _pool_run(job):
        try:
            rows = run_job(job)
        except Exception as exc:  # noqa: BLE001
            rows = [{"task": job[0], "seed": job[1], "variant": job[2], "profile": job[2], "arm": "?",
                     "error": f"worker {exc!r}", "trace": traceback.format_exc()[-1200:], "points": 0.0,
                     "success": False, "steps": 0}]
        for r in rows:
            r["host"] = os.uname().nodename
        return rows

    @app.function(image=_image(True), cpu=float(PROCS + 2), memory=4096 * PROCS, timeout=6 * 3600, gpu=GPU,
                  max_containers=GPUS)
    def cam_batch(jobs: list, packs: list):
        from multiprocessing import get_context
        os.chdir("/repo")
        with get_context("spawn").Pool(PROCS, initializer=_remote_init, initargs=("perception", packs),
                                       maxtasksperchild=8) as pool:
            for rows in pool.imap_unordered(_pool_run, jobs):
                yield rows

    @app.function(image=_image(False), cpu=2.0, memory=4096, timeout=3600, max_containers=CPU_MAX, retries=1)
    def truth_episode(job: list, packs: list) -> list:
        if _READY.get("k") is None:
            _remote_init("truth", packs)
            _READY["k"] = 1
        return _pool_run(job)

    @app.local_entrypoint()
    def main(seeds: str = "2600-2611", standin_seeds: str = "", variants: str = ",".join(VARIANTS),
             arms: str = "base:", tasks: str = "", out: str = "", which: str = "cam,truth", hl1_per_family: int = 2,
             limit: int = 0):
        from eval_fastener import parse_seeds
        sp = parse_seeds(seeds)
        ss = parse_seeds(standin_seeds) if standin_seeds else sp[:4]
        packs = [STANDIN_PACK, "/hl1"]
        local_packs = [STANDIN_PACK, HL1_PACK]
        jobs = make_jobs(sp, ss, variants.split(","), parse_arms(arms), tasks, hl1_per_family)
        # alien clutter pools need the engine's task objects: computed remotely per worker from task ids
        if limit:
            jobs = jobs[:limit]
        tids = sorted({j[0] for j in jobs})
        alien = {}
        if any(v in variants for v in ("clutter_alien", "evalmax")):
            try:                                    # locally (needs the engine on this box); remote fallback
                from tools.fastener_pack import register_pack
                for p_ in local_packs:
                    register_pack(p_)
                alien = alien_clutter(tids)
            except Exception as exc:  # noqa: BLE001
                print(f"[evalprof] local alien pools failed ({exc!r}); computing remotely", flush=True)
                alien = _alien_remote.remote(tids, packs)
        print(f"[evalprof] alien clutter pools for {len(alien)} tasks", flush=True)
        jobs = [j + [alien] for j in jobs]
        base = Path(out or f"/home/deploy/team/results/evalprof_{int(time.time())}")
        base.parent.mkdir(parents=True, exist_ok=True)
        import queue
        import threading
        q: queue.Queue = queue.Queue()
        files, done = {}, {}
        for kind in which.split(","):
            jl = Path(f"{base}_{kind}.jsonl")
            files[kind] = jl
            done[kind] = set()
            if jl.exists():
                for line in jl.read_text().splitlines():
                    r = json.loads(line)
                    if not str(r.get("error", "")).startswith("worker"):
                        done[kind].add((r["task"], int(r["seed"]), r["variant"]))
        threads = []
        print(f"[evalprof] {len(jobs)} jobs x {which}; arms={[a[0] for a in parse_arms(arms)]} engine={ENGINE} "
              f"weights={WEIGHTS} gpu={GPU} x{GPUS} procs={PROCS}", flush=True)
        if "cam" in files:
            todo = [j for j in jobs if (j[0], j[1], j[2]) not in done["cam"]]
            todo.sort(key=lambda j: (j[1], j[0], VARIANTS.index(j[2]) if j[2] in VARIANTS else 99))  # paired early
            chunks = [todo[i::GPUS] for i in range(GPUS)]

            def pump(chunk):
                try:
                    for rows in cam_batch.remote_gen(chunk, packs):
                        q.put(("cam", rows))
                except Exception as exc:  # noqa: BLE001
                    q.put(("cam", exc))
                q.put(("cam", None))
            threads += [threading.Thread(target=pump, args=(c,), daemon=True) for c in chunks if c]
        if "camcpu" in files:
            todo_c = [j for j in jobs if (j[0], j[1], j[2]) not in done["camcpu"]]
            todo_c.sort(key=lambda j: (j[1], j[0], VARIANTS.index(j[2]) if j[2] in VARIANTS else 99))

            def pump_c():
                try:
                    for rows in cam_cpu_episode.map(todo_c, kwargs={"packs": packs}, order_outputs=False,
                                                    return_exceptions=True):
                        q.put(("camcpu", rows))
                except Exception as exc:  # noqa: BLE001
                    q.put(("camcpu", exc))
                q.put(("camcpu", None))
            if todo_c:
                threads.append(threading.Thread(target=pump_c, daemon=True))
        if "probe" in files:
            todo_p = [j for j in jobs if (j[0], j[1], j[2]) not in done["probe"]]

            def pump_p():
                try:
                    for rows in probe_episode.map(todo_p, kwargs={"packs": packs}, order_outputs=False,
                                                  return_exceptions=True):
                        q.put(("probe", rows))
                except Exception as exc:  # noqa: BLE001
                    q.put(("probe", exc))
                q.put(("probe", None))
            if todo_p:
                threads.append(threading.Thread(target=pump_p, daemon=True))
        if "truth" in files:
            todo_t = [j for j in jobs if (j[0], j[1], j[2]) not in done["truth"]]

            def pump_t():
                try:
                    for rows in truth_episode.map(todo_t, kwargs={"packs": packs}, order_outputs=False,
                                                  return_exceptions=True):
                        q.put(("truth", rows))
                except Exception as exc:  # noqa: BLE001
                    q.put(("truth", exc))
                q.put(("truth", None))
            if todo_t:
                threads.append(threading.Thread(target=pump_t, daemon=True))
        for t in threads:
            t.start()
        left, t0, n = len(threads), time.time(), Counter()
        fhs = {k: v.open("a") for k, v in files.items()}
        while left:
            kind, rows = q.get()
            if rows is None:
                left -= 1
                continue
            if isinstance(rows, Exception):
                print(f"[evalprof] {kind} error: {rows!r}", flush=True)
                continue
            for r in rows:
                fhs[kind].write(json.dumps(r, default=str) + "\n")
                n[kind] += 1
                print(f"[evalprof] {kind:5s} {n[kind]:4d} {r['task'][:26]:26s} s{r['seed']} {r['variant']:13s} "
                      f"{r.get('arm', ''):5s} {'OK ' if r.get('success') else 'no '} {float(r.get('points') or 0):6.1f}"
                      f" act {r.get('act_total_s')} {str(r.get('error', ''))[:80]} t={time.time() - t0:.0f}s",
                      flush=True)
            fhs[kind].flush()
        for fh in fhs.values():
            fh.close()
        print(f"[evalprof] DONE {dict(n)} in {time.time() - t0:.0f}s ->", ", ".join(map(str, files.values())),
              flush=True)

    @app.function(image=_image(False), cpu=4.0, memory=6144, timeout=3600, max_containers=CPU_MAX, retries=1)
    def probe_episode(job: list, packs: list) -> list:
        if _READY.get("p") is None:
            os.environ["OMP_NUM_THREADS"] = "4"
            _remote_init("perception", packs)
            _W["probe"] = True
            _READY["p"] = 1
        return _pool_run(job)

    @app.function(image=_image(False), cpu=4.0, memory=6144, timeout=3600, max_containers=CPU_MAX, retries=1)
    def cam_cpu_episode(job: list, packs: list) -> list:
        """Camera path on CPU (OSMesa rendering, CPU detector) for when the workspace has no GPU to spare."""
        if _READY.get("c") is None:
            os.environ["OMP_NUM_THREADS"] = "4"
            _remote_init("perception", packs)
            _READY["c"] = 1
        return _pool_run(job)

    @app.function(image=_image(False), cpu=2.0, memory=4096, timeout=900)
    def _alien_remote(tids: list, packs: list) -> dict:
        _remote_init("truth", packs)
        return alien_clutter(tids)


# ------------------------------------------------------------------ report


def _load(paths) -> list[dict]:
    rows = {}
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[(r["task"], int(r["seed"]), r["variant"], r.get("arm", "base"))] = r
    return list(rows.values())


def _ci(v: list[float]) -> str:
    import statistics as st
    if not v:
        return "-"
    m = st.mean(v)
    if len(v) < 2:
        return f"{m:.1f}"
    h = 1.96 * st.stdev(v) / math.sqrt(len(v))
    return f"{m:.1f} [{m - h:.1f}, {m + h:.1f}]"


def _pq(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def report(cam_paths, truth_paths, arm: str = "base") -> str:
    cam = [r for r in _load(cam_paths) if r.get("arm", "base") == arm]
    tru = {(r["task"], int(r["seed"]), r["variant"]): r for r in _load(truth_paths) if r.get("arm", "base") == arm} \
        if truth_paths else {}
    pub = {(r["task"], int(r["seed"])): r for r in cam if r["variant"] == "public"}
    L = []
    L.append("| variant | n | cam pts | truth pts | cam - truth | cam vs public (paired) | success cam/truth | stops | "
             "fixture err xy p50/p90/max mm | yaw err p90/max | wrist-fixture | calib ground mm p50/p90 (nominal) | "
             "calib at bound | missed parts / ep | dedup / ep (2 true parts < 4 cm) |")
    L.append("|---|" + "---|" * 14)
    order = [v for v in VARIANTS if any(r["variant"] == v for r in cam)]
    for v in order:
        rr = [r for r in cam if r["variant"] == v and not str(r.get("error", "")).startswith("worker")]
        if not rr:
            continue
        pts = [float(r.get("points") or 0) for r in rr]
        tp = [float(tru[(r["task"], int(r["seed"]), v)].get("points") or 0) for r in rr
              if (r["task"], int(r["seed"]), v) in tru]
        diff = [float(r.get("points") or 0) - float(tru[(r["task"], int(r["seed"]), v)].get("points") or 0)
                for r in rr if (r["task"], int(r["seed"]), v) in tru]
        dpub = [float(r.get("points") or 0) - float(pub[(r["task"], int(r["seed"]))].get("points") or 0)
                for r in rr if (r["task"], int(r["seed"])) in pub]
        sc = sum(1 for r in rr if r.get("success"))
        st_ = sum(1 for r in rr if tru.get((r["task"], int(r["seed"]), v), {}).get("success"))
        stops = sum(1 for r in rr if r.get("end_reason") == "protective_stop")
        fx = [((r.get("atlas") or {}).get("step0") or {}).get("fixture") or {} for r in rr]
        fxy = [f.get("xy", 0.0) for f in fx if f]
        fyaw = [abs(f.get("yaw_deg", 0.0)) for f in fx if f]
        ev = [r.get("evalprof") or {} for r in rr]
        wrist = sum(1 for e in ev if (e.get("fixture_path") or {}).get("src") == "wrist")
        g, gn, bound = [], [], 0
        for e in ev:
            for c in (e.get("calib") or {}).values():
                if c.get("ground_mm", -1) >= 0:
                    g.append(c["ground_mm"])
                    gn.append(c["ground_nominal_mm"])
                bound += bool(c.get("at_bound"))
        miss = sum(sum(1 for p in ((r.get("atlas") or {}).get("step0") or {}).get("parts", []) if p.get("missed"))
                   for r in rr)
        ded = [d for e in ev for d in (e.get("dedup") or [])]
        ded2 = sum(1 for d in ded if (d.get("second_true_mm") or 999) < 40)
        L.append(f"| {v} | {len(rr)} | {_ci(pts)} | {_ci(tp)} | {_ci(diff)} | {_ci(dpub) if v != 'public' else '-'} | "
                 f"{sc}/{st_} | {stops} | {_pq(fxy, .5):.1f}/{_pq(fxy, .9):.1f}/{max(fxy or [0]):.1f} | "
                 f"{_pq(fyaw, .9):.1f}/{max(fyaw or [0]):.1f} | {wrist}/{len(rr)} | "
                 f"{_pq(g, .5):.1f}/{_pq(g, .9):.1f} ({_pq(gn, .5):.1f}/{_pq(gn, .9):.1f}) | {bound} | "
                 f"{miss / len(rr):.2f} | {len(ded) / len(rr):.2f} ({ded2}) |")
    # split public tasks vs stand-ins
    L.append("\n| variant | public tasks cam (n) | public tasks truth | stand-ins cam (n) | stand-ins truth |")
    L.append("|---|---|---|---|---|")
    for v in order:
        rr = [r for r in cam if r["variant"] == v]
        a = [r for r in rr if r["task"] in PUBLIC_TASKS]
        b = [r for r in rr if r["task"] not in PUBLIC_TASKS]

        def t_(xs):
            return [float(tru[(r["task"], int(r["seed"]), v)].get("points") or 0) for r in xs
                    if (r["task"], int(r["seed"]), v) in tru]
        L.append(f"| {v} | {_ci([float(r.get('points') or 0) for r in a])} ({len(a)}) | {_ci(t_(a))} | "
                 f"{_ci([float(r.get('points') or 0) for r in b])} ({len(b)}) | {_ci(t_(b))} |")
    return "\n".join(L)


def report_ab(cam_paths, base: str = "base", arms: list[str] | None = None) -> str:
    rows = _load(cam_paths)
    by = {(r["task"], int(r["seed"]), r["variant"], r.get("arm")): r for r in rows}
    arms = arms or sorted({r.get("arm") for r in rows} - {base})
    L = ["| variant | arm | n pairs | base pts | arm pts | delta (paired) | success base/arm | stops base/arm | "
         "act total p95/max s (base) | act total p95/max s (arm) | act call max s base/arm | errors |",
         "|---|" + "---|" * 11]
    for v in VARIANTS:
        for a in arms:
            pairs = [(by[k], by[(k[0], k[1], k[2], a)]) for k in by if k[2] == v and k[3] == base
                     and (k[0], k[1], k[2], a) in by]
            if not pairs:
                continue
            bp = [float(x.get("points") or 0) for x, _ in pairs]
            ap = [float(y.get("points") or 0) for _, y in pairs]
            bt = [float(x.get("act_total_s") or 0) for x, _ in pairs]
            at = [float(y.get("act_total_s") or 0) for _, y in pairs]
            L.append(f"| {v} | {a} | {len(pairs)} | {_ci(bp)} | {_ci(ap)} | {_ci([y - x for x, y in zip(bp, ap)])} | "
                     f"{sum(bool(x.get('success')) for x, _ in pairs)}/{sum(bool(y.get('success')) for _, y in pairs)} | "
                     f"{sum(x.get('end_reason') == 'protective_stop' for x, _ in pairs)}/"
                     f"{sum(y.get('end_reason') == 'protective_stop' for _, y in pairs)} | "
                     f"{_pq(bt, .95):.1f}/{max(bt):.1f} | {_pq(at, .95):.1f}/{max(at):.1f} | "
                     f"{max(float(x.get('act_max_s') or 0) for x, _ in pairs):.2f}/"
                     f"{max(float(y.get('act_max_s') or 0) for _, y in pairs):.2f} | "
                     f"{sum(1 for x, y in pairs if x.get('error') or y.get('error'))} |")
    return "\n".join(L)


def _cli() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--state", default="perception", choices=["perception", "truth"])
    r.add_argument("--tasks", default="bolt_to_tray")
    r.add_argument("--seeds", default="2600")
    r.add_argument("--variants", default="public,fixture")
    r.add_argument("--arms", default="base:")
    r.add_argument("--out", required=True)
    p = sub.add_parser("report")
    p.add_argument("--cam", nargs="+", required=True)
    p.add_argument("--truth", nargs="*", default=[])
    p.add_argument("--ab", action="store_true")
    a = ap.parse_args()
    if a.cmd == "report":
        print(report_ab(a.cam) if a.ab else report(a.cam, a.truth))
        return
    from eval_fastener import parse_seeds
    sd = parse_seeds(a.seeds)
    packs = [STANDIN_PACK, HL1_PACK]
    init_worker(a.state, packs)
    jobs = make_jobs(sd, sd, a.variants.split(","), parse_arms(a.arms), a.tasks)
    alien = alien_clutter(sorted({j[0] for j in jobs}))
    with open(a.out, "a") as fh:
        for j in jobs:
            for row in run_job(j + [alien]):
                fh.write(json.dumps(row, default=str) + "\n")
                print(row["task"], row["seed"], row["variant"], row.get("arm"), row.get("points"), row.get("error", ""),
                      json.dumps(row.get("evalprof", {}), default=str)[:600], flush=True)


if __name__ == "__main__":
    _cli()
