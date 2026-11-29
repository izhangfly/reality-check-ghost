"""Paired same-container A/B for the eval-profile bolt forms (copied from wform_ab.py; bolt truth log instead of the
washer log: step-0 fixture / table plane, every grasp aim vs truth, every insert seat / in-hand error vs truth)

Original: paired same-container A/B of the statehead flag on the judged-like package path (camera, --state perception).

Every plan item runs all arms back to back in ONE process (order rotated by seed), so arms share the container,
GPU and engine build. Arms are env settings, e.g. base (RC_STATEHEAD=0), sh (RC_STATEHEAD=1), shk (+ RC_STATEHEAD_KIT=1).
The harness is tools/eval_teacher_submission.py with tools/eval_timing.py (#120: RC_TIME_SCALE guards, engine pin,
profile_played per row). The task profile is set on the task before run_one and read back (profile_played).

Plan rows: [task, seed, profile, pack, extra-dict]. /weights = the detector weights dir with perception/statehead.ts.

    MODAL_PROFILE=naturefiaqueduct RC_ENGINE=<b19c5a6>/engine RC_WEIGHTS_DIR=<det_alex_v1 + statehead> \
        RC_MODAL_GPU=L40S modal run tools/statehead_ab.py --plan plan.json --arms "base=;sh=RC_STATEHEAD=1" --out ab.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ["RC_ENGINE"])
WEIGHTS = Path(os.environ["RC_WEIGHTS_DIR"])
GPU = os.environ.get("RC_MODAL_GPU", "L40S") or None
PROCS = int(os.environ.get("RC_MODAL_PROCS", "12"))
GPUS = int(os.environ.get("RC_MODAL_GPUS", "4"))
IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4"]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.15.0", "torchvision==0.29.2", index_url=None if GPU else "https://download.pytorch.org/whl/cpu")
    .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                 "scipy==1.18.1", "pyyaml==6.0.4", "ultralytics==8.4.216")
    .env({"RC_ENGINE": "/engine", "RC_WEIGHTS_DIR": "/weights", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "2",
          "MUJOCO_GL": "egl" if GPU else "osmesa", "PYOPENGL_PLATFORM": "egl" if GPU else "osmesa",
          "YOLO_OFFLINE": "1", "RC_TIME_SCALE": os.environ.get("RC_TIME_SCALE", "5"),
          "RC_ENGINE_PUBLISHED_FROM": (ENGINE.parent / "PUBLISHED_FROM").read_text().strip()
          if (ENGINE.parent / "PUBLISHED_FROM").exists() else ""})
    .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
    .add_local_dir(str(WEIGHTS), "/weights", ignore=IGNORE)
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)
app = modal.App(os.environ.get("RC_AB_APP", "alex-evfactor"), image=image)
_READY: dict = {}
ARM_KEYS = ("RC_STATEHEAD", "RC_STATEHEAD_KIT", "RC_STATEHEAD_CLS_MIN", "RC_STATEHEAD_KIT_MIN", "RC_EVB_A", "RC_EVB_B", "RC_EVB_C")


def parse_arms(text: str) -> list[tuple[str, dict]]:
    out = []
    for part in text.split(";"):
        if not part.strip():
            continue
        name, _, kv = part.partition("=")
        env = {}
        for x in kv.split(","):
            if x.strip():
                k, _, v = x.partition("=")
                env[k.strip()] = v.strip()
        out.append((name.strip(), env))
    return out


def _install_truth_log() -> None:
    """Eval only: after every full perception look, match each estimated part to the nearest true part of the same
    shape (within 6 cm) and log (step, true class, est class, true kit, est kit, xy err mm, axis err deg)."""
    import ghost.perception as GP
    if getattr(GP.Estimator, "_sh_full", None) is not None:
        return
    GP.Estimator._sh_full = GP.Estimator._full

    def _full(self, obs, step, first):
        GP.Estimator._sh_full(self, obs, step, first)
        if first:
            try:
                _calib_probe(self)
            except Exception as exc:  # noqa: BLE001
                _READY["cal"] = {"err": repr(exc)[:160]}
        if first:
            try:
                import numpy as np
                fi = self.fixture_info or {}
                tr = _truth_state(step)
                _READY["tz"] = float(tr.table_z)
                L0 = _READY.setdefault("blog", [])
                L0.append({"ev": "fix_step0", "step": step, **_fix_err(self.state.fixture, tr.fixture),
                           "fix_conf": round(float(fi.get("fixture_confidence", -1)), 3),
                           "true_fix": [round(tr.fixture.x, 3), round(tr.fixture.y, 3),
                                        round(float(np.degrees(tr.fixture.yaw)), 1)],
                           "seat_xy_mm": {k: round(1000 * float(np.linalg.norm(np.asarray(v.xy) - np.asarray(tr.seats[k].xy))), 1)
                                          for k, v in self.state.seats.items() if k in tr.seats}})
            except Exception as exc:  # noqa: BLE001
                _READY.setdefault("blog", []).append({"ev": "fix_step0_err", "err": repr(exc)[:160]})
        try:
            import math
            import numpy as np
            from rc.oracle.fastener_state import TruthSource
            cell = _READY.get("cell")
            tr = TruthSource(cell).observe(step).parts
            held = self.held
            for name, p in self.state.parts.items():
                if name == held:
                    continue
                best, bd = None, 0.06
                for tn, t in tr.items():
                    if t.shape != p.shape:
                        continue
                    d = float(np.linalg.norm(np.asarray(t.pos[:2]) - np.asarray(p.pos[:2])))
                    if d < bd:
                        best, bd = t, d
                if best is None:
                    _READY["plog"].append([step, p.shape, "-", p.cls(), "-", p.kit_id, None, None])
                    continue
                a, b = best.axis, p.axis
                ang = math.degrees(math.acos(min(1.0, abs(float(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))))))
                _READY["plog"].append([step, p.shape, best.cls(), p.cls(), best.kit_id, p.kit_id, round(1000 * bd, 1),
                                       round(ang, 1), round(1000 * float(np.asarray(p.pos)[2] - np.asarray(best.pos)[2]), 1)])
        except Exception as exc:  # noqa: BLE001
            _READY["plog"].append(["err", repr(exc)[:120]])
    GP.Estimator._full = _full


def _install_selfcal_log() -> None:
    """Record the RC_SELFCAL_PNP report of each look (every loaded copy of the selfcal module)."""
    pdir = "/repo/submission/teacher/ghost/perception" if os.path.isdir("/repo") else \
        str(Path(__file__).resolve().parents[1] / "submission/teacher/ghost/perception")
    if pdir not in sys.path:
        sys.path.insert(0, pdir)
    import vlm_local.classical.selfcal  # noqa: F401
    for mname, mod in list(sys.modules.items()):
        if not mname.endswith("classical.selfcal") or getattr(mod, "_fx_hooked", False):
            continue
        mod._fx_hooked = True
        orig = getattr(mod, "refine_side_cameras_pnp", None)
        if orig is None:
            continue

        def wrapped(*a, _o=orig, **k):
            rep = _o(*a, **k)
            L = _READY.setdefault("selfcal", [])
            if len(L) < 4:
                L.append(rep)
            return rep
        mod.refine_side_cameras_pnp = wrapped


def _calib_probe(est) -> None:
    """Step-0 tripod self-calibration vs the engine's true camera offset (eval only): position error (mm) and
    rotation error (deg) of the calibrated pose, plus the calibrated and true offsets themselves."""
    import math
    import numpy as np
    from ghost.perception.vlm_local.classical import cell as C
    env = _READY["cell"].env
    ep = env.episode
    out = {}
    for name, (pos, mat) in (getattr(est, "cams0", None) or {}).items():
        if pos is None or name not in ep.camera_offset:
            continue
        npos, nmat = C.side_camera_pose(name)
        dpos_est = np.asarray(pos, float) - npos
        R_est = nmat.T @ np.asarray(mat, float)
        tdp, tdr = ep.camera_offset[name]
        th = float(np.linalg.norm(tdr))
        if th > 1e-9:
            k = np.asarray(tdr, float) / th
            K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            R_true = np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K
        else:
            R_true = np.eye(3)
        E = R_true.T @ R_est
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(E)) - 1) / 2))))
        est_ang = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R_est)) - 1) / 2))))
        out[name] = {"pos_err_mm": round(1000 * float(np.linalg.norm(dpos_est - np.asarray(tdp))), 1),
                     "rot_err_deg": round(ang, 2), "est_dpos_mm": [round(1000 * float(x), 1) for x in dpos_est],
                     "true_dpos_mm": [round(1000 * float(x), 1) for x in tdp], "est_rot_deg": round(est_ang, 2),
                     "true_rot_deg": round(math.degrees(th), 2)}
    _READY["cal"] = out


def _wtruth(cell, kit_id, near):
    import numpy as np
    env = cell.env
    c = [(n, env.part_pose(n)) for n in env.part_body if env._parts[n].part.part_id == kit_id]
    if not c:
        return None, None, None
    n, (tp, tR) = min(c, key=lambda t: float(np.linalg.norm(np.asarray(t[1][0])[:2] - np.asarray(near)[:2])))
    return n, np.asarray(tp, float), np.asarray(tR, float)


def _truth_state(step):
    from rc.oracle.fastener_state import TruthSource
    return TruthSource(_READY["cell"]).observe(step)


def _fix_err(est_fix, tru_fix):
    import math
    return {"fix_xy_mm": round(1000 * math.hypot(est_fix.x - tru_fix.x, est_fix.y - tru_fix.y), 1),
            "fix_dx_mm": round(1000 * (est_fix.x - tru_fix.x), 1), "fix_dy_mm": round(1000 * (est_fix.y - tru_fix.y), 1),
            "fix_yaw_deg": round(math.degrees((est_fix.yaw - tru_fix.yaw + math.pi) % (2 * math.pi) - math.pi), 2)}


def _part_err(p_est, R_est, kit_id):
    import math
    import numpy as np
    tn, tp, tR = _wtruth(_READY["cell"], kit_id, p_est)
    if tn is None:
        return {"no_truth": True}
    tp = tp + np.array([0.0, 0.0, _READY.get("tz", 0.0)])    # world -> the teacher's frame (table top at table_z)
    d = np.asarray(p_est, float) - tp
    out = {"xy_mm": round(1000 * float(np.linalg.norm(d[:2])), 1), "z_mm": round(1000 * float(d[2]), 1),
           "true_axis_z": round(float(tR[2, 0]), 2)}
    out["along_mm"] = round(1000 * float(d @ tR[:, 0]), 1)
    ax = tR[:, 0].copy(); ax[2] = 0
    if float(np.linalg.norm(ax)) > 0.3:                      # lying-ish: error across the shank (what a miss needs)
        ax /= np.linalg.norm(ax)
        out["across_mm"] = round(1000 * float(d[0] * -ax[1] + d[1] * ax[0]), 1)
    out["axis_deg"] = round(math.degrees(math.acos(min(1.0, abs(float(np.asarray(R_est)[:, 0] @ tR[:, 0]))))), 1)
    return out


def _install_bolt_log() -> None:
    """Eval only: truth at the bolt-form decision points. step-0 fixture (x, y, yaw) and table-plane estimate vs truth
    plus the fixture fit confidence; every grasp (the estimate the descent was aimed at vs truth, the reading after
    the close); every place_hole entry (seat estimate vs truth, held bolt in-hand pose vs truth); every pocket place."""
    import numpy as np
    import ghost.fastener_teacher as ft
    T = ft.Teacher
    if getattr(T, "_evb_hooked", False):
        return
    T._evb_hooked = True
    L = lambda: _READY.setdefault("blog", [])  # noqa: E731

    o_grasp = T._grasp_at

    def _grasp_at(self, name, ps, Rs, width, approach, hover=None, track=None):
        d = {"ev": "grasp", "step": self.step, "part": name}
        L().append(d)                 # at entry: the episode can end inside the generator (the dict fills in later)
        try:
            p = self.s.parts[name]
            d.update(kit=p.kit_id, shape=p.shape, cls=p.cls(), conf=round(float(p.confidence), 2))
            if not _READY.get("fix0"):
                tr = _truth_state(self.step)
                _READY["tz"] = float(tr.table_z)
                _READY["fix0"] = {"ev": "fix0", "step": self.step, **_fix_err(self.s.fixture, tr.fixture),
                                  "table_z_mm": round(1000 * (float(self.s.table_z) - float(tr.table_z)), 1)}
                L().append(_READY["fix0"])
            pe, Re = self.pose(name)
            d["approach"] = _part_err(pe, Re, p.kit_id)
        except Exception as exc:  # noqa: BLE001
            d["err"] = repr(exc)[:160]
        ge0 = getattr(self, "_grasp_est", None)           # no reset: the teacher reads it after a miss
        yield from o_grasp(self, name, ps, Rs, width, approach, hover, track)
        try:
            ge = getattr(self, "_grasp_est", None)
            if ge is not None and ge is not ge0 and ge[0] == name:
                d["descend"] = _part_err(ge[1], ge[2], self.s.parts[name].kit_id)
            d["kind"] = getattr(self, "grasp_kind", "")
            d["reading"] = round(float(self._reading()), 3)
            d["exp"] = round(float(self.expected_reading(self.s.parts[name].kit_id,
                                                         "head" if d["kind"] == "head" else "shank")), 3)
            d["gap_mm"] = round(1000 * float(self.r.gap()), 1)
            d["end_step"] = self.step
        except Exception as exc:  # noqa: BLE001
            d["err2"] = repr(exc)[:160]
    T._grasp_at = _grasp_at

    o_hole = T.place_hole

    def place_hole(self, name, seat, on=""):
        d = {"ev": "hole", "step": self.step, "part": name, "on": on}
        L().append(d)
        try:
            cell = _READY["cell"]
            sid = getattr(seat, "seat_id", None)
            ts = cell.env.seats.get(sid) if sid else None
            d["seat"] = sid
            if ts is not None:
                e = np.asarray(seat.xy, float) - np.asarray(ts.xy, float)
                d["seat_err_mm"] = [round(1000 * float(x), 1) for x in e]
                d["seat_xy_mm"] = round(1000 * float(np.linalg.norm(e)), 1)
            tr = _truth_state(self.step)
            d.update(_fix_err(self.s.fixture, tr.fixture))
            d["corr_mm"] = [round(1000 * float(x), 1) for x in np.asarray(getattr(self, "_xy_corr", np.zeros(3)))[:2]]
            if name in self.s.parts:
                pe, Re = self.pose(name)
                d["held"] = _part_err(pe, Re, self.s.parts[name].kit_id)
        except Exception as exc:  # noqa: BLE001
            d["err"] = repr(exc)[:160]
        yield from o_hole(self, name, seat, on)
        try:
            cell = _READY["cell"]
            if name in self.s.parts and d.get("seat") in cell.env.seats:
                tn, tp, tR = _wtruth(cell, self.s.parts[name].kit_id, cell.env.seats[d["seat"]].xy)
                d["after_off_mm"] = round(1000 * float(np.linalg.norm(tp[:2] - np.asarray(cell.env.seats[d["seat"]].xy))), 1)
                d["after_tilt_deg"] = round(float(np.degrees(np.arccos(min(1.0, abs(float(tR[2, 0])))))), 1)
            d["end_step"] = self.step
        except Exception as exc:  # noqa: BLE001
            d["err2"] = repr(exc)[:160]
    T.place_hole = place_hole

    o_pocket = T.place_pocket

    def place_pocket(self, name, seat):
        d = {"ev": "pocket", "step": self.step, "part": name}
        L().append(d)
        try:
            cell = _READY["cell"]
            sid = getattr(seat, "seat_id", None)
            ts = cell.env.seats.get(sid) if sid else None
            d["seat"] = sid
            if ts is not None:
                e = np.asarray(seat.xy, float) - np.asarray(ts.xy, float)
                d["seat_xy_mm"] = round(1000 * float(np.linalg.norm(e)), 1)
            tr = _truth_state(self.step)
            d.update(_fix_err(self.s.fixture, tr.fixture))
        except Exception as exc:  # noqa: BLE001
            d["err"] = repr(exc)[:160]
        yield from o_pocket(self, name, seat)
        d["end_step"] = self.step
    T.place_pocket = place_pocket


FACTORS: dict = {}          # arm name -> profile JSON doc (filled from --factors)
KITS_NUT = ["nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30", "nut_m36"]
KITS_WASHER = ["washer_m12", "washer_m16", "washer_m20", "washer_m33"]


def _extras(env) -> list:
    """Extra clutter for the clutter factor: kit nuts/washers of a SHAPE no task part has (so no instruction gets
    ambiguous), sizes not in the task, enough to fill 4 clutter slots."""
    task = env.task
    shapes = {tp.part.shape for tp in task.parts}
    used = {tp.part.part_id for tp in task.parts} | {tp.part.part_id for tp in task.clutter}
    cand = ([k for k in KITS_WASHER if k not in used] if "washer" not in shapes else []) + \
           ([k for k in KITS_NUT if k not in used] if "nut" not in shapes else [])
    n = max(0, 4 - len(task.clutter))
    # alternate washer / nut so both shapes appear
    w = [c for c in cand if c.startswith("washer")]
    u = [c for c in cand if c.startswith("nut")]
    out = []
    while len(out) < n and (w or u):
        for L in (w, u):
            if L and len(out) < n:
                out.append(L.pop(len(L) // 2))
    return [{"part": k} for k in out]


def _patch_variation() -> None:
    from rc_engine.tasks import variation as V
    if getattr(V, "_fx_patched", False):
        return
    V._fx_patched = True
    o_draw, o_stream = V.draw_fixture, V.stream

    def draw_fixture(ep, profile, shapes, clear_of, tries=60):
        if os.environ.get("FX_EDGE") != "1":
            return o_draw(ep, profile, shapes, clear_of, tries)
        import math as _m
        import numpy as _np
        if not profile.fixture_xy_m and not profile.fixture_yaw_deg:
            return
        rng = o_stream(ep.seed, "fixture")
        mode = os.environ.get("FX_EDGE_AXES", "xyyaw")
        for _ in range(tries):
            u = rng.uniform(-1.0, 1.0, 3)
            e = _np.sign(u) * (0.8 + 0.2 * _np.abs(u))          # |e| in [0.8, 1]: the corners / the yaw ends
            dx = profile.fixture_xy_m * (e[0] if "xy" in mode else u[0])
            dy = profile.fixture_xy_m * (e[1] if "xy" in mode else u[1])
            yw = profile.fixture_yaw_deg * (e[2] if "yaw" in mode else u[2])
            pose = V.FixturePose(V.FIXTURE_ORIGIN[0] + float(dx), V.FIXTURE_ORIGIN[1] + float(dy),
                                 V.NOMINAL_YAW + _m.radians(float(yw)))
            if clear_of(pose, shapes):
                ep.fixture = pose
                return

    class _Force:
        def __init__(self, g):
            self.g, self.first = g, True

        def integers(self, lo, hi=None, *a, **k):
            if self.first and hi is not None:
                self.first = False
                return int(hi) - 1
            return self.g.integers(lo, hi, *a, **k)

        def __getattr__(self, name):
            return getattr(self.g, name)

    def stream(seed, name):
        g = o_stream(seed, name)
        return _Force(g) if name == "clutter" and os.environ.get("FX_CLUTTER_FORCE") == "1" else g
    V.draw_fixture, V.stream = draw_fixture, stream


def _episode(task: str, seed: int, arm: str, pack: str) -> dict:
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools", "/repo/submission/teacher"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import eval_teacher_submission as m
    if _READY.get("pack") != pack:
        m._init("perception", pack, True, "official", True, "")
        _READY["pack"] = pack
    from rc_engine.tasks import variation as V
    _patch_variation()
    cell = m._W["cell"]
    m._W["profile"] = None
    doc = FACTORS[arm]
    prof = "public" if doc.get("profile") == "public" else "eval"
    # the env is built once per task with the extra clutter bodies (parked on the shelf unless drawn)
    if task not in cell._envs:
        V._EVAL = None
        env0 = cell._get(task)
        ex = _extras(env0)
        V._EVAL = V.Profile.from_json({**FACTORS["_base_eval"], "clutter_parts": {task: ex}} if ex else FACTORS["_base_eval"])
        old = cell._envs.pop(task, None)
        if old is cell.env:
            cell.env = None
        try:
            old.close()
        except Exception:  # noqa: BLE001
            pass
        env = cell._get(task)
        env._fx_full = tuple(env.clutter_pool)
        env._fx_extras = [x["part"] for x in ex]
    env = cell._get(task)
    use_extra = bool(doc.get("_extras"))
    env.clutter_pool = env._fx_full if use_extra else tuple(env.task.clutter)
    if prof == "eval":
        V._EVAL = V.Profile.from_json({k: v for k, v in doc.items() if not k.startswith("_")})
    for key in FACTORS.get("_env_keys", []):
        os.environ.pop(key, None)
    os.environ.update({k: str(v) for k, v in (doc.get("_env") or {}).items()})
    os.environ["FX_EDGE"] = "1" if doc.get("_edge") else "0"
    os.environ["FX_EDGE_AXES"] = str(doc.get("_edge", "xyyaw"))
    os.environ["FX_CLUTTER_FORCE"] = "1" if doc.get("_force_clutter") else "0"
    env._goal_episode = None             # the goal picture is keyed by (seed, profile): re-capture per arm
    env.profile = prof
    _READY["cell"] = cell
    _READY["plog"] = []
    _READY["blog"] = []
    _READY["fix0"] = None
    _READY["cal"] = None
    _READY["selfcal"] = []
    _READY["tz"] = 0.0
    try:
        _install_selfcal_log()
    except Exception as exc:  # noqa: BLE001
        _READY["selfcal"] = [{"install_err": repr(exc)[:160]}]
    try:
        _install_bolt_log()
    except Exception as exc:  # noqa: BLE001
        _READY["blog"].append({"ev": "install_err", "err": repr(exc)[:160]})
    try:
        _install_truth_log()
    except Exception as exc:  # noqa: BLE001
        _READY["plog"].append(["install_err", repr(exc)[:120]])
    t0 = time.time()
    try:
        r = m.run_one((task, int(seed), False))
    except Exception as exc:  # noqa: BLE001
        r = {"task": task, "seed": seed, "error": repr(exc), "points": 0.0, "success": False, "steps": 0}
    try:
        ep = getattr(env, "episode", None) or getattr(env, "_episode", None)
        sc = {}
        f = None
        for attr in ("ep", "_ep", "episode", "_episode", "current_episode"):
            ep = getattr(env, attr, None)
            if ep is not None and hasattr(ep, "fixture"):
                break
        if ep is not None and hasattr(ep, "fixture"):
            f = ep.fixture
            sc = {"fx": round(float(f.x), 4), "fy": round(float(f.y), 4),
                  "fyaw_deg": round(float(__import__("math").degrees(f.yaw)), 1),
                  "n_clutter": len(ep.clutter_pose), "clutter": sorted(ep.clutter_pose),
                  "cam": {k: [round(float(x), 4) for x in v[0]] + [round(float(x), 2) for x in v[1]]
                          for k, v in ep.camera_offset.items()},
                  "room": ep.room, "instruction": ep.instruction}
        r["scene"] = sc
    except Exception as exc:  # noqa: BLE001
        r["scene"] = {"err": repr(exc)[:120]}
    r["calib"] = _READY.get("cal")
    r["selfcal"] = _READY.get("selfcal")
    r["plog"] = _READY.get("plog", [])[:300]
    r["blog"] = _READY.get("blog", [])[:120]
    r.pop("phases", None)
    r["factor"] = arm
    r["pack_dir"] = pack
    r["wall_s"] = round(time.time() - t0, 1)
    return r


def _run_item(item):
    task, seed, pack, extra, arms, factors = item
    FACTORS.update(factors)
    arms = list((extra or {}).get("arms") or arms)
    out = []
    k = int(seed) % len(arms)
    for name in arms[k:] + arms[:k]:
        r = _episode(task, seed, name, pack)
        r["arm"] = name
        r.update(extra or {})
        out.append(r)
    return out


@app.function(cpu=float(PROCS + 2), memory=4096 * PROCS, timeout=6 * 3600, gpu=GPU, max_containers=GPUS)
def batch(items: list):
    from multiprocessing import get_context
    sys.path.insert(0, "/repo/tools")
    import eval_fast as ef
    for k in ef.DETERMINISTIC_KEYS:
        os.environ.pop(k, None)
    os.environ.update(ef.deterministic_env())
    with get_context("spawn").Pool(PROCS, maxtasksperchild=4) as pool:
        for rows in pool.imap_unordered(_run_item, items):
            yield rows


@app.local_entrypoint()
def main(plan: str, factors: str, arms: str = "", out: str = "", skip: str = ""):
    import random
    F = json.loads(Path(factors).read_text())
    A = [a for a in (arms.split(",") if arms else [k for k in F if not k.startswith("_")])]
    P = json.loads(Path(plan).read_text())
    items = [(x[0], int(x[1]), x[2], x[3] if len(x) > 3 else {}, A, F) for x in P]
    rows = []
    if skip and Path(skip).exists():
        rows = json.loads(Path(skip).read_text())["episodes"]
        done = {(r["task"], int(r["seed"]), r.get("rep", 0)) for r in rows}
        items = [it for it in items if (it[0], it[1], (it[3] or {}).get("rep", 0)) not in done]
    random.Random(0).shuffle(items)
    n = max(1, min(GPUS, len(items)))
    chunks = [items[i::n] for i in range(n)]
    path = Path(out or f"/tmp/evfactor_{int(time.time())}.json")
    print(f"[fx] {len(items)} items x {len(A)} arms ({A}), {n} containers, engine {ENGINE}, weights {WEIGHTS}",
          flush=True)
    t0 = time.time()
    _collect(_iter_batches(batch, chunks), rows, path, t0, len(items))
    path.write_text(json.dumps({"episodes": rows, "args": {"plan": plan, "arms": A, "engine": str(ENGINE),
                                                           "weights": str(WEIGHTS)}}, default=str))
    print(f"[fx] wrote {path} in {time.time() - t0:.0f}s")


def _iter_batches(fn, chunks):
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


def _collect(gen_rows, rows, path, t0, total):
    for group in gen_rows:
        if isinstance(group, Exception):
            print(f"[fx] container error {group!r}", flush=True)
            continue
        for r in group:
            rows.append(r)
        r0 = group[0]
        pts = " ".join(f"{r['arm']}={r.get('points', 0):.0f}" for r in group)
        errs = [r.get('error', '')[:60] for r in group if r.get('error')]
        print(f"[fx] {len(rows) // max(1, len(group))}/{total} {r0['task'][:30]:30s} s{r0['seed']} {pts} {errs}",
              flush=True)
        if len(rows) % 60 < len(group):
            path.write_text(json.dumps({"episodes": rows}, default=str))
