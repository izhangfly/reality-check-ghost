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
app = modal.App(os.environ.get("RC_AB_APP", "alex-evbolt-ab"), image=image)
_READY: dict = {}
ARM_KEYS = ("RC_STATEHEAD", "RC_STATEHEAD_KIT", "RC_STATEHEAD_CLS_MIN", "RC_STATEHEAD_KIT_MIN", "RC_LYING_REST", "RC_MATCH_GUARD", "RC_EVB_C")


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
    import numpy as np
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
                import numpy as np
                fi = self.fixture_info or {}
                tr = _truth_state(step)
                _READY["tz"] = float(tr.table_z)
                L0 = _READY.setdefault("blog", [])
                to = getattr(self, "tripod_off", None) or (None, None)
                L0.append({"ev": "fix_step0", "step": step, **_fix_err(self.state.fixture, tr.fixture),
                           "tripod_off_mm": round(1000 * to[0], 1) if to[0] is not None else None,
                           "tripod_off_deg": round(to[1], 2) if to[1] is not None else None,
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
                                       round(ang, 1)])
        except Exception as exc:  # noqa: BLE001
            _READY["plog"].append(["err", repr(exc)[:120]])
    GP.Estimator._full = _full

    GP.Estimator._evb_relook = GP.Estimator._wrist_relook

    def _wrist_relook(self, obs, step, name):
        self.relook_along = None
        cur = self.state.parts.get(name) if self.state is not None else None
        before = None if cur is None else (cur.pos.copy(), cur.R.copy(), cur.kit_id, cur.shape, cur.cls())
        ok = GP.Estimator._evb_relook(self, obs, step, name)
        try:
            ra = getattr(self, "relook_along", None)
            if before is not None and before[3] == "bolt":
                d = {"ev": "relook", "step": step, "part": name, "ok": bool(ok), "cls": before[4],
                     "before": _part_err(before[0], before[1], before[2], 0.0)}
                if ra is not None and ra[0] == step and ra[1] == name:
                    d.update(wrist_shift_mm=round(1000 * ra[2], 1), ends=bool(ra[3]), wide=bool(ra[4]),
                             wrist=_part_err(np.asarray(ra[5], float), before[1], before[2], 0.0))
                now = self.state.parts.get(name)
                if now is not None:
                    d["after"] = _part_err(now.pos, now.R, now.kit_id, 0.0)
                _READY.setdefault("blog", []).append(d)
        except Exception as exc:  # noqa: BLE001
            _READY.setdefault("blog", []).append({"ev": "relook_err", "err": repr(exc)[:160]})
        return ok
    GP.Estimator._wrist_relook = _wrist_relook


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


def _part_err(p_est, R_est, kit_id, tz=None):
    import math
    import numpy as np
    tn, tp, tR = _wtruth(_READY["cell"], kit_id, p_est)
    if tn is None:
        return {"no_truth": True}
    tp = tp + np.array([0.0, 0.0, _READY.get("tz", 0.0) if tz is None else tz])    # world -> the teacher's frame (table top at table_z)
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


def _episode(task: str, seed: int, profile: str, pack: str) -> dict:
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools", "/repo/submission/teacher"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import eval_teacher_submission as m
    if _READY.get("pack") != pack:
        m._init("perception", pack, True, "official", True, "")
        if pack:
            from rc_engine.tasks import variation
            variation.load_eval_profile(pack)
        _READY["pack"] = pack
    m._W["profile"] = None
    m._W["cell"]._get(task).profile = profile
    _READY["cell"] = m._W["cell"]
    _READY["plog"] = []
    _READY["blog"] = []
    _READY["fix0"] = None
    _READY["tz"] = 0.0
    try:
        _install_bolt_log()
    except Exception as exc:  # noqa: BLE001
        _READY["blog"].append({"ev": "install_err", "err": repr(exc)[:160]})
    try:
        _install_truth_log()
    except Exception as exc:  # noqa: BLE001
        _READY["plog"].append(["install_err", repr(exc)[:120]])
    t0 = time.time()
    dmod = sys.modules.get("vlm_local.classical.detector")
    if dmod is not None:
        dmod.SH_STATS.clear()
    try:
        r = m.run_one((task, int(seed), False))
    except Exception as exc:  # noqa: BLE001
        r = {"task": task, "seed": seed, "error": repr(exc), "points": 0.0, "success": False, "steps": 0}
    dmod = sys.modules.get("vlm_local.classical.detector")
    r["sh_stats"] = {k: round(v, 1) for k, v in getattr(dmod, "SH_STATS", {}).items()}
    r["plog"] = _READY.get("plog", [])[:400]
    r["blog"] = _READY.get("blog", [])[:300]
    r.pop("phases", None)
    r["profile"] = profile
    r["wall_s"] = round(time.time() - t0, 1)
    return r


def _install_cfg_hook() -> None:
    """Per-arm TeacherConfig overrides: arm keys 'cfg.<field>=value' (applied at every TeacherConfig() while the
    arm runs; nothing leaks into the next arm)."""
    import dataclasses
    import ghost.fastener_teacher as ft
    if getattr(ft.TeacherConfig, "_sh_hooked", False):
        return
    kinds = {f.name: type(f.default) for f in dataclasses.fields(ft.TeacherConfig)}
    orig = ft.TeacherConfig.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        for name, val in (_READY.get("cfg_over") or {}).items():
            t = kinds[name]
            setattr(self, name, val.lower() in ("1", "true", "yes") if t is bool else t(val))
    ft.TeacherConfig.__init__ = init
    ft.TeacherConfig._sh_hooked = True


def _run_item(item):
    task, seed, profile, pack, extra, arms = item
    out = []
    k = int(seed) % len(arms)
    for name, env in arms[k:] + arms[:k]:
        for key in ARM_KEYS:
            os.environ.pop(key, None)
        os.environ.update({k: v for k, v in env.items() if not k.startswith("cfg.")})
        _READY["cfg_over"] = {k[4:]: v for k, v in env.items() if k.startswith("cfg.")}
        if _READY["cfg_over"]:
            for p in ("/repo", "/repo/tools", "/repo/submission/teacher"):
                if p not in sys.path:
                    sys.path.insert(0, p)
            _install_cfg_hook()
        r = _episode(task, seed, profile, pack)
        r["arm"] = name
        r["arm_env"] = env
        r.update(extra or {})
        out.append(r)
    for key in ARM_KEYS:
        os.environ.pop(key, None)
    return out


@app.function(cpu=float(PROCS + 2), memory=4096 * PROCS, timeout=6 * 3600, gpu=GPU, max_containers=GPUS)
def batch(items: list):
    from multiprocessing import get_context
    with get_context("spawn").Pool(PROCS, maxtasksperchild=6) as pool:
        for rows in pool.imap_unordered(_run_item, items):
            yield rows


@app.local_entrypoint()
def main(plan: str, arms: str = "base=;sh=RC_STATEHEAD=1", out: str = "", skip: str = ""):
    import random
    A = parse_arms(arms)
    P = json.loads(Path(plan).read_text())
    items = [(x[0], int(x[1]), x[2], x[3], x[4] if len(x) > 4 else {}, A) for x in P]
    done = set()
    rows = []
    if skip and Path(skip).exists():
        rows = json.loads(Path(skip).read_text())["episodes"]
        done = {(r["task"], int(r["seed"]), r["profile"], r.get("pack_dir", "")) for r in rows}
        items = [it for it in items if (it[0], it[1], it[2], it[3]) not in done]
    random.Random(0).shuffle(items)
    n = max(1, min(GPUS, len(items) // PROCS))
    chunks = [items[i::n] for i in range(n)]
    path = Path(out or f"/tmp/statehead_ab_{int(time.time())}.json")
    print(f"[sh-ab] {len(items)} items x {len(A)} arms ({[a for a, _ in A]}), {n} containers, engine {ENGINE}, "
          f"weights {WEIGHTS}", flush=True)
    t0 = time.time()
    _collect(_iter_batches(batch, chunks), rows, path, t0, len(items) + len(done))
    path.write_text(json.dumps({"episodes": rows, "args": {"plan": plan, "arms": arms, "engine": str(ENGINE),
                                                           "weights": str(WEIGHTS)}}, default=str))
    print(f"[sh-ab] wrote {path} in {time.time() - t0:.0f}s")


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
            print(f"[sh-ab] container error {group!r}", flush=True)
            continue
        for r in group:
            rows.append(r)
        r0 = group[0]
        pts = " ".join(f"{r['arm']}={r.get('points', 0):.1f}" for r in group)
        print(f"[sh-ab] {len(rows) // max(1, len(group))}/{total} {r0['task'][:30]:30s} s{r0['seed']} "
              f"{r0.get('profile')}/{r0.get('profile_played', '?')} {pts} {r0.get('error', '')}", flush=True)
        if len(rows) % 60 < len(group):
            path.write_text(json.dumps({"episodes": rows}, default=str))
