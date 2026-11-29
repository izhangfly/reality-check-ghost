"""Paired same-container A/B of washer-form flags (copied from statehead_ab.py, + washer placement truth log)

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
app = modal.App(os.environ.get("RC_AB_APP", "alex-wform-ab"), image=image)
_READY: dict = {}
ARM_KEYS = ("RC_STATEHEAD", "RC_STATEHEAD_KIT", "RC_STATEHEAD_CLS_MIN", "RC_STATEHEAD_KIT_MIN", "RC_WF_A", "RC_WF_B", "RC_WF_C")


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


def _wtruth(cell, kit_id, near):
    import numpy as np
    env = cell.env
    c = [(n, env.part_pose(n)) for n in env.part_body if env._parts[n].part.part_id == kit_id]
    if not c:
        return None, None, None
    n, (tp, tR) = min(c, key=lambda t: float(np.linalg.norm(np.asarray(t[1][0])[:2] - np.asarray(near)[:2])))
    return n, np.asarray(tp, float), np.asarray(tR, float)


def _install_washer_log() -> None:
    """Eval only: truth at the washer-form decision points (place_washer_on_bolt / place_washer_over_hole /
    place_hole entry, every release): base-bolt tip / bearing-face estimate vs truth, seat estimate vs truth,
    held part true height / tilt / centre off the target axis."""
    import math
    import numpy as np
    import ghost.fastener_teacher as ft
    T = ft.Teacher
    if getattr(T, "_wf_hooked", False):
        return
    T._wf_hooked = True
    L = lambda: _READY.setdefault("wlog", [])

    def r3(v):
        return [round(1000 * float(x), 1) for x in v]

    def tilt(R, ax):
        return round(math.degrees(math.acos(min(1.0, abs(float(R[2, ax]))))), 1)

    def base_info(self, base):
        b = self.s.parts[base]
        bk = b.kit
        tn, tp, tR = _wtruth(_READY["cell"], b.kit_id, b.pos)
        if tn is None:
            return {"base": base, "no_truth": True}
        tip_e, und_e = b.point(bk.tip_x), b.point(bk.under_head_x)
        tip_t, und_t = tp + bk.tip_x * tR[:, 0], tp + bk.under_head_x * tR[:, 0]
        return {"base": base, "base_kit": b.kit_id, "tip_err_mm": r3((tip_e - tip_t)), "under_err_mm": r3(und_e - und_t),
                "tip_xy_mm": round(1000 * float(np.linalg.norm((tip_e - tip_t)[:2])), 1),
                "base_tilt_deg": tilt(tR, 0), "base_stamp": int(b.stamp), "base_conf": round(float(b.confidence), 2),
                "base_cls": b.cls(), "true_tip": [round(float(x), 4) for x in tip_t],
                "true_under": [round(float(x), 4) for x in und_t]}

    o_on = T.place_washer_on_bolt

    def place_washer_on_bolt(self, name, base):
        try:
            d = {"ev": "on_bolt", "step": self.step, "part": name, **base_info(self, base)}
            L().append(d)
            _READY["wf_ctx"] = ("on", base)
        except Exception as exc:  # noqa: BLE001
            L().append({"ev": "on_bolt_err", "err": repr(exc)[:160]})
        yield from o_on(self, name, base)
    T.place_washer_on_bolt = place_washer_on_bolt

    o_over = T.place_washer_over_hole

    def place_washer_over_hole(self, name, seat):
        try:
            cell = _READY["cell"]
            sid = getattr(seat, "seat_id", None) or getattr(seat, "name", None)
            ts = cell.env.seats.get(sid) if sid else None
            d = {"ev": "over_hole", "step": self.step, "part": name, "seat": sid}
            if ts is not None:
                d["seat_err_mm"] = r3(np.asarray(seat.xy, float) - np.asarray(ts.xy, float))
                d["seat_top_err_mm"] = round(1000 * (float(seat.top_z) - float(ts.top_z)), 1)
            L().append(d)
            _READY["wf_ctx"] = ("over", sid)
        except Exception as exc:  # noqa: BLE001
            L().append({"ev": "over_err", "err": repr(exc)[:160]})
        yield from o_over(self, name, seat)
    T.place_washer_over_hole = place_washer_over_hole

    o_hole = T.place_hole

    def place_hole(self, name, seat, on=""):
        try:
            cell = _READY["cell"]
            sid = getattr(seat, "seat_id", None)
            ts = cell.env.seats.get(sid) if sid else None
            d = {"ev": "hole", "step": self.step, "part": name, "seat": sid, "on": on}
            if ts is not None:
                d["seat_err_mm"] = r3(np.asarray(seat.xy, float) - np.asarray(ts.xy, float))
            if on and on in self.s.parts:
                w = self.s.parts[on]
                tn, tp, tR = _wtruth(cell, w.kit_id, w.pos)
                if tn is not None:
                    d["on_true_off_axis_mm"] = round(1000 * float(np.linalg.norm(tp[:2] - np.asarray(ts.xy))), 1) if ts is not None else None
                    d["on_est_err_mm"] = r3(w.pos - tp)
            L().append(d)
            _READY["wf_ctx"] = ("hole", sid)
        except Exception as exc:  # noqa: BLE001
            L().append({"ev": "hole_err", "err": repr(exc)[:160]})
        yield from o_hole(self, name, seat, on)
    T.place_hole = place_hole

    o_align = T.align_part_xy

    def align_part_xy(self, name, c_xy, z, Rp, steps, tol=0.0012, min_steps=2):
        try:
            ctx = _READY.get("wf_ctx") or ("", "")
            if ctx[0] == "on" and ctx[1] in self.s.parts:
                b = self.s.parts[ctx[1]]
                bn, bp, bR = _wtruth(_READY["cell"], b.kit_id, b.pos)
                und = bp + b.kit.under_head_x * bR[:, 0]
                L().append({"ev": "align", "step": self.step, "z": round(float(z), 4),
                            "aim_err_mm": r3(np.asarray(c_xy[:2], float) - und[:2]),
                            "aim_xy_mm": round(1000 * float(np.linalg.norm(np.asarray(c_xy[:2], float) - und[:2])), 1)})
        except Exception as exc:  # noqa: BLE001
            L().append({"ev": "align_err", "err": repr(exc)[:160]})
        yield from o_align(self, name, c_xy, z, Rp, steps, tol, min_steps)
    T.align_part_xy = align_part_xy

    if hasattr(T, "clamp_base"):
        o_clamp = T.clamp_base

        def clamp_base(self, base):
            d = {"ev": "clamp", "step": self.step}
            try:
                b = self.s.parts[base]
                bn, bp, bR = _wtruth(_READY["cell"], b.kit_id, b.pos)
                d["before_true"] = r3(bp[:2]); d["est"] = r3(b.pos[:2])
            except Exception as exc:  # noqa: BLE001
                d["err"] = repr(exc)[:120]
            yield from o_clamp(self, base)
            try:
                bn, bp, bR = _wtruth(_READY["cell"], b.kit_id, b.pos)
                d["after_true"] = r3(bp[:2]); d["after_tilt"] = tilt(bR, 0)
                d["look"] = r3(self._base_look[base]) if base in self._base_look else None
                d["dbg"] = [[r3(a), r3(lo), round(1000 * g, 1)] for a, lo, g in getattr(self, "_clamp_dbg", [])]
            except Exception as exc:  # noqa: BLE001
                d["err2"] = repr(exc)[:120]
            L().append(d)
        T.clamp_base = clamp_base

    o_rel = T.release

    def release(self, width, back, n_wait=6):
        try:
            name = self.held
            if name and name in self.s.parts and self.s.parts[name].shape == "washer":
                cell = _READY["cell"]
                pe, Re = self.pose(name)
                tn, tp, tR = _wtruth(cell, self.s.parts[name].kit_id, pe)
                k = self.s.parts[name].kit
                d = {"ev": "release", "step": self.step, "part": name, "held_err_mm": r3(np.asarray(pe) - tp),
                     "w_tilt_deg": tilt(tR, 2), "ctx": list(_READY.get("wf_ctx") or [])}
                ctx = _READY.get("wf_ctx") or ("", "")
                if ctx[0] == "on" and ctx[1] in self.s.parts:
                    b = self.s.parts[ctx[1]]
                    bn, bp, bR = _wtruth(cell, b.kit_id, b.pos)
                    und = bp + b.kit.under_head_x * bR[:, 0]
                    tip = bp + b.kit.tip_x * bR[:, 0]
                    d["off_axis_mm"] = round(1000 * float(np.linalg.norm(tp[:2] - und[:2])), 1)
                    d["off_tip_mm"] = round(1000 * float(np.linalg.norm(tp[:2] - tip[:2])), 1)
                    d["above_face_mm"] = round(1000 * (float(tp[2]) - 0.5 * k.thickness - float(und[2])), 1)
                    d["below_tip_mm"] = round(1000 * (float(tip[2]) - float(tp[2])), 1)
                    d["play_mm"] = round(1000 * 0.5 * (k.hole - b.kit.diameter), 2)
                elif ctx[0] in ("over",) and ctx[1] in cell.env.seats:
                    ts = cell.env.seats[ctx[1]]
                    d["off_axis_mm"] = round(1000 * float(np.linalg.norm(tp[:2] - np.asarray(ts.xy))), 1)
                    d["above_face_mm"] = round(1000 * (float(tp[2]) - 0.5 * k.thickness - float(ts.top_z)), 1)
                L().append(d)
        except Exception as exc:  # noqa: BLE001
            L().append({"ev": "release_err", "err": repr(exc)[:160]})
        yield from o_rel(self, width, back, n_wait)
        try:
            name = d.get("part") if "d" in dir() else None
        except Exception:  # noqa: BLE001
            name = None
    T.release = release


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
    _READY["wlog"] = []
    _READY["wf_ctx"] = None
    try:
        _install_washer_log()
    except Exception as exc:  # noqa: BLE001
        _READY["wlog"].append({"ev": "install_err", "err": repr(exc)[:160]})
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
    r["wlog"] = _READY.get("wlog", [])[:60]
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
