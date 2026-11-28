"""Where does a nut's pocket-centre error come from on the camera path? Decomposition against simulator truth.

Runs `tools/eval_teacher_submission.run_one` (judged-like package path, `--state perception` = the real submission
path) with eval-only hooks on the package's teacher (`ghost.fastener_teacher.Teacher`). For every nut placed into a
hex pocket it snapshots, in the observation frame (xy, mm):

    hold     right after the grasp frame is fixed (grasp + centring squeezes, part still on the table)
    pre      above the pocket after the in-hand servo (`insert:` phase starts; the nut is still in free air)
    release  at the bottom, just before the fingers open
    after    after the release and back-off (the nut rests in or on the pocket)
    final    episode end (from the episode's true poses)

and in each: the believed pocket centre (state seat) vs the true one (`e_pocket` = belief - truth), the believed
held-nut centre (`teacher.pose`: live wrist x grasp frame) vs the true nut (`e_hand` = belief - truth), the
teacher's own residual (`r_align` = believed nut - believed pocket). At release the true nut sits at
    t_nut - t_pocket = r_align - e_hand + e_pocket
and the release dynamics add `drift` = t_nut(final) - t_nut(release). The engine's position measure is
|t_nut(final) - t_pocket| (tol 3.5 mm for the M30: ideal <= 0.875 mm).

    python tools/diag_nut_place.py --seeds 6000-6003 --workers 1          # local smoke (needs ultralytics)
    modal run tools/modal_nut_diag.py --seeds 6000-6023                    # the fan-out (one container per episode)

Eval only: nothing here is imported by the package.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "tools"), str(ROOT / "submission" / "teacher")):
    if p not in sys.path:
        sys.path.insert(0, p)

_REC: list[dict] = []
_PATCHED = {"done": False}


def _truth(teacher) -> tuple[dict, np.ndarray]:
    """True seats (observation frame) and the base offset."""
    import eval_teacher_submission as m
    from rc.oracle.fastener_state import TruthSource
    cell = m._W["cell"]
    ts = TruthSource(cell)
    return ts._seats, ts._base, ts._fixture


def _true_nut(teacher, near: np.ndarray, base: np.ndarray):
    import eval_teacher_submission as m
    env = m._W["cell"].env
    best = None
    for n in env.part_body:
        part = env._parts[n].part
        if part.shape != "nut":
            continue
        pos, R = env.part_pose(n)
        pos = np.asarray(pos, float) - base
        d = float(np.linalg.norm(pos[:2] - near[:2]))
        if best is None or d < best[0]:
            best = (d, n, pos, np.asarray(R, float), part.part_id)
    return best


def _yaw60(R: np.ndarray, ref: float) -> float:
    y = math.atan2(R[1, 0], R[0, 0])
    return (math.degrees(y - ref) + 30.0) % 60.0 - 30.0


def _v(x) -> list:
    return [round(float(t) * 1000, 2) for t in np.asarray(x, float)[:2]]


def snap(teacher, tag: str) -> None:
    d = getattr(teacher, "_diag", None)
    if d is None:
        return
    name, sid = d["name"], d["seat"]
    try:
        seats, base, fx_t = _truth(teacher)
        bs = teacher.s.seats[sid]
        ts = seats[sid]
        b_nut, b_R = teacher.pose(name)
        tn = _true_nut(teacher, np.asarray(b_nut, float), base)
        ps, Rs = teacher.r.site_live()
        rec = {"tag": tag, "step": int(teacher.step), "part": name, "seat": sid, "phase": teacher.phase,
               "e_pocket": _v(np.asarray(bs.xy) - ts.xy), "b_pocket": _v(bs.xy), "t_pocket": _v(ts.xy),
               "e_fix_yaw_deg": round(math.degrees(teacher.s.fixture.yaw - fx_t.yaw), 3),
               "b_nut": _v(b_nut), "held": teacher.held == name}
        if tn is not None:
            _d, tname, tpos, tR, kit = tn
            e_hand = np.asarray(b_nut, float) - tpos
            rec.update({"t_nut": _v(tpos), "t_kit": kit, "e_hand": _v(e_hand),
                        "e_hand_site": _v((Rs.T @ e_hand)) if teacher.held == name else None,
                        "t_off": _v(tpos[:2] - ts.xy), "r_align": _v(np.asarray(b_nut)[:2] - np.asarray(bs.xy)),
                        "t_z_above_floor_mm": round((float(tpos[2]) - float(ts.floor_z)) * 1000, 1),
                        "t_yaw60": round(_yaw60(tR, ts.flat_normal_yaw), 2),
                        "b_yaw60": round(_yaw60(np.asarray(b_R), bs.flat_normal_yaw), 2)})
        _REC.append(rec)
    except Exception as exc:  # noqa: BLE001
        _REC.append({"tag": tag, "error": f"{type(exc).__name__}: {exc}"})


def patch() -> None:
    if _PATCHED["done"]:
        return
    import ghost.fastener_teacher as ft
    T = ft.Teacher
    o_place, o_release, o_phase, o_hold = T.place_pocket, T.release, T._set_phase, T.measure_hold

    def place_pocket(self, name, seat):
        self._diag = {"name": name, "seat": seat.seat_id}
        snap(self, "start")
        yield from o_place(self, name, seat)
        snap(self, "after")
        self._diag = None

    def release(self, *a, **k):
        if getattr(self, "_diag", None) is not None:
            snap(self, "release")
        yield from o_release(self, *a, **k)

    def _set_phase(self, name):
        o_phase(self, name)
        d = getattr(self, "_diag", None)
        if d is not None and name == f"insert:{d['name']}":
            snap(self, "pre")

    def measure_hold(self, name):
        first = not (self.held == name and self.T_sp is not None)
        o_hold(self, name)
        sp = self.s.parts.get(name)
        if first and sp is not None and sp.shape == "nut":
            goal_seat = next((g.seat for g in self.s.goals if g.part == name and g.seat), "")
            if goal_seat and goal_seat in self.s.seats and self.s.seats[goal_seat].kind == "hex_pocket":
                self._diag = {"name": name, "seat": goal_seat}
                snap(self, "hold")
                self._diag = None

    T.place_pocket, T.release, T._set_phase, T.measure_hold = place_pocket, release, _set_phase, measure_hold
    _PATCHED["done"] = True


_OVR: dict = {}


def _cfg_hook() -> None:
    """Per-job TeacherConfig overrides (warm containers run both A/B arms: eval_teacher_submission._apply_cfg
    would stack its patches)."""
    import dataclasses

    import ghost.fastener_teacher as ft
    if getattr(ft.TeacherConfig, "_diag_hooked", False):
        return
    orig = ft.TeacherConfig.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        for name, val in _OVR.items():
            setattr(self, name, val)
    ft.TeacherConfig.__init__ = init
    ft.TeacherConfig._diag_hooked = True
    ft.TeacherConfig._diag_kinds = {f.name: type(f.default) for f in dataclasses.fields(ft.TeacherConfig)}


_ENV_SET: dict = {}


def set_cfg(text: str) -> None:
    """"k=v,..." TeacherConfig overrides; "env.NAME=v" sets an environment variable for this job only (e.g.
    env.RC_SEAT_RIMS=0 reproduces PR #36 on main)."""
    import os

    import ghost.fastener_teacher as ft
    _cfg_hook()
    kinds = ft.TeacherConfig._diag_kinds
    _OVR.clear()
    for k, old in _ENV_SET.items():          # undo the previous job's env arms
        if old is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = old
    _ENV_SET.clear()
    for kv in (text or "").split(","):
        if not kv:
            continue
        k, v = kv.split("=", 1)
        if k.startswith("env."):
            name = k[4:]
            _ENV_SET[name] = os.environ.get(name)
            os.environ[name] = v
            continue
        _OVR[k] = (v.lower() in ("1", "true", "yes")) if kinds[k] is bool else kinds[k](v)


def flange_cap() -> None:
    """Eval-only stand-in for a speed governor (until 34-safety-box / RC_FLANGE_CAP lands): with RC_FLANGE_CAP=v
    (m/s), the package's RuntimeView scales every step so the tool0 (flange) and TCP speeds stay <= v, on top of the
    engine's 1.5 m/s scaling it already mirrors. In the policy (not the harness), so the tracked command stays
    exact. Engine a4979fc stops a rep when the flange exceeds 0.6 m/s."""
    import os
    cap = float(os.environ.get("RC_FLANGE_CAP", "0") or 0)
    if cap <= 0:
        return
    import ghost.runtime_view as rv
    from ghost.kin import forward_kinematics
    if getattr(rv, "_cap_patched", False):
        return
    orig = rv.speed_scale

    def speed_scale(start, dq):
        k = orig(start, dq)
        dqk = np.asarray(dq, float) * k
        f0, f1 = forward_kinematics(np.asarray(start, float)), forward_kinematics(np.asarray(start, float) + dqk)
        v = max(float(np.linalg.norm(f1.tool0_pos - f0.tool0_pos)), float(np.linalg.norm(f1.ee_pos - f0.ee_pos)))
        v /= rv.CONTROL_DT
        return k * (cap / v) if v > cap else k
    rv.speed_scale = speed_scale
    rv._cap_patched = True


def init(state: str, pack: str, render: bool, cfg: str = "") -> None:
    import eval_teacher_submission as m
    m._init(state, pack, render, "official", False, "")
    flange_cap()
    patch()
    set_cfg(cfg)


def run_one(job: tuple) -> dict:
    """job = (task, seed, nudge) or (task, seed, nudge, cfg)."""
    import eval_teacher_submission as m
    _REC.clear()
    if len(job) > 3:
        set_cfg(job[3])
    r = m.run_one(tuple(job[:3]))
    r["cfg"] = job[3] if len(job) > 3 else ""
    r["nut_diag"] = list(_REC)
    try:   # final true nut vs true pocket for each nut->pocket goal
        cell = m._W["cell"]
        from rc.oracle.fastener_state import TruthSource
        ts = TruthSource(cell)
        env = cell.env
        fin = []
        for g in env.task.goals:
            if g.seat and g.seat in ts._seats and ts._seats[g.seat].kind == "hex_pocket":
                pos, R = env.part_pose(g.part)
                pos = np.asarray(pos, float) - ts._base
                st = ts._seats[g.seat]
                fin.append({"part": g.part, "seat": g.seat, "t_off": _v(pos[:2] - st.xy),
                            "err_mm": round(float(np.linalg.norm(pos[:2] - st.xy)) * 1000, 2),
                            "z_above_floor_mm": round((float(pos[2]) - st.floor_z) * 1000, 1),
                            "yaw60": round(_yaw60(np.asarray(R, float), st.flat_normal_yaw), 2)})
        r["nut_final"] = fin
        r["protective_stop"] = getattr(env, "protective_stop", None)
        r["safety_peaks"] = {k: round(float(v), 3) for k, v in (getattr(env, "safety_peaks", None) or {}).items()}
        ql = getattr(cell.last, "quality_limit", None) if getattr(cell, "last", None) is not None else None
        r["quality_limit"] = ql
    except Exception as exc:  # noqa: BLE001
        r["nut_final_error"] = f"{type(exc).__name__}: {exc}"
    return r


def batch_init(state: str, pack: str) -> None:
    """Pool initializer for the Modal GPU batch mode (tools/modal_nut_diag.py)."""
    import os
    os.chdir(str(ROOT))
    init(state, pack, state == "perception")


def batch_one(job) -> dict:
    import os
    t0 = time.time()
    try:
        r = run_one(job)
    except Exception as exc:  # noqa: BLE001
        r = {"task": job[0], "seed": job[1], "cfg": job[3] if len(job) > 3 else "", "success": False, "points": 0.0,
             "error": f"{type(exc).__name__}: {exc}"}
    r["host"] = os.uname().nodename
    r["container_s"] = round(time.time() - t0, 1)
    return r


def main() -> None:
    from multiprocessing import get_context

    from eval_fastener import parse_seeds
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="perception", choices=["truth", "perception"])
    ap.add_argument("--tasks", default="bolt_and_nut_to_fixture")
    ap.add_argument("--pack", default="")
    ap.add_argument("--seeds", default="6000-6003")
    ap.add_argument("--cfg", default="")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="/tmp/nut_diag.json")
    a = ap.parse_args()
    jobs = [(t, s, False) for t in a.tasks.split(",") for s in parse_seeds(a.seeds)]
    rows = []
    t0 = time.time()
    with get_context("spawn").Pool(a.workers, initializer=init,
                                   initargs=(a.state, a.pack, a.state == "perception", a.cfg)) as pool:
        for r in pool.imap_unordered(run_one, jobs):
            rows.append(r)
            print(r["task"], r["seed"], r["success"], r["points"], r.get("quality"), r.get("nut_final"), flush=True)
    Path(a.out).write_text(json.dumps({"episodes": rows, "args": vars(a)}, indent=1, default=str))
    print(f"wrote {a.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
