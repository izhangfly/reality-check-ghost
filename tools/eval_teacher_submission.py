"""Score the judge-time teacher package (`submission/teacher`, `policy.teacher:TeacherPolicy`) in-process, through
the same request envelope and action boundary as the judge, with a chosen state source:

    --state truth       eval only: FastenerState from simulator truth (measures the judge-time plumbing:
                        NumPy arm, proprio-only robot I/O, approximate collisions; should match the sim teacher)
    --state truth-planner  truth parts and seats, goals from the package's planner on the instruction
    --state perception  the package's own `ghost.perception.estimate` (the real submission path)

    python tools/eval_teacher_submission.py --state truth --seeds 0-7 --workers 3
    python tools/eval_teacher_submission.py --state truth --pack configs/fastener_tasks --tasks all --seeds 0-3

Timing (issue #120, tools/eval_timing.py): the package's compute guards (RC_TEACHER_LEAN_S/HOLD_S, plan_soft_s /
plan_hard_s, #113 plan_step_s / plan_min_s) are scaled by RC_TIME_SCALE (default 5: harness containers are 3-7x
slower than the judge's RTX PRO 6000; RC_TIME_SCALE=1 = the package's own timings). RC_ENGINE must be set to the
60b22ac / b19c5a6 pack engine. Every row carries profile_played, engine_sha, weights_hash, time_scale, guard_fires.

Points are the engine's own (engine-v2), as in tools/eval_fastener.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submission" / "teacher"
for p in (str(ROOT), str(ROOT / "tools"), str(SUB)):
    if p not in sys.path:
        sys.path.insert(0, p)

MAX_WORKERS = int(os.environ.get("RC_MAX_WORKERS", "3"))
_W: dict = {}


def _official_step(cell, action):
    """TabletopCell.step without the adapter's 0.05 rad clip (rc/common/types.MAX_JOINT_DELTA): the engine itself
    then applies the official per-joint limits and the 1.5 m/s TCP/elbow scaling, as the judged runner does."""
    from rc.common.types import StepResult
    r = cell.env.step(cell._EngineDelta([float(v) for v in action.values], float(action.gripper)))
    cell.last = r
    cell._obs = cell._to_obs(r.obs, int(cell.env.step_count))
    info = {"score": float(r.score), "quality": float(r.quality or 0.0), "quality_limit": r.quality_limit}
    box = getattr(cell.env, "_box", None)
    if box is not None:             # end-of-step flange speed (diagnostic; the engine checks every substep)
        cell.peak_flange = max(getattr(cell, "peak_flange", 0.0), box.speed(cell.env.data))
    lim = getattr(r, "limits", None) or {}
    sc = lim.get("speed_scaled") or {}
    acc = getattr(cell, "speed_scaled", None)
    if acc is not None:
        for k, v in sc.items():
            acc[k] = acc.get(k, 0) + int(v)
    pk = lim.get("safety_peaks") or {}
    pacc = getattr(cell, "safety_peaks", None)
    if pacc is not None:
        for k, v in pk.items():
            pacc[k] = max(pacc.get(k, 0.0), float(v))
    stop = lim.get("protective_stop")
    if stop is not None:            # a4979fc safety box (contestants/SAFETY.md): the engine ended the repetition
        info["protective_stop"] = dict(stop)
    return StepResult(cell._obs, bool(r.success), bool(r.done), info)


def _apply_cfg(text: str) -> None:
    """Eval-only: override TeacherConfig fields in the package's teacher ("k=v,k=v"), for A/B runs."""
    if not text:
        ft0 = sys.modules.get("ghost.fastener_teacher")
        if ft0 is not None and ft0.TeacherConfig.__dict__.get("_rc_orig_init"):
            ft0.TeacherConfig.__init__ = ft0.TeacherConfig._rc_orig_init     # drop earlier overrides
        return
    import dataclasses
    import ghost.fastener_teacher as ft
    kinds = {f.name: type(f.default) for f in dataclasses.fields(ft.TeacherConfig)}
    over = {k: kinds[k](v) if kinds[k] is not bool else v.lower() in ("1", "true", "yes")
            for k, v in (kv.split("=", 1) for kv in text.split(",") if kv)}
    # idempotent: a later call replaces the earlier overrides (per-job cfg in tools/eval_fast.worker_run)
    orig = ft.TeacherConfig.__dict__.get("_rc_orig_init") or ft.TeacherConfig.__init__
    ft.TeacherConfig._rc_orig_init = orig

    def init(self, *a, **k):
        orig(self, *a, **k)
        for name, val in over.items():
            setattr(self, name, val)
    ft.TeacherConfig.__init__ = init


def _init(state: str, pack: str, render: bool, limits: str = "official", phase_errors: bool = False,
          cfg: str = "", profile: str | None = None) -> None:
    from eval_fastener import limit_threads
    limit_threads()
    import eval_timing
    _W["engine_sha"] = eval_timing.require_engine()
    eval_timing.apply()             # before _apply_cfg: an explicit --cfg plan_*_s value is taken as given
    _apply_cfg(cfg)
    from rc.sim.tabletop_env import TabletopCell
    if pack:
        from tools.fastener_pack import register_pack
        register_pack(pack)
    # None: keep whatever profile the caller set on the task (cell._get(task).profile); never silently re-apply public
    _W["profile"] = profile
    if profile == "eval":           # the pack's own harder scene profile (profiles/eval.json) as the engine's eval
        from rc_engine.tasks import variation
        if not pack or variation.load_eval_profile(pack) is None:
            raise SystemExit("--profile eval needs a --pack with profiles/eval.json")
    _W["cell"] = TabletopCell(render=render)
    _W["state"] = state
    _W["limits"] = limits
    _W["phase_errors"] = phase_errors
    if limits == "adapter":
        from ghost.runtime_view import RuntimeView
        from rc.common.types import MAX_JOINT_DELTA
        RuntimeView.step_limit = [MAX_JOINT_DELTA] * 6


class _TruthPerception:
    """Eval-only perception: FastenerState straight from the simulator (rc/oracle TruthSource)."""
    STUB = False

    def __init__(self, cell, plan: bool = False) -> None:
        self.cell = cell
        self.src = None
        self.plan = plan

    def start(self) -> None:
        from rc.oracle.fastener_state import TruthSource
        self.src = TruthSource(self.cell)

    def estimate(self, obs, prev_state=None):
        step = int(obs.get("step", 0)) if isinstance(obs, dict) else 0
        s = self.src.observe(step)
        if self.plan:          # goals from the package's planner, not the engine
            s.goals = []
        return s


def _phase_error(cell, teacher, phase: str, step: int) -> dict | None:
    """Pose error of the phase's target part as the teacher sees it (`teacher.pose`: the state, or for the held
    part the palm x grasp frame) vs the nearest true part of the same kit."""
    import math

    import numpy as np
    state = getattr(teacher, "s", None)
    if ":" not in phase or state is None:
        return None
    name = phase.split(":", 1)[1]
    p = state.parts.get(name)
    if p is None:
        return None
    try:
        pos, R = teacher.pose(name)
        from dataclasses import replace as _rep
        p = _rep(p, pos=np.asarray(pos, float), R=np.asarray(R, float))
    except Exception:  # noqa: BLE001
        pass
    env = cell.env
    cands = [(n, env.part_pose(n)) for n in env.part_body if env._parts[n].part.part_id == p.kit_id]
    if not cands:
        return {"step": step, "phase": phase.split(":")[0], "kit": p.kit_id, "cls": p.cls(), "wrong_kit": True}
    n, (tp, tR) = min(cands, key=lambda t: float(np.linalg.norm(np.asarray(t[1][0]) - p.pos)))
    tp, tR = np.asarray(tp, float), np.asarray(tR, float)
    d = p.pos - tp
    out = {"step": step, "phase": phase.split(":")[0], "kit": p.kit_id, "cls": p.cls(),
           "xy_mm": round(float(np.linalg.norm(d[:2])) * 1000, 1), "z_mm": round(float(d[2]) * 1000, 1)}
    if p.shape == "bolt":
        out["along_mm"] = round(float(d @ tR[:, 0]) * 1000, 1)
        out["axis_deg"] = round(math.degrees(math.acos(max(-1.0, min(1.0, float(p.R[:, 0] @ tR[:, 0]))))), 1)
    elif p.shape == "nut":
        yp, yt = math.atan2(p.R[1, 0], p.R[0, 0]), math.atan2(tR[1, 0], tR[0, 0])
        out["yaw60_deg"] = round(abs((math.degrees(yp - yt) + 30) % 60 - 30), 1)
        out["true_axis_z"] = round(float(tR[2, 2]), 2)     # +-1 flat, ~0 on edge (truth)
        out["true_xy"] = [round(float(tp[0]), 3), round(float(tp[1]), 3)]
        out["est_xy"] = [round(float(p.pos[0]), 3), round(float(p.pos[1]), 3)]
    return out


def run_one(job: tuple) -> dict:
    task, seed, nudge = job
    from eval_fastener import _actions
    from policy.teacher import TeacherPolicy
    from rc.common.types import JointDelta, obs_to_envelope
    import eval_timing
    eval_timing.apply()             # no-op after _init; covers callers that skip _init's ordering
    cell = _W["cell"]
    t0 = time.time()
    try:
        pol = TeacherPolicy()
        pol.load()
        if _W.get("profile"):
            cell._get(task).profile = _W["profile"]
        obs = cell.reset(task, seed, nudge=nudge)
        played = eval_timing.profile_played(cell)
        meter = eval_timing.GuardMeter()
        cell.peak_flange = 0.0
        cell.speed_scaled, cell.safety_peaks = {}, {}
        if _W["state"] in ("truth", "truth-planner"):
            tp = _TruthPerception(cell, plan=_W["state"] == "truth-planner")
            tp.start()
            pol._perception = tp
        eid = f"{task}-{seed}-{'n' if nudge else 'p'}"
        step, res, act_s, act_max = 0, None, 0.0, 0.0
        phase_err, last_phase = [], None
        cams = ("wrist", "left", "right") if cell.render else ()
        while step < cell.episode_length:
            env_d = obs_to_envelope(obs, eid, cameras=cams, goal_camera="goal" if cell.render else None)
            t1 = time.perf_counter()
            acts = _actions(pol.act(env_d))
            dt = time.perf_counter() - t1
            act_s += dt
            act_max = max(act_max, dt)
            meter.tick(pol, step)
            if _W.get("phase_errors") and pol.ctrl is not None and pol.ctrl.teacher.phase != last_phase:
                last_phase = pol.ctrl.teacher.phase
                e = _phase_error(cell, pol.ctrl.teacher, last_phase, step)
                if e is not None:
                    phase_err.append(e)
            for a in acts:
                res = _official_step(cell, a) if _W["limits"] == "official" else cell.step(a)
                obs, step = res.obs, step + 1
                if res.done:
                    break
            if res is not None and res.done:
                break
        ev = cell.evaluation()
        info = res.info if res is not None else {}
        goals = [{"part": g.goal.part, "seat": g.goal.seat or f"on:{g.goal.on}", "met": bool(g.met),
                  "distance": round(float(g.distance), 4)} for g in ev.goals]
        ctrl = pol.ctrl
        measures = _goal_measures(cell, ev)
        seat_err = {}
        try:            # the policy's seat estimates (fixture pose from cameras) vs the engine's seats, xy mm
            for g in ev.goals:
                sn = g.goal.seat
                if sn and pol.state is not None and sn in pol.state.seats and sn in cell.env.seats:
                    import numpy as np
                    d = np.asarray(pol.state.seats[sn].xy, float) - np.asarray(cell.env.seats[sn].xy, float)
                    seat_err[sn] = [round(1000 * float(d[0]), 2), round(1000 * float(d[1]), 2)]
        except Exception as exc:  # noqa: BLE001
            seat_err["error"] = repr(exc)
        stop = info.get("protective_stop")
        if stop is not None:
            end_reason = "protective_stop"
        elif res is not None and res.success:
            end_reason = "done"
        else:
            end_reason = "step_limit" if step >= cell.episode_length else "incomplete"
        return {**eval_timing.row_meta(pol, cell, meter, played), "task": task, "end_reason": end_reason, "protective_stop": stop,
                "peak_flange_mps": round(float(getattr(cell, "peak_flange", 0.0)), 3), "speed_scaled": dict(getattr(cell, "speed_scaled", {}) or {}), "safety_peaks": {k: round(v, 3) for k, v in (getattr(cell, "safety_peaks", {}) or {}).items()}, "seed": seed, "nudge": nudge, "success": bool(res.success) if res else False,
                "points": round(float(info.get("score", 0.0)), 3), "quality": info.get("quality"),
                "quality_limit": info.get("quality_limit"), "measures": measures, "seat_err_mm": seat_err,
                "act_ms_max": round(1000 * act_max, 1), "act_s_total": round(act_s, 2),
                "steps": step, "act_ms_mean": round(1000 * act_s / max(step, 1), 2), "goals": goals,
                "policy_errors": pol.errors, "wall_s": round(time.time() - t0, 1), "plan_notes": pol.plan_notes,
                "planned": [(g.part, g.seat, g.on) for g in (pol._goals or [])],
                "instruction": getattr(getattr(cell.env, "episode", None), "instruction", ""),
                "truth_goals": [(g.goal.part, cell.env._parts[g.goal.part].part.part_id, g.goal.seat, g.goal.on)
                                for g in ev.goals],
                "events": (ctrl.teacher.trace.events[-(100000 if os.environ.get("RC_PHASE_ERRORS") == "1" else 30):] if ctrl is not None else []), "phase_errors": phase_err,
                "gm_stats": (dict(getattr(ctrl.teacher, "gm_stats", {})) if ctrl is not None else {}),
                "phases": (ctrl.teacher.trace.phases[-200:] if ctrl is not None else [])}
    except Exception as exc:  # noqa: BLE001
        return {"task": task, "seed": seed, "nudge": nudge, "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc()[-1500:], "points": 0.0, "success": False, "steps": 0}


def _goal_measures(cell, ev) -> list:
    """Every scored measurement of every goal at the end (engine `goal_measures`): label, error, pass tolerance and
    its `measurement_quality` (1 inside 25% of the tolerance, 0 at it). The judged quality is the minimum of these
    over the success hold; the lowest one here is normally the reported `quality_limit`."""
    out = []
    try:
        from rc_engine.score import measurement_quality
        task = cell.env
        for g in ev.goals:
            ms = task.goal_measures(g.goal) if hasattr(task, "goal_measures") else None
            for m in ms or []:
                out.append({"label": m.label, "err_mm": round(1000 * m.err, 2) if m.tol < 0.1 else round(m.err, 4),
                            "tol": round(1000 * m.tol, 2) if m.tol < 0.1 else round(m.tol, 4),
                            "q": round(measurement_quality(m.err, m.tol), 3)})
    except Exception as exc:  # noqa: BLE001
        out.append({"error": repr(exc)})
    return out


def phase_error_table(rows: list[dict]) -> dict:
    """Median (and p90) errors per (kit, pose class, phase) over every episode."""
    import numpy as np
    from collections import defaultdict
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for e in r.get("phase_errors") or []:
            if e["phase"] not in ("approach", "descend", "close", "push", "insert", "release"):
                continue
            k = f"{e['kit']}/{e['cls']}/{e['phase']}"
            for m in ("xy_mm", "z_mm", "along_mm", "axis_deg", "yaw60_deg"):
                if m in e:
                    acc[k][m].append(abs(e[m]))
            acc[k]["n"].append(1)
    out = {}
    for k in sorted(acc):
        d = acc[k]
        out[k] = {"n": len(d.pop("n"))}
        for m, v in d.items():
            out[k][m] = f"{np.median(v):.1f}/{np.percentile(v, 90):.1f}"
    return out


def main() -> None:
    from eval_fastener import parse_seeds, summarise
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="truth", choices=["truth", "truth-planner", "perception"])
    ap.add_argument("--tasks", default="bolt_to_tray,bolt_and_nut_to_fixture")
    ap.add_argument("--pack", default="", help="folder of extra task JSONs (configs/fastener_tasks)")
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--nudge", default="on", choices=["on", "off"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limits", default="official", choices=["official", "adapter"],
                    help="official: engine per-joint limits + speed scaling (judge); adapter: TabletopCell's 0.05 rad clip")
    ap.add_argument("--phase-errors", action="store_true",
                    help="record the target part's pose error vs truth at every teacher phase (perception diagnosis)")
    ap.add_argument("--cfg", default="", help="eval only: TeacherConfig overrides, e.g. v_fine=0.09,carry_frac=0.7")
    ap.add_argument("--profile", default="", choices=["", "public", "eval", "wide"],
                    help="scene profile for every job (eval: the pack's profiles/eval.json); empty = engine default")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import eval_timing
    eval_timing.require_engine()    # refuse here, before the pool (an initializer exit would respawn forever)
    tasks = a.tasks.split(",")
    if a.pack and tasks == ["all"]:
        from tools.fastener_pack import pack_ids
        tasks = pack_ids(a.pack)
    jobs = [(t, s, a.nudge == "on") for t in tasks for s in parse_seeds(a.seeds)]
    render = a.state == "perception"
    t0 = time.time()
    rows = []
    with get_context("spawn").Pool(max(1, min(a.workers, MAX_WORKERS)), initializer=_init,
                                   initargs=(a.state, a.pack, render, a.limits, a.phase_errors, a.cfg,
                                             {"wide": "eval"}.get(a.profile, a.profile) or None)) as pool:
        for r in pool.imap_unordered(run_one, jobs):
            rows.append(r)
            g = " ".join(f"{x['part']}->{x['seat']}:{'ok' if x['met'] else x['distance']}" for x in r.get("goals", []))
            print(f"[teacher-sub] {r['task']:26s} s{r['seed']:<3d} {'OK ' if r['success'] else 'no '} {r['points']:6.1f} pts "
                  f"{r.get('steps', 0):4d} st {r.get('act_ms_mean', 0)}/{r.get('act_ms_max', 0)} ms/act q {r.get('quality')} "
                  f"[{r.get('quality_limit')}] err {r.get('policy_errors', 0)} {'STOP ' + str(r['protective_stop']) if r.get('protective_stop') else ''}| {g} "
                  f"{r.get('error', '')}", flush=True)
    for r in rows:
        r.setdefault("quality", None)
        r.setdefault("instruction", "")
    summ = summarise(rows)
    print(json.dumps(summ, indent=1))
    print(f"TOTAL {sum(v['success'] for v in summ.values())}/{len(rows)} in {time.time() - t0:.0f}s")
    fired = [r for r in rows if (r.get("guard_fires") or {}).get("any")]
    print(f"TIMING RC_TIME_SCALE={rows[0].get('time_scale') if rows else '?'} engine {rows[0].get('engine_sha', '?')[:7] if rows else '?'}: "
          f"guards fired in {len(fired)}/{len(rows)} reps (lean {sum((r.get('guard_fires') or {}).get('lean', 0) for r in rows)}, "
          f"hold {sum((r.get('guard_fires') or {}).get('hold', 0) for r in rows)}, "
          f"plan cuts {sum((r.get('guard_fires') or {}).get('plan_soft', 0) + (r.get('guard_fires') or {}).get('plan_hard', 0) for r in rows)})")
    if a.phase_errors:
        summ["_phase_errors"] = phase_error_table(rows)
        for k, v in summ["_phase_errors"].items():
            print(f"[phase-err] {k:40s} {v}")
    out = a.out or f"{os.environ.get('RC_STORE', '/tmp')}/runs/fastener/teacher_sub_{a.state}_{int(time.time())}.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"summary": summ, "episodes": rows, "args": {**vars(a), "time_scale": os.environ.get("RC_TIME_SCALE", "5"),
                                                                              "engine_sha": _W.get("engine_sha")}}, indent=1, default=str))
    print("wrote", out)


if __name__ == "__main__":
    main()
