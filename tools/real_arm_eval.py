"""Camera-path episodes of the judge-time teacher package under real-arm-final conditions (eval only).

Builds on `tools/eval_teacher_submission.py` (same envelope, same official action boundary, same package) and on the
perturbation layer `rc/robust/fastener_perturb.py` (#20). Adds what the real-arm final changes and the layer has no
knob for:

- room: every repetition in the engine's `real_cell` room (contestants/PRACTICE.md "Rehearse on the real cell");
- grip_force: gripper actuator force range x s (0.543 = the real 2F-140's 25 N against the engine's ~46 N per pad);
- no success stop: the real runner plays every step and the arm is judged on the final state, so the episode runs
  to `--steps` (default 1200) after the first success; reports success at the first hold, at 600 steps (the older
  real runner's cap) and at the end, plus `success_lost`;
- tracking: peak |commanded target - measured joints| (the real runner fails a repetition over 0.25 rad);
- `/act` timing per call (max, p99, calls over 100 ms: the older real runner's per-call timeout), measured in this
  process, so only relative between arms;
- safety peaks over the UR12e Normal limits (150 N, 25 kg m/s, 300 W): a safety stop on the real arm, only a notice
  in the simulator.

Conditions are named presets (CONDITIONS below). Used by tools/modal_real_arm.py; locally (<= 8 episodes):

    RC_ENGINE=.../engine RC_WEIGHTS_DIR=.../det_real_v3 python tools/real_arm_eval.py --cond real --seeds 2200-2201
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submission" / "teacher"
for p in (str(ROOT), str(ROOT / "tools"), str(SUB)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Real-arm emulation, one knob per line (see notes/REAL_ARM_READINESS.md for the sources of each number).
GRIP = "gripper_offset:1,gripper_slow:1"          # reading -0.05 (#17 / REAL_DATA_CHECK), 0.035/step slew (13-16 st)
LAT = "act_latency:1"                              # each action applied 2 steps (100 ms) late
CAMJ = "cam_extrinsic:0.5,wrist_mount:1"           # tripods +-1.5 cm/+-2 deg unknown to perception, wrist +-2 mm/+-1 deg
CONDITIONS: dict[str, dict] = {
    "clean": {"perturb": "", "grip_force": 1.0},
    "real": {"perturb": f"{GRIP},{LAT},{CAMJ}", "grip_force": 1.0},
    "real_f25": {"perturb": f"{GRIP},{LAT},{CAMJ}", "grip_force": 0.543},
    "real_nolat": {"perturb": f"{GRIP},{CAMJ}", "grip_force": 1.0},
    "grip_only": {"perturb": GRIP, "grip_force": 1.0},
    "lat_only": {"perturb": LAT, "grip_force": 1.0},
    # side cameras off by the ~3-7 cm seen on the real frames (notes/REAL_ARM_READINESS.md section 1)
    "real_cam1": {"perturb": f"{GRIP},{LAT},cam_extrinsic:1,wrist_mount:1", "grip_force": 1.0},
    "real_sensor": {"perturb": f"{GRIP},{LAT},{CAMJ},noise:0.25,exposure:1,jpeg:0.5", "grip_force": 1.0},
}
SAFETY_NOTICE = {"tcp_force_n": 150.0, "momentum_kg_m_s": 25.0, "power_w": 300.0}
_W: dict = {}


def _init(room: str = "real_cell", steps: int = 1200) -> None:
    import eval_teacher_submission as ets
    ets._init("perception", "", True, "official", False, "")
    _W["ets"] = ets
    _W["cell"] = ets._W["cell"]
    _W["room"] = room
    _W["steps"] = steps


def _reset(cell, task: str, seed: int):
    """TabletopCell.reset with the engine's practice `room` option (the adapter has no room argument)."""
    env = cell._get(task)
    env.render = cell.render
    cell.env, cell.task_id, cell.seed = env, task, int(seed)
    raw = env.reset(int(seed), {"profile": "public", "room": _W["room"]}) if _W["room"] else env.reset(int(seed))
    cell._goal, cell._goals = None, {}
    try:
        cell._goals = {k: __import__("numpy").asarray(v) for k, v in env.episode_goal.frames().items()}
    except Exception:  # noqa: BLE001
        pass
    cell.last = None
    cell._obs = cell._to_obs(raw, 0)
    return cell._obs


def _grip_force(env, scale: float):
    """Scale the gripper actuator's force range (and gain if force-limited by gain); returns a restore callback."""
    m = env.model
    import mujoco
    ids = [i for i in range(m.nu) if "gripper" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "")]
    saved = [(i, m.actuator_forcerange[i].copy()) for i in ids]
    for i in ids:
        fr = m.actuator_forcerange[i]
        if abs(fr[0]) > 0 or abs(fr[1]) > 0:
            m.actuator_forcerange[i] = fr * scale

    def restore():
        for i, fr in saved:
            m.actuator_forcerange[i] = fr
    return restore, [(int(i), [float(x) for x in fr]) for i, fr in saved]


def run_one(job: tuple) -> dict:
    task, seed, cond = job
    import numpy as np
    from eval_fastener import _actions
    from policy.teacher import TeacherPolicy
    from rc.common.types import JPEG_QUALITY, obs_to_envelope
    from rc.robust.fastener_perturb import Perturber, parse_spec
    ets, cell = _W["ets"], _W["cell"]
    spec = CONDITIONS[cond]
    t0 = time.time()
    restore_force = None
    try:
        pol = TeacherPolicy()
        pol.load()
        obs = _reset(cell, task, seed)
        env = cell.env
        force_info = None
        if spec["grip_force"] != 1.0:
            restore_force, force_info = _grip_force(env, spec["grip_force"])
        pert_spec = parse_spec(spec["perturb"])
        pert = Perturber(pert_spec, seed) if pert_spec else None
        if pert is not None:
            obs = pert.on_reset(cell, obs)
        eid = f"{task}-{seed}-{cond}"
        cams = ("wrist", "left", "right")
        step, res = 0, None
        first_success, success_600, points_first, quality_first, limit_first = None, None, 0.0, None, None
        stop, act_ms, track_peak, track_peak_step = None, [], 0.0, -1
        peaks = {k: 0.0 for k in SAFETY_NOTICE}
        while step < _W["steps"]:
            o = pert.obs(obs) if pert is not None else obs
            env_d = obs_to_envelope(o, eid, cameras=cams, goal_camera="goal",
                                    jpeg_quality=pert.jpeg_quality(JPEG_QUALITY) if pert is not None else JPEG_QUALITY)
            t1 = time.perf_counter()
            acts = _actions(pol.act(env_d))
            act_ms.append(1000 * (time.perf_counter() - t1))
            for a in acts:
                if pert is not None:
                    a = pert.action(a)
                res = ets._official_step(cell, a)
                obs, step = res.obs, step + 1
                tr = float(np.max(np.abs(np.asarray(env.target) - np.asarray(env.data.qpos[:6]))))
                if tr > track_peak:
                    track_peak, track_peak_step = tr, step
                for k, v in ((getattr(cell.last, "limits", None) or {}).get("safety_peaks") or {}).items():
                    peaks[k] = max(peaks.get(k, 0.0), float(v))
                if res.success and first_success is None:
                    first_success = step
                    points_first = float(res.info.get("score", 0.0))
                    quality_first, limit_first = res.info.get("quality"), res.info.get("quality_limit")
                if step == 600:
                    success_600 = bool(env.last_eval is not None and env.last_eval.success_now and stop is None)
                if res.info.get("protective_stop") is not None:
                    stop = res.info["protective_stop"]
                    break
                if step >= _W["steps"]:
                    break
            if stop is not None:
                break
        if pert is not None:
            pert.restore(cell)
        ev = cell.evaluation()
        final_ok = bool(ev.success_now) and stop is None
        info = res.info if res is not None else {}
        goals = [{"part": g.goal.part, "seat": g.goal.seat or f"on:{g.goal.on}", "met": bool(g.met),
                  "distance": round(float(g.distance), 4)} for g in ev.goals]
        ctrl = pol.ctrl
        teacher = ctrl.teacher if ctrl is not None else None
        if stop is not None:
            end_reason = "protective_stop"
        elif first_success is not None:
            end_reason = "done"
        else:
            end_reason = "step_limit"
        a = np.asarray(act_ms) if act_ms else np.zeros(1)
        return {
            "task": task, "seed": seed, "cond": cond, "end_reason": end_reason, "protective_stop": stop,
            # sim-judge view: success at the first completed hold (what the leaderboard scores)
            "success": first_success is not None,
            "first_success_step": first_success, "points": round(points_first if first_success else
                                                                  float(info.get("score", 0.0)), 3),
            "quality": quality_first, "quality_limit": limit_first,
            # real-arm view: every step plays, scored on the final state
            "success_600": success_600 if success_600 is not None else (final_ok if step < 600 else None),
            "final_success": final_ok, "success_lost": first_success is not None and not final_ok,
            "final_points": round(float(info.get("score", 0.0)), 3), "steps": step,
            "track_peak_rad": round(track_peak, 4), "track_peak_step": track_peak_step,
            "act_ms_mean": round(float(a.mean()), 2), "act_ms_p99": round(float(np.percentile(a, 99)), 1),
            "act_ms_max": round(float(a.max()), 1), "act_calls": int(len(act_ms)),
            "act_over_100ms": int((a > 100).sum()), "act_first_ms": round(float(a[0]), 1),
            "safety_peaks": {k: round(v, 2) for k, v in peaks.items()},
            "safety_over": [k for k, v in peaks.items() if v > SAFETY_NOTICE[k]],
            "platform": getattr(teacher, "platform", None), "grip_force": force_info, "goals": goals,
            "policy_errors": pol.errors, "plan_notes": pol.plan_notes,
            "planned": [(g.part, g.seat, g.on) for g in (pol._goals or [])],
            "events": (teacher.trace.events[-12:] if teacher is not None else []),
            "events_head": (teacher.trace.events[:6] if teacher is not None else []),
            "wall_s": round(time.time() - t0, 1),
        }
    except Exception as exc:  # noqa: BLE001
        return {"task": task, "seed": seed, "cond": cond, "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc()[-2000:], "points": 0.0, "success": False, "steps": 0}
    finally:
        if restore_force is not None:
            restore_force()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="real", choices=sorted(CONDITIONS))
    ap.add_argument("--tasks", default="bolt_to_tray,bolt_and_nut_to_fixture")
    ap.add_argument("--seeds", default="2200-2201")
    ap.add_argument("--room", default="real_cell")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from eval_fastener import parse_seeds
    jobs = [(t, s, a.cond) for t in a.tasks.split(",") for s in parse_seeds(a.seeds)]
    if len(jobs) > 8:
        raise SystemExit("local runs are capped at 8 episodes: use tools/modal_real_arm.py")
    _init(a.room, a.steps)
    rows = []
    for j in jobs:
        r = run_one(j)
        rows.append(r)
        print(json.dumps({k: r.get(k) for k in ("task", "seed", "cond", "success", "first_success_step", "points",
                                                  "final_success", "track_peak_rad", "act_ms_max", "platform",
                                                  "error")}), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1, default=str))


if __name__ == "__main__":
    main()
