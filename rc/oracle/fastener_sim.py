"""Simulator side of the teacher: run one episode on a TabletopCell with a state source (truth by default).

Not judge-safe (imports the engine through TabletopCell). The judge-time package uses only fastener_state,
fastener_geom, fastener_arm and fastener_teacher.
"""
from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np

from .fastener_engine import SimRobot
from .fastener_state import StateSource, TruthSource
from .fastener_teacher import Teacher, TeacherConfig


def run_episode(cell, task_id: str, seed: int, nudge: bool = True, cfg: TeacherConfig | None = None,
                max_steps: int = 1200, recorder: Any = None, stop_on_success: bool = True,
                verbose: bool = False, source: str | Callable[[Any], StateSource] = "truth") -> dict:
    """Run the teacher on `cell` (a TabletopCell) for one seed. Returns success, official score, steps, trace."""
    from rc.common.types import JointDelta

    t0 = time.time()
    obs = cell.reset(task_id, seed, nudge=nudge)
    truth = TruthSource(cell)
    src = truth if source == "truth" else source(cell)
    teacher = Teacher(src, SimRobot(cell.env), cfg, rng=np.random.default_rng(seed + 7919))
    gen = teacher.actions()
    res = None
    error = None
    s0 = truth.observe(0)
    start = {g.part: s0.parts[g.part].cls() for g in s0.goals}
    if recorder is not None:
        recorder.begin(cell, obs, task_id, seed)
    steps = 0
    try:
        for steps in range(1, max_steps + 1):
            dq, g = next(gen)
            res = cell.step(JointDelta(np.asarray(dq, float), float(g)))
            if recorder is not None:
                recorder.add(dq, g, res, teacher.phase, dq_clean=teacher.last_clean)
            if res.done and (stop_on_success or steps >= max_steps):
                break
    except Exception as exc:  # noqa: BLE001  a skill bug ends the episode, recorded as a failure
        import traceback
        error = f"{type(exc).__name__}: {exc}"
        if verbose:
            traceback.print_exc()
    ev = cell.env.evaluate()
    info = res.info if res is not None else {}
    out = {"task": task_id, "seed": seed, "nudge": nudge, "success": bool(res.success) if res else False,
           "score": float(info.get("score", 0.0)), "quality": float(info.get("quality", 0.0)),
           "quality_limit": info.get("quality_limit"), "steps": steps,
           "goals_met": [bool(gs.met) for gs in ev.goals], "goal_parts": [gs.goal.part for gs in ev.goals],
           "start_state": start, "materials": {k: v for k, v in getattr(cell.env, "materials", {}).items() if k in start},
           "clutter": list(cell.env.active_clutter), "nudged": getattr(cell.env, "nudged", None),
           "violations": list(ev.violations), "attempts": dict(teacher.trace.attempts),
           "events": teacher.trace.events[-12:], "error": error, "wall_s": round(time.time() - t0, 2),
           "noise": {"std": teacher.cfg.noise_std, "prob": teacher.cfg.noise_prob, "burst": teacher.cfg.noise_burst}}
    if recorder is not None:
        recorder.end(out)
    return out
