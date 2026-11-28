"""Score the judge-time teacher package (`submission/teacher`, `policy.teacher:TeacherPolicy`) in-process, through
the same request envelope and action boundary as the judge, with a chosen state source:

    --state truth       eval only: FastenerState from simulator truth (measures the judge-time plumbing:
                        NumPy arm, proprio-only robot I/O, approximate collisions; should match the sim teacher)
    --state truth-planner  truth parts and seats, goals from the package's planner on the instruction
    --state perception  the package's own `ghost.perception.estimate` (the real submission path)

    python tools/eval_teacher_submission.py --state truth --seeds 0-7 --workers 3
    python tools/eval_teacher_submission.py --state truth --pack configs/fastener_tasks --tasks all --seeds 0-3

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

MAX_WORKERS = 3
_W: dict = {}


def _official_step(cell, action):
    """TabletopCell.step without the adapter's 0.05 rad clip (rc/common/types.MAX_JOINT_DELTA): the engine itself
    then applies the official per-joint limits and the 1.5 m/s TCP/elbow scaling, as the judged runner does."""
    from rc.common.types import StepResult
    r = cell.env.step(cell._EngineDelta([float(v) for v in action.values], float(action.gripper)))
    cell.last = r
    cell._obs = cell._to_obs(r.obs, int(cell.env.step_count))
    info = {"score": float(r.score), "quality": float(r.quality or 0.0), "quality_limit": r.quality_limit}
    return StepResult(cell._obs, bool(r.success), bool(r.done), info)


def _init(state: str, pack: str, render: bool, limits: str = "official") -> None:
    from eval_fastener import limit_threads
    limit_threads()
    from rc.sim.tabletop_env import TabletopCell
    if pack:
        from tools.fastener_pack import register_pack
        register_pack(pack)
    _W["cell"] = TabletopCell(render=render)
    _W["state"] = state
    _W["limits"] = limits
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


def run_one(job: tuple) -> dict:
    task, seed, nudge = job
    from eval_fastener import _actions
    from policy.teacher import TeacherPolicy
    from rc.common.types import JointDelta, obs_to_envelope
    cell = _W["cell"]
    t0 = time.time()
    try:
        pol = TeacherPolicy()
        pol.load()
        obs = cell.reset(task, seed, nudge=nudge)
        if _W["state"] in ("truth", "truth-planner"):
            tp = _TruthPerception(cell, plan=_W["state"] == "truth-planner")
            tp.start()
            pol._perception = tp
        eid = f"{task}-{seed}-{'n' if nudge else 'p'}"
        step, res, act_s = 0, None, 0.0
        cams = ("wrist", "left", "right") if cell.render else ()
        while step < cell.episode_length:
            env_d = obs_to_envelope(obs, eid, cameras=cams, goal_camera="goal" if cell.render else None)
            t1 = time.perf_counter()
            acts = _actions(pol.act(env_d))
            act_s += time.perf_counter() - t1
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
        return {"task": task, "seed": seed, "nudge": nudge, "success": bool(res.success) if res else False,
                "points": round(float(info.get("score", 0.0)), 3), "quality": info.get("quality"),
                "steps": step, "act_ms_mean": round(1000 * act_s / max(step, 1), 2), "goals": goals,
                "policy_errors": pol.errors, "wall_s": round(time.time() - t0, 1), "plan_notes": pol.plan_notes,
                "planned": [(g.part, g.seat, g.on) for g in (pol._goals or [])],
                "events": (ctrl.teacher.trace.events[-6:] if ctrl is not None else [])}
    except Exception as exc:  # noqa: BLE001
        return {"task": task, "seed": seed, "nudge": nudge, "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc()[-1500:], "points": 0.0, "success": False, "steps": 0}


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
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    tasks = a.tasks.split(",")
    if a.pack and tasks == ["all"]:
        from tools.fastener_pack import pack_ids
        tasks = pack_ids(a.pack)
    jobs = [(t, s, a.nudge == "on") for t in tasks for s in parse_seeds(a.seeds)]
    render = a.state == "perception"
    t0 = time.time()
    rows = []
    with get_context("spawn").Pool(max(1, min(a.workers, MAX_WORKERS)), initializer=_init,
                                   initargs=(a.state, a.pack, render, a.limits)) as pool:
        for r in pool.imap_unordered(run_one, jobs):
            rows.append(r)
            g = " ".join(f"{x['part']}->{x['seat']}:{'ok' if x['met'] else x['distance']}" for x in r.get("goals", []))
            print(f"[teacher-sub] {r['task']:26s} s{r['seed']:<3d} {'OK ' if r['success'] else 'no '} {r['points']:6.1f} pts "
                  f"{r.get('steps', 0):4d} st {r.get('act_ms_mean', 0)} ms/act err {r.get('policy_errors', 0)} | {g} "
                  f"{r.get('error', '')}", flush=True)
    for r in rows:
        r.setdefault("quality", None)
        r.setdefault("instruction", "")
    summ = summarise(rows)
    print(json.dumps(summ, indent=1))
    print(f"TOTAL {sum(v['success'] for v in summ.values())}/{len(rows)} in {time.time() - t0:.0f}s")
    out = a.out or f"{os.environ.get('RC_STORE', '/tmp')}/runs/fastener/teacher_sub_{a.state}_{int(time.time())}.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"summary": summ, "episodes": rows, "args": vars(a)}, indent=1, default=str))
    print("wrote", out)


if __name__ == "__main__":
    main()
