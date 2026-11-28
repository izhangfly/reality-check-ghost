"""Score a fastener policy on the official engine, in-process, in parallel (CPU only; no GPU needed).

The policy is any object with load() and act(obs_dict) -> action dict (the contract v0 `Policy` shape), built by
a factory "module:callable" importable from --policy-path. Each worker builds its own engine and policy.
Points are the engine's own (engine-v2), so they match the judged scorer for the same seed and actions.

    python tools/eval_fastener.py --policy-path $RC_STORE/org/rc-qwen-visionik-policy \
        --factory vlm_local.policy:VLMPolicy --seeds 0-19 --workers 4 --out $RC_STORE/runs/fastener/ref_main.json
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
import traceback
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def parse_seeds(s: str) -> list[int]:
    out: list[int] = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out



def limit_threads() -> None:
    """One BLAS/OpenMP/torch thread per worker and low priority: Ian's 16 GB Mac froze on 28 Nov when ten workers
    each spawned a full thread pool (load 100+, swap full). Call at the top of every worker initialiser."""
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    try:
        os.nice(10)
    except OSError:
        pass
    if "torch" in sys.modules:          # never import torch just for this: env vars above cover later imports
        try:
            sys.modules["torch"].set_num_threads(1)
        except Exception:  # noqa: BLE001
            pass


MAX_WORKERS = 3


def memory_ok(min_free_pct: int = 20) -> bool:
    """False when macOS reports less than min_free_pct% memory free (memory_pressure); True elsewhere or on error.
    Long jobs call it between items and pause instead of pushing the Mac into swap (it rebooted twice on 28 Nov)."""
    import subprocess
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=10).stdout
        pct = int(out.strip().splitlines()[-1].split(":")[-1].strip().rstrip("%"))
        return pct >= min_free_pct
    except Exception:  # noqa: BLE001
        return True   # hard cap for this Mac (16 GB, 10 cores); each worker holds an engine, renderers and a detector

_W: dict = {}


def _init(policy_path: str, factory: str, env_kw: dict, truth: bool = False) -> None:
    limit_threads()
    os.environ.setdefault("PYTHONHASHSEED", "0")
    _W["truth"] = truth
    if policy_path and policy_path not in sys.path:
        sys.path.insert(0, policy_path)
    from rc.sim.tabletop_env import TabletopCell
    mod, _, attr = factory.partition(":")
    _W["make"] = getattr(importlib.import_module(mod), attr)
    _W["env"] = TabletopCell(**env_kw)


def _actions(reply: dict) -> list:
    from rc.common.types import JointDelta
    a = reply.get("action", reply)
    items = a["actions"] if a.get("type") == "action_chunk" else [a]
    return [JointDelta(tuple(float(x) for x in it["values"]), float(it["gripper"])) for it in items]


def truth_parts(env):
    """Simulator truth in the reference policy's terms: [(kit_id, shape, pos, axis, pose)], (x, y, yaw)."""
    e = env.env
    out = []
    for name, tp in e._parts.items():
        pos, quat = e.part_pose(name)
        pos = np.asarray(pos, float)
        if pos[2] < -0.1:
            continue
        q = np.asarray(quat, float)
        if q.shape == (3, 3) or q.size == 9:      # part_pose returns a rotation matrix
            R = q.reshape(3, 3)
        else:
            w, x, y, z = [float(v) for v in q]
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                          [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                          [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        shape = tp.part.shape
        if shape == "bolt":
            axis = R[:, 0]                      # engine bolts: local +x runs tip -> head
            tilt = abs(axis[2])
            pose = "standing" if tilt > 0.9 else ("leaning" if tilt > 0.25 else "lying")
        else:
            axis = R[:, 2]                      # nut / washer: hole axis
            pose = "lying" if abs(axis[2]) > 0.7 else "on_edge"
        out.append((tp.part.part_id, shape, pos, axis, pose))
    fp = e.fixture_pose
    return out, (fp.x, fp.y, fp.yaw)


def run_one(job: tuple[str, int, bool]) -> dict:
    task, seed, nudge = job
    from rc.common.types import obs_to_envelope
    env = _W["env"]
    t0 = time.time()
    try:
        pol = _W["make"]()
        pol.load()
        if _W.get("truth"):
            pol.truth_fn = lambda: truth_parts(env)
        obs = env.reset(task, seed, nudge=nudge)
        eid = f"{task}-{seed}-{'n' if nudge else 'p'}"
        step, res, act_s, calls, held = 0, None, 0.0, 0, 0
        while step < env.episode_length:
            env_d = obs_to_envelope(obs, eid, cameras=("wrist", "left", "right"), goal_camera="goal")
            t1 = time.perf_counter()
            try:
                reply = pol.act(env_d)
                acts = _actions(reply)
            except Exception as exc:  # noqa: BLE001  a policy error holds one step, like the judged runner
                acts, held = [], held + 1
                if held <= 2:
                    print(f"[eval] {eid} step {step}: {type(exc).__name__}: {exc}", flush=True)
            act_s += time.perf_counter() - t1
            calls += 1
            if not acts:
                from rc.common.types import JointDelta
                acts = [JointDelta((0.0,) * 6, float(obs.proprio.gripper))]
            for a in acts:
                res = env.step(a)
                obs, step = res.obs, step + 1
                if res.done:
                    break
            if res is not None and res.done:
                break
        ev = env.evaluation()
        info = res.info if res is not None else {}
        goals = [{"part": g.goal.part, "seat": g.goal.seat, "met": bool(g.met), "distance": round(float(g.distance), 4),
                  "quality": round(float(g.quality), 3), "limit": g.quality_limit, "wrong_seat": g.wrong_seat}
                 for g in ev.goals]
        return {"task": task, "seed": seed, "nudge": nudge, "success": bool(res.success) if res else False,
                "points": round(float(info.get("score", 0.0)), 3), "quality": info.get("quality"),
                "quality_limit": info.get("quality_limit"), "steps": step, "calls": calls,
                "act_s": round(act_s, 2), "wall_s": round(time.time() - t0, 1), "goals": goals,
                "instruction": obs.instruction, "decoys_clear": bool(ev.decoys_clear), "held": held}
    except Exception as exc:  # noqa: BLE001
        return {"task": task, "seed": seed, "nudge": nudge, "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc()[-1500:], "points": 0.0, "success": False}


def summarise(rows: list[dict]) -> dict:
    out = {}
    for task in sorted({r["task"] for r in rows}):
        rs = [r for r in rows if r["task"] == task]
        ok = [r for r in rs if r["success"]]
        out[task] = {"n": len(rs), "success": len(ok), "mean_points": round(float(np.mean([r["points"] for r in rs])), 2),
                     "mean_steps_success": round(float(np.mean([r["steps"] for r in ok])), 1) if ok else None,
                     "mean_quality_success": round(float(np.mean([r["quality"] or 0 for r in ok])), 3) if ok else None,
                     "errors": sum("error" in r for r in rs)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-path", default="", help="folder added to sys.path before importing the factory")
    ap.add_argument("--factory", required=True, help="module:callable returning a policy with load() and act()")
    ap.add_argument("--tasks", default="bolt_to_tray,bolt_and_nut_to_fixture")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--nudge", default="off", choices=["off", "on", "both"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="")
    ap.add_argument("--truth", action="store_true", help="snap perceived parts and fixture to simulator truth")
    a = ap.parse_args()
    nudges = {"off": [False], "on": [True], "both": [False, True]}[a.nudge]
    jobs = [(t, s, n) for n in nudges for t in a.tasks.split(",") for s in parse_seeds(a.seeds)]
    t0 = time.time()
    rows: list[dict] = []
    ctx = get_context("spawn")
    with ctx.Pool(min(a.workers, MAX_WORKERS), initializer=_init, initargs=(a.policy_path, a.factory, {}, a.truth)) as pool:
        for r in pool.imap_unordered(run_one, jobs):
            rows.append(r)
            g = " ".join(f"{x['part']}->{x['seat']}:{'ok' if x['met'] else round(x['distance'], 3)}" for x in r.get("goals", []))
            print(f"[eval] {r['task']:24s} s{r['seed']:<4d} {'N' if r['nudge'] else ' '} "
                  f"{'OK ' if r['success'] else 'no '} {r['points']:6.2f} pts steps {r.get('steps', 0):4d} "
                  f"Q {r.get('quality') or 0:.2f} {r.get('quality_limit') or ''} | {g} {r.get('error', '')}", flush=True)
    summ = summarise(rows)
    total = {"summary": summ, "wall_s": round(time.time() - t0), "jobs": len(jobs), "factory": a.factory,
             "policy_path": a.policy_path, "truth": a.truth, "episodes": sorted(rows, key=lambda r: (r["task"], r["nudge"], r["seed"]))}
    print(json.dumps(summ, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(total, indent=1))


if __name__ == "__main__":
    main()
