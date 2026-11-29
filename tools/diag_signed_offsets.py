"""Signed final offsets (seat frame) of placed parts, teacher package, truth or perception state. Run from a build tree."""
import sys, json, math
from pathlib import Path
from multiprocessing import get_context
import numpy as np
HERE = Path.cwd(); sys.path[:0] = [str(HERE), str(HERE / "tools"), str(HERE / "submission/teacher")]
STATE = sys.argv[1]; PACK = sys.argv[2]; TASKS = sys.argv[3].split(","); SEEDS = range(int(sys.argv[4]), int(sys.argv[5]))

def init():
    import eval_teacher_submission as E
    E._init(STATE, PACK, STATE != "truth", "official")

def job(j):
    import eval_teacher_submission as E
    task, seed = j
    r = E.run_one((task, seed, False))
    e = E._W["cell"].env
    out = []
    for g in e.task.goals:
        if not g.seat or g.seat not in e.seats:
            continue
        s = e.seats[g.seat]
        if s.kind not in ("hole_vertical", "hex_pocket"):
            continue
        p, R = e.part_pose(g.part)
        d = np.asarray(p[:2], float) - np.asarray(s.xy, float)
        c, sn = math.cos(-s.yaw), math.sin(-s.yaw)
        out.append({"kit": e.task.part(g.part).part.part_id, "seat": s.kind, "on": bool(g.on),
                    "dx": round(1000 * (c * d[0] - sn * d[1]), 2), "dy": round(1000 * (sn * d[0] + c * d[1]), 2)})
    return {"task": task, "seed": seed, "success": r.get("success"), "points": r.get("points"), "q": r.get("quality"),
            "offs": out}

if __name__ == "__main__":
    jobs = [(t, s) for t in TASKS for s in SEEDS]
    with get_context("spawn").Pool(3, initializer=init) as pool:
        for r in pool.imap_unordered(job, jobs):
            print(json.dumps(r), flush=True)
