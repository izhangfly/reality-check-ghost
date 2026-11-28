"""Hidden-task coverage: run the privileged teacher on every task of a stand-in pack (truth state) and report which
part x seat combinations fail and why.

    python tools/teacher_coverage_fastener.py --pack configs/fastener_tasks --seeds 0-7 --workers 3 \
        --out $RC_STORE/runs/fastener/coverage_teacher.json
    python tools/teacher_coverage_fastener.py --tasks cov_nut_m36_pocket,cov_washer_on_bolt --seeds 0-7

Per task: success n/N, mean points, failures by start state, per-goal met rate, violations (decoy in a seat,
wrong seat, ...), skill errors and the teacher's last events for failed seeds. Needs RC_ENGINE and the teacher
(`rc/oracle/fastener_teacher.py`, branch B-fastener-teacher until it merges). The teacher reads true poses: this
measures skills and task coverage, not perception.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MAX_WORKERS = int(os.environ.get("RC_MAX_WORKERS", "3"))

_W: dict = {}


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def _init(pack: str) -> None:
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"
    try:
        os.nice(10)
    except OSError:
        pass
    from rc.sim.tabletop_env import TabletopCell
    from tools.fastener_pack import register_pack
    register_pack(pack)
    _W["cell"] = TabletopCell(render=False)


def _job(args: tuple) -> dict:
    task, seed, nudge = args
    from rc.oracle.fastener_teacher import TeacherConfig, run_episode
    cell = _W["cell"]
    try:
        r = run_episode(cell, task, seed, nudge=nudge, cfg=TeacherConfig())
    except Exception as exc:  # noqa: BLE001  a skill crash is a coverage finding, not a tool failure
        import traceback
        r = {"task": task, "seed": seed, "nudge": nudge, "success": False, "score": 0.0, "steps": 0,
             "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-800:], "start_state": {}}
    try:
        ev = cell.evaluation()
        if ev is not None:
            r["goal_detail"] = [{"part": g.goal.part, "seat": g.goal.seat or f"on:{g.goal.on}", "met": bool(g.met),
                                 "distance": round(float(g.distance), 4), "wrong_seat": g.wrong_seat}
                                for g in ev.goals]
            r["decoys_clear"] = bool(ev.decoys_clear)
    except Exception:  # noqa: BLE001
        pass
    return r


def summarise(rows: list[dict]) -> dict:
    out = {}
    by = defaultdict(list)
    for r in rows:
        by[r["task"]].append(r)
    for task, rs in sorted(by.items()):
        n, ok = len(rs), sum(bool(r["success"]) for r in rs)
        goal_met = defaultdict(lambda: [0, 0])
        state_fail = Counter()
        for r in rs:
            for g in r.get("goal_detail") or []:
                k = f"{g['part']}->{g['seat']}"
                goal_met[k][1] += 1
                goal_met[k][0] += int(g["met"])
            if not r["success"]:
                for part, st in (r.get("start_state") or {}).items():
                    state_fail[f"{part}:{st}"] += 1
        fails = [r for r in rs if not r["success"]]
        out[task] = {
            "n": n, "success": ok, "rate": round(ok / max(n, 1), 3),
            "mean_points": round(sum(r.get("score", 0.0) for r in rs) / max(n, 1), 1),
            "mean_steps_success": round(sum(r["steps"] for r in rs if r["success"]) / max(ok, 1), 1) if ok else None,
            "goal_met": {k: f"{a}/{b}" for k, (a, b) in sorted(goal_met.items())},
            "fail_start_states": dict(state_fail),
            "failed_seeds": [r["seed"] for r in fails],
            "decoy_violations": sum(1 for r in rs if r.get("decoys_clear") is False),
            "violations": sorted({str(v) for r in fails for v in (r.get("violations") or [])})[:6],
            "errors": sorted({r["error"] for r in fails if r.get("error")})[:4],
            "last_events": {r["seed"]: (r.get("events") or [])[-4:] for r in fails[:3]},
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pack", default=str(ROOT / "configs" / "fastener_tasks"))
    ap.add_argument("--tasks", default="all", help="comma list of task ids, or 'all' (every task in --pack)")
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--nudge", default="on", choices=["on", "off"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from tools.fastener_pack import pack_ids
    tasks = pack_ids(a.pack) if a.tasks == "all" else [t for t in a.tasks.split(",") if t]
    jobs = [(t, s, a.nudge == "on") for t in tasks for s in parse_seeds(a.seeds)]
    t0 = time.time()
    rows: list[dict] = []
    with get_context("spawn").Pool(max(1, min(a.workers, MAX_WORKERS)), initializer=_init, initargs=(a.pack,)) as pool:
        for i, r in enumerate(pool.imap_unordered(_job, jobs, chunksize=1)):
            rows.append(r)
            g = " ".join(f"{x['part']}->{x['seat']}:{'ok' if x['met'] else x['distance']}" for x in r.get("goal_detail", []))
            print(f"[{i + 1}/{len(jobs)}] {r['task']:26s} s{r['seed']:<3d} {'OK ' if r['success'] else 'no '} "
                  f"{r.get('score', 0):6.1f} pts {r.get('steps', 0):4d} st | {g} {r.get('start_state')} {r.get('error') or ''}",
                  flush=True)
    rows.sort(key=lambda r: (r["task"], r["seed"]))
    summ = summarise(rows)
    print(json.dumps(summ, indent=1, default=str))
    tot = sum(v["success"] for v in summ.values())
    print(f"TOTAL {tot}/{len(rows)} episodes, {len(summ)} tasks, {time.time() - t0:.0f}s")
    out = a.out or f"{os.environ.get('RC_STORE', '/tmp')}/runs/fastener/coverage_teacher_{int(time.time())}.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"summary": summ, "rows": rows, "args": vars(a)}, indent=1, default=str))
    print("wrote", out)


if __name__ == "__main__":
    main()
