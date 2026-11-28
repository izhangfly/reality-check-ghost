"""Teacher skills driven by camera perception (rc.perception.fastener_source) instead of truth, in the simulator.

Needs the teacher modules (rc.oracle.fastener_*) on the path: run from a checkout that has them (the teacher branch
or main once merged). Measures exactly what perception costs: compare with the same seeds under --state truth.

    RC_VLM_LOCAL=submission/fastener_v3 RC_WEIGHTS_DIR=$RC_STORE/weights/w3joe_perception RC_CELL=pack \
        python tools/eval_teacher_perception.py --seeds 100-103 --workers 2 --out $RC_STORE/runs/fastener/tp.json
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))


def one(job):
    task, seed, state = job
    from eval_fastener import limit_threads
    limit_threads()
    from rc.oracle.fastener_sim import run_episode
    from rc.sim.tabletop_env import TabletopCell
    srcs = []
    if state == "truth":
        r = run_episode(TabletopCell(), task, seed)
        log = []
    else:
        from rc.perception.fastener_source import CellPerceptionSource

        def mk(cell):
            s = CellPerceptionSource(cell)
            srcs.append(s)
            return s
        r = run_episode(TabletopCell(), task, seed, source=mk)
        log = srcs[0].est.log if srcs else []
    return {k: r.get(k) for k in ("task", "seed", "success", "score", "steps", "error", "start_state")} | {
        "events": r.get("events", [])[-6:], "plan": next((x for x in log if x["kind"] == "plan"), None),
        "relooks": [x for x in log if x["kind"].startswith("relook")][:8]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="bolt_to_tray,bolt_and_nut_to_fixture")
    ap.add_argument("--seeds", default="100-103")
    ap.add_argument("--state", default="perception", choices=["perception", "truth"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from eval_fastener import MAX_WORKERS, parse_seeds
    jobs = [(t, s, a.state) for t in a.tasks.split(",") for s in parse_seeds(a.seeds)]
    with get_context("spawn").Pool(min(a.workers, MAX_WORKERS)) as pool:
        res = list(pool.imap_unordered(one, jobs))
    for r in sorted(res, key=lambda r: (r["task"], r["seed"])):
        print(f"{r['task'][:14]:14s} s{r['seed']} {'OK ' if r['success'] else 'no '} {r['score']:6.1f} steps {r['steps']:4d} "
              f"start {r['start_state']} err {r['error']}")
        if r["plan"]:
            print("     plan", r["plan"]["goals"], "| relooks", [(x['kind'], x.get('moved_m')) for x in r["relooks"]])
        print("     events", r["events"][-3:])
    ok = sum(bool(r["success"]) for r in res)
    print(f"\nteacher + {a.state}: {ok}/{len(res)}, mean points {sum(r['score'] for r in res) / len(res):.1f}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
