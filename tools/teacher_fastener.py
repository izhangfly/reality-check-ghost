"""Privileged-state fastener teacher: evaluate it, or record its episodes as demonstrations.

    # success per task and start state, official engine-v2 points, nudge on (public profile clutter)
    python tools/teacher_fastener.py eval --tasks bolt_to_tray,bolt_and_nut_to_fixture --seeds 100-129 \\
        --workers 2 --out $RC_STORE/runs/fastener/teacher_eval.json

    # demonstrations: episode tars in the public-demo layout (images/{wrist,left,right}/NNNN.jpg, goal.jpg,
    # state.npy, action.npy, metadata.json), importable with rc.data.import_episodes
    python tools/teacher_fastener.py record --tasks bolt_to_tray --seeds 0-49 --workers 2 \\
        --out $RC_STORE/teacher/episodes [--noise 0.01 --noise-prob 0.03]

    # extra tasks (stand-in hidden pack): --pack configs/fastener_tasks
    # perception (Ian's): RC_WEIGHTS_DIR=$RC_STORE/weights/w3joe_perception RC_VLM_LOCAL=$PWD/submission/fastener_v3 \
    #     python tools/teacher_fastener.py eval --state rc.perception.fastener_source:CellPerceptionSource
    # state source: --state truth (default) or --state some.module:factory, where factory(cell) returns a
    # rc.oracle.fastener_state.StateSource (perception). teacher+truth minus teacher+perception = perception cost.

Needs RC_ENGINE (the contestant pack's engine/ folder). The teacher reads true poses: never submit it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MAX_WORKERS = int(os.environ.get("RC_MAX_WORKERS", "2"))


def limit_threads() -> None:
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(k, "1")


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


_CELL = None


def _cell(render: bool, pack: str | None):
    global _CELL
    if _CELL is None:
        limit_threads()
        from rc.sim.tabletop_env import TabletopCell
        if pack:
            sys.path.insert(0, str(Path(pack).resolve().parents[1]))   # the pack's repo root (tools.fastener_pack)
            from tools.fastener_pack import register_pack  # skills agent (branch skills-hidden-coverage)
            register_pack(pack)
        _CELL = TabletopCell(render=render)
    return _CELL


def _job(args: tuple) -> dict:
    task, seed, nudge, mode, out_dir, noise, noise_prob, pack, state, overrides = args
    from rc.oracle.fastener_teacher import TeacherConfig, run_episode
    cfg = TeacherConfig(noise_std=noise, noise_prob=noise_prob, **overrides)
    source = "truth"
    if state == "truth+planner":
        from rc.oracle.fastener_state import TruthSource
        source = lambda cell: TruthSource(cell, goals_from="planner")  # noqa: E731
    elif state and state.startswith("noisy"):
        from rc.oracle.fastener_noisy import factory
        bits = state.split(":")
        over = dict(kv.split("=", 1) for kv in bits[2].split(",") if kv) if len(bits) > 2 else {}
        source = factory(float(bits[1]) if len(bits) > 1 else 1.0, **over)
    elif state and state != "truth":
        import importlib
        mod, attr = state.split(":")
        source = getattr(importlib.import_module(mod), attr)
    cell = _cell(render=(mode == "record" or (state not in ("truth", "truth+planner") and not state.startswith("noisy"))),
                 pack=pack)
    rec = None
    if mode == "record":
        from rc.oracle.fastener_record import TarRecorder
        rec = TarRecorder(Path(out_dir), keep_failures=False)
    try:
        r = run_episode(cell, task, seed, nudge=nudge, cfg=cfg, recorder=rec, source=source)
        r["state_source"] = state or "truth"
        return r
    except Exception as exc:  # noqa: BLE001
        return {"task": task, "seed": seed, "success": False, "score": 0.0, "error": f"{type(exc).__name__}: {exc}",
                "start_state": {}, "steps": 0}


def summarise(rows: list[dict]) -> dict:
    out: dict = {}
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)
    for task, rs in sorted(by_task.items()):
        n = len(rs)
        ok = sum(r["success"] for r in rs)
        per_state = defaultdict(lambda: [0, 0])
        for r in rs:
            for part, st in (r.get("start_state") or {}).items():
                key = f"{part}:{st}"
                per_state[key][1] += 1
                gp = r.get("goal_parts") or []
                met = r.get("goals_met") or []
                if part in gp and met[gp.index(part)]:
                    per_state[key][0] += 1
        out[task] = {
            "n": n, "success": ok, "rate": round(ok / max(n, 1), 3),
            "mean_score": round(sum(r["score"] for r in rs) / max(n, 1), 2),
            "mean_steps_success": round(sum(r["steps"] for r in rs if r["success"]) / max(ok, 1), 1),
            "mean_quality_success": round(sum(r.get("quality", 0) for r in rs if r["success"]) / max(ok, 1), 3),
            "part_placed_by_start_state": {k: f"{a}/{b}" for k, (a, b) in sorted(per_state.items())},
            "nudged": sum(1 for r in rs if r.get("nudged")),
            "with_clutter": sum(1 for r in rs if r.get("clutter")),
            "failed_seeds": [r["seed"] for r in rs if not r["success"]],
            "errors": sorted({r["error"] for r in rs if r.get("error")})[:5],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=["eval", "record"])
    ap.add_argument("--tasks", default="bolt_to_tray,bolt_and_nut_to_fixture")
    ap.add_argument("--seeds", default="100-119")
    ap.add_argument("--no-nudge", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="")
    ap.add_argument("--noise", type=float, default=0.0, help="record: joint-delta noise std (rad) in bursts")
    ap.add_argument("--noise-prob", type=float, default=0.0, help="record: chance per step a noise burst starts")
    ap.add_argument("--pack", default="", help="folder of extra task JSONs (stand-in hidden tasks)")
    ap.add_argument("--cfg", default="", help="TeacherConfig overrides, e.g. v_fine=0.09,carry_frac=0.7")
    ap.add_argument("--state", default="truth",
                    help="truth | truth+planner (goals from rc.planner) | noisy[:scale] (truth degraded like perception) | "
                         "module:factory(cell)->StateSource")
    a = ap.parse_args()
    workers = max(1, min(a.workers, MAX_WORKERS))
    tasks = [t for t in a.tasks.split(",") if t]
    if a.pack and tasks == ["all"]:
        tasks = sorted(json.loads(p.read_text())["task_id"] for p in Path(a.pack).glob("*.json"))
    seeds = parse_seeds(a.seeds)
    overrides = {k: (int(v) if v.lstrip("-").isdigit() else float(v))
                 for k, v in (kv.split("=") for kv in a.cfg.split(",") if kv)}
    store = os.environ.get("RC_STORE", "")
    out = a.out or (f"{store}/runs/fastener/teacher_{a.mode}_{int(time.time())}.json" if a.mode == "eval"
                    else f"{store}/teacher/episodes")
    jobs = [(t, s, not a.no_nudge, a.mode, out, a.noise, a.noise_prob, a.pack or None, a.state, overrides)
            for t in tasks for s in seeds]
    t0 = time.time()
    rows = []
    with get_context("spawn").Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_job, jobs, chunksize=1)):
            rows.append(r)
            print(f"[{i + 1}/{len(jobs)}] {r['task']} seed {r['seed']}: {'OK ' if r['success'] else 'FAIL'} "
                  f"{r['score']:.1f} pts {r['steps']} steps {r.get('start_state')} {r.get('error') or ''}",
                  flush=True)
    rows.sort(key=lambda r: (r["task"], r["seed"]))
    summary = summarise(rows)
    print(json.dumps(summary, indent=1))
    print(f"{len(rows)} episodes in {time.time() - t0:.0f}s")
    if a.mode == "eval":
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps({"summary": summary, "rows": rows,
                                         "args": vars(a)}, indent=1, default=str))
        print("wrote", out)


if __name__ == "__main__":
    main()
