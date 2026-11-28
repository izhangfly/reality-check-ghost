"""Planner accuracy on true part lists: public tasks plus a stand-in pack, many seeds (instruction varies per seed).

For each episode: reset (no rendering), list the true parts (kit, shape, position, material), run
rc.planner.fastener_planner.plan on the episode's instruction, and compare with the engine's own goals
(part -> seat, or part on part), including order for ordered tasks. Single process, no rendering: light.

    python tools/test_planner_fastener.py --seeds 0-39 --pack configs/fastener_tasks
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))


def truth_parts(env) -> tuple[list[dict], list[str]]:
    e = env.env
    parts, names = [], []
    for name, tp in e._parts.items():
        pos, _ = e.part_pose(name)
        if pos[2] < -0.1:
            continue
        parts.append({"kit": tp.part.part_id, "shape": tp.part.shape, "pos": tuple(float(x) for x in pos),
                      "material": getattr(e, "materials", {}).get(name), "confidence": 1.0})
        names.append(name)
    return parts, names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-29")
    ap.add_argument("--pack", default="", help="folder of extra task JSONs (tools/fastener_pack.py format)")
    ap.add_argument("--pack-tools", default="", help="folder holding fastener_pack.py if it isn't in tools/")
    ap.add_argument("--show", type=int, default=12, help="print this many failures")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from eval_fastener import parse_seeds
    from rc.planner.fastener_planner import plan
    from rc.sim.tabletop_env import TabletopCell

    tasks = ["bolt_to_tray", "bolt_and_nut_to_fixture"]
    if a.pack:
        if a.pack_tools:
            sys.path.insert(0, a.pack_tools)
        from fastener_pack import register_pack
        tasks += register_pack(a.pack)
    env = TabletopCell(render=False)
    stats = collections.defaultdict(lambda: [0, 0])
    fails = []
    for task in tasks:
        for seed in parse_seeds(a.seeds):
            env.reset(task, seed)
            parts, names = truth_parts(env)
            seats = {k: (s.xy[0], s.xy[1], s.top_z) for k, s in env.env.seats.items()}
            instr = env.observe().instruction
            truth = []
            for g in env.env.task.goals:
                dest = g.seat if g.seat else (f"on:{g.on}" if g.on else "?")
                truth.append((g.part, dest))
            ordered = bool(getattr(env.env.task, "ordered", False))
            p = plan(instr, parts, seats)
            got = []
            for g in p.goals:
                dest = g.dest
                if dest.startswith("on:"):
                    dest = "on:" + names[int(dest.split(":")[1])]
                elif dest.startswith("over:"):
                    dest = dest.split(":", 1)[1]
                elif dest.startswith("through:"):
                    dest = dest.split(":")[1]
                got.append((names[g.part], dest))
            ok = sorted(got) == sorted(truth) and (not ordered or got == truth)
            stats[task][0] += ok
            stats[task][1] += 1
            if not ok:
                fails.append({"task": task, "seed": seed, "instruction": instr, "truth": truth, "got": got,
                              "notes": p.notes, "parts": [(n, q["kit"], q["material"]) for n, q in zip(names, parts)]})
    tot = [sum(v[0] for v in stats.values()), sum(v[1] for v in stats.values())]
    for task, (k, n) in stats.items():
        print(f"{task:30s} {k:3d}/{n:<3d}")
    print(f"{'TOTAL':30s} {tot[0]:3d}/{tot[1]}")
    for f in fails[: a.show]:
        print(json.dumps(f))
    if a.out:
        Path(a.out).write_text(json.dumps({"stats": dict(stats), "fails": fails}, indent=1))


if __name__ == "__main__":
    main()
