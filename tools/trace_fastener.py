"""Trace one fastener episode: what the controller is doing vs the simulator's truth, plus a filmstrip.

    python tools/trace_fastener.py --task bolt_and_nut_to_fixture --seed 1 --every 25 --film out.jpg
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.environ.get("RC_FASTENER", str(HERE / "submission" / "fastener")))


def where(ctrl) -> str:
    """file:line of the innermost running skill generator."""
    g = getattr(ctrl, "_gen", None) or getattr(ctrl, "gen", None)
    best = ""
    while g is not None and getattr(g, "gi_frame", None) is not None:
        f = g.gi_frame
        best = f"{f.f_code.co_name}:{f.f_lineno}"
        g = getattr(g, "gi_yieldfrom", None)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="bolt_and_nut_to_fixture")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--film", default="")
    ap.add_argument("--nudge", action="store_true")
    ap.add_argument("--max-steps", type=int, default=1200)
    a = ap.parse_args()
    from PIL import Image

    from rc.common.types import JointDelta, obs_to_envelope
    from rc.sim.tabletop_env import TabletopCell
    from vlm_local.policy import VLMPolicy

    env = TabletopCell()
    pol = VLMPolicy()
    pol.load()
    obs = env.reset(a.task, a.seed, nudge=a.nudge)
    pv = env.privileged(masks=False)
    print("instruction:", obs.instruction)
    print("goals:", pv.extra["goals"], "| materials:", {k: v for k, v in pv.extra["materials"].items() if k in pv.objects})
    for n, o in pv.objects.items():
        if not n.startswith("seat:") or n.split(":")[1] in {s for _, s in pv.extra["goals"]}:
            print(f"   {n:14s} pos {np.round(o.pos, 3).tolist()}")
    film, step, res, last_where = [], 0, None, ""
    while step < a.max_steps:
        reply = pol.act(obs_to_envelope(obs, "trace", cameras=("wrist", "left", "right"), goal_camera="goal"))
        act = reply.get("action", reply)
        items = act["actions"] if act.get("type") == "action_chunk" else [act]
        for it in items:
            res = env.step(JointDelta(tuple(it["values"]), it["gripper"]))
            obs, step = res.obs, step + 1
            if res.done:
                break
        ctrl = pol._ctrl
        w = where(ctrl) if ctrl is not None else ""
        if step % a.every == 0 or w != last_where or res.done:
            pvs = env.privileged(masks=False)
            parts = {p: np.round(pvs.objects[p].pos, 3).tolist() for p, _ in pvs.extra["goals"] if p in pvs.objects}
            ev = pvs.extra["evaluation"]
            print(f"{step:5d} {w:42s} ee {np.round(obs.proprio.ee_pos, 3).tolist()} g_cmd {items[-1]['gripper']:.2f} "
                  f"g {obs.proprio.gripper:.2f} | {parts} met {[bool(x.met) for x in ev.goals]}")
            last_where = w
            if a.film and len(film) < 24:
                film.append(np.asarray(Image.fromarray(np.concatenate([obs.images["left"], obs.images["wrist"]], 0)).resize((256, 288))))
        if res.done:
            break
    print("events:", (ctrl.events if ctrl else [])[:40])
    print("result: success", res.success, "points", round(res.info["score"], 2), "steps", step)
    if a.film and film:
        rows = [np.concatenate(film[i:i + 8], 1) for i in range(0, len(film), 8)]
        w = max(r.shape[1] for r in rows)
        rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows]
        Image.fromarray(np.concatenate(rows, 0)).save(a.film, quality=80)


if __name__ == "__main__":
    main()
