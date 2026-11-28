"""Eval only: per-step belief-vs-truth trace of the grasp target through approach -> hover re-look -> descend -> close
(camera path, the judge-time package). Diagnoses "closes 8+ mm from a small part" loops.

    RC_ENGINE=... RC_WEIGHTS_DIR=... python tools/trace_grasp.py --pack configs/sweep/b2_standins --profile wide \
        --task v4_22_over_washer_m20_bore_m16 --seed 41076 --max-steps 600 --out /tmp/trace.json

A row is written whenever the teacher's phase changes, the target's estimate (pos / kit / stamp) changes, or
perception logs something (relook, relook_nomatch, full ...). Each row: phase, target name, its estimate (kit, cls,
xy, stamp, conf), teacher.pose(target) xy (what the arm aims at), the live site xy, and the nearest TRUE parts of
the same shape (kit, xy, distance to the estimate and to the live site). At close also: the live site vs the true
part (where the fingers really closed).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "tools"), str(ROOT / "submission" / "teacher")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _truth(cell, shape: str, xy, base):
    import numpy as np
    env = cell.env
    out = []
    for n in env.part_body:
        kit = env._parts[n].part.part_id
        if not kit.startswith(shape):
            continue
        tp, tR = env.part_pose(n)
        tp = np.asarray(tp, float) - base
        out.append({"n": n, "kit": kit, "xy": [round(float(tp[0]), 4), round(float(tp[1]), 4)],
                    "z": round(float(tp[2]), 4), "axz": round(float(np.asarray(tR)[2, 2]), 2),
                    "d_mm": round(1000 * float(np.linalg.norm(tp[:2] - np.asarray(xy)[:2])), 1)})
    return sorted(out, key=lambda r: r["d_mm"])[:3]


def _robot_contacts(env):
    """Body-name pairs in contact that involve a robot/gripper body (not part-part, part-table, part-fixture)."""
    import mujoco
    m, d = env.model, env.data
    parts = set(getattr(env, "part_body", {}) or {})
    out = set()
    for i in range(int(d.ncon)):
        c = d.contact[i]
        b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom1])) or "?"
        b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom2])) or "?"
        g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1)) or str(int(c.geom1))
        g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2)) or str(int(c.geom2))
        envish = lambda b: b in parts or b in ("world", "table", "?") or b.startswith(("fixture", "clutter", "tray"))  # noqa: E731
        if envish(b1) and envish(b2):
            continue
        out.add(f"{b1}/{g1}~{b2}/{g2}")
    return sorted(out)[:12]


def trace(job, max_steps: int, every: bool = False) -> dict:
    import numpy as np
    import eval_teacher_submission as m
    from eval_fastener import _actions
    from policy.teacher import TeacherPolicy
    from rc.common.types import obs_to_envelope
    task, seed = job
    cell = m._W["cell"]
    pol = TeacherPolicy()
    pol.load()
    if m._W.get("profile"):
        cell._get(task).profile = m._W["profile"]
    obs = cell.reset(task, seed, nudge=False)
    env = cell.env
    try:
        base = np.asarray(env.data.xpos[env.model.body("base_link").id], float)
    except Exception:  # noqa: BLE001
        base = np.zeros(3)
    eid = f"{task}-{seed}-p"
    rows, last_key, nlog = [], None, 0
    step, res = 0, None
    step0 = None
    while step < min(max_steps, cell.episode_length):
        env_d = obs_to_envelope(obs, eid, cameras=("wrist", "left", "right"), goal_camera="goal")
        acts = _actions(pol.act(env_d))
        est = getattr(pol._perception, "_EST", None)
        t = pol.ctrl.teacher if pol.ctrl is not None else None
        if t is not None and step0 is None and pol.state is not None:
            step0 = {k: {"kit": v.kit_id, "cls": v.cls(), "xy": [round(float(v.pos[0]), 4), round(float(v.pos[1]), 4)],
                         "conf": round(float(v.confidence), 3), "truth": _truth(cell, v.kit_id.split("_")[0], v.pos, base)[:1]}
                     for k, v in pol.state.parts.items()}
        new_logs = []
        if est is not None and len(est.log) > nlog:
            new_logs = est.log[nlog:]
            nlog = len(est.log)
        if t is not None:
            phase = t.phase or ""
            name = phase.partition(":")[2]
            ps = pol.state.parts.get(name) if pol.state is not None else None
            key = (phase, None if ps is None else (round(float(ps.pos[0]), 4), round(float(ps.pos[1]), 4), ps.kit_id,
                                                    ps.stamp))
            if every or key != last_key or new_logs:
                last_key = key
                r = {"step": step, "phase": phase, "logs": new_logs}
                if any(l.get("kind") in ("full", "release_unseen", "rematched_moved", "rematched_shape") for l in new_logs) \
                        and pol.state is not None:
                    r["parts"] = {k: [v.kit_id, round(float(v.pos[0]), 3), round(float(v.pos[1]), 3),
                                      round(float(v.pos[2]), 3), v.stamp, round(float(v.confidence), 2)]
                                  for k, v in pol.state.parts.items()}
                site = np.asarray(t.r.site_live()[0], float)
                r["site_xy"] = [round(float(site[0]), 4), round(float(site[1]), 4), round(float(site[2]), 4)]
                try:
                    sc = np.asarray(t.site_cmd()[0], float)
                    r["cmd_xy"] = [round(float(sc[0]), 4), round(float(sc[1]), 4), round(float(sc[2]), 4)]
                    r["grip"] = round(float(t.r.gap()), 4)
                except Exception:  # noqa: BLE001
                    pass
                if ps is not None:
                    r["est"] = {"kit": ps.kit_id, "cls": ps.cls(), "xy": [round(float(ps.pos[0]), 4), round(float(ps.pos[1]), 4)],
                                "stamp": ps.stamp, "conf": round(float(ps.confidence), 3)}
                    try:
                        ap = np.asarray(t.pose(name)[0], float)
                        r["aim_xy"] = [round(float(ap[0]), 4), round(float(ap[1]), 4)]
                    except Exception as exc:  # noqa: BLE001
                        r["aim_err"] = repr(exc)
                    tr = _truth(cell, ps.shape, ps.pos, base)
                    r["truth"] = tr
                    if tr:
                        txy = np.array(tr[0]["xy"])
                        r["site_to_truth_mm"] = round(1000 * float(np.linalg.norm(site[:2] - txy)), 1)
                if phase.startswith(("descend", "close")):
                    r["contacts"] = _robot_contacts(env)
                rows.append(r)
        for a in acts:
            res = m._official_step(cell, a)
            obs, step = res.obs, step + 1
            if res.done:
                break
        if res is not None and res.done:
            break
    t = pol.ctrl.teacher if pol.ctrl is not None else None
    goals = []
    try:
        ev = cell.evaluation()
        for g in ev.goals:
            sn = g.goal.seat
            se = None
            if sn and pol.state is not None and sn in pol.state.seats and sn in env.seats:
                d = np.asarray(pol.state.seats[sn].xy, float) - np.asarray(env.seats[sn].xy, float)
                se = [round(1000 * float(d[0]), 1), round(1000 * float(d[1]), 1)]
            goals.append({"part": g.goal.part, "seat": sn or f"on:{g.goal.on}", "met": bool(g.met),
                          "distance": round(float(g.distance), 4), "seat_err_mm": se})
    except Exception as exc:  # noqa: BLE001
        goals.append({"error": repr(exc)})
    return {"task": task, "goals": goals, "seed": seed, "steps": step, "points": float(res.info.get("score", 0.0)) if res else 0.0,
            "success": bool(res.success) if res else False, "step0": step0,
            "events": t.trace.events if t is not None else [],
            "truth_all": {n: [env._parts[n].part.part_id] + [round(float(x), 3) for x in (np.asarray(env.part_pose(n)[0]) - base)]
                          for n in env.part_body}, "rows": rows,
            "profile_played": getattr(cell._get(task), "profile", None)}


def main() -> None:
    import eval_teacher_submission as m
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--profile", default="wide")
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--cfg", default="")
    ap.add_argument("--every", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import inspect
    kw = inspect.signature(m._init).parameters.get("profile")
    if kw is not None and kw.kind == inspect.Parameter.KEYWORD_ONLY:     # #120 harness: profile "eval" | "public"
        m._init("perception", a.pack, True, "official", False, a.cfg, profile={"wide": "eval"}.get(a.profile, a.profile))
    else:                                                                 # older harness: profile "wide" | "public"
        m._init("perception", a.pack, True, "official", False, a.cfg, a.profile)
    t0 = time.time()
    out = trace((a.task, a.seed), a.max_steps, a.every)
    out["wall_s"] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(f"{a.task} s{a.seed}: {out['points']:.1f} pts, {out['steps']} steps, {out['wall_s']} s -> {a.out}")


if __name__ == "__main__":
    main()
