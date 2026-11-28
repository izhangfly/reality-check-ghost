"""Perception source vs simulator truth: conventions, step-0 accuracy, goals, and the wrist re-look at hover.

Per scene: reset, Estimator.update at step 0 (JPEG-encoded request, like the runner), match every perceived part to
the true part of the same kit, and report position error, bolt axis direction (cos between R[:,0] and the truth),
nut flat yaw error mod 60 deg, and whether the planned goals equal the engine's. Then move the arm to hover 0.22 m
above each goal part (exact IK, arm teleported, no physics), send a HOVER hint, update, and report the error again.

    RC_VLM_LOCAL=submission/fastener_v3 RC_WEIGHTS_DIR=$RC_STORE/weights/w3joe_perception \
        python tools/test_fastener_source.py --seeds 0-9
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))


def yaw60(a: float) -> float:
    return abs((a + math.pi / 6) % (math.pi / 3) - math.pi / 6)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--tasks", default="bolt_to_tray,bolt_and_nut_to_fixture")
    ap.add_argument("--hover", type=float, default=0.22)
    ap.add_argument("--pack", default="", help="register a stand-in task folder (configs/fastener_tasks); --tasks all = every pack task")
    ap.add_argument("--random-yaw", action="store_true", help="hover with a random gripper yaw (bias rotates with the camera?)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import mujoco

    from eval_fastener import limit_threads, parse_seeds
    limit_threads()
    from rc.common.types import obs_to_envelope
    from rc.perception.fastener_source import Estimator
    from rc.sim.tabletop_env import TabletopCell
    from vlm_local.classical.kinematics import HOME_Q, BoundedDampedIK, down_mat  # type: ignore

    tasks = a.tasks.split(",")
    if a.pack:
        from fastener_pack import register_pack
        ids = register_pack(a.pack)
        if a.tasks == "all":
            tasks = ids
    cell = TabletopCell()
    ik = BoundedDampedIK()
    rows, goal_ok, goal_n, goal_ok_final = [], 0, 0, 0
    for task in tasks:
        for seed in parse_seeds(a.seeds):
            obs = cell.reset(task, seed)
            e = cell.env
            est = Estimator()
            req = obs_to_envelope(obs, "t", cameras=("wrist", "left", "right"), goal_camera="goal")
            req["step"] = 0
            st = est.update(req, 0)
            truth = {}
            for n, tp in e._parts.items():
                p, R = e.part_pose(n)
                if p[2] > -0.1:
                    truth[n] = (tp.part.part_id, tp.part.shape, np.asarray(p, float), np.asarray(R, float).reshape(3, 3))
            # match perceived -> truth (same kit, nearest)
            pmap = {}
            for pn, ps in st.parts.items():
                cands = [(float(np.linalg.norm(t[2][:2] - ps.pos[:2])), tn) for tn, t in truth.items()
                         if t[1] == ps.shape and tn not in pmap.values()]
                if cands:
                    d, tn = min(cands)
                    if d < 0.08:
                        pmap[pn] = tn
            # goals
            want = sorted((g.part, g.seat or "", g.on or "") for g in e.task.goals)
            got = sorted((pmap.get(g.part, "?" + g.part), g.seat, pmap.get(g.on, g.on) if g.on else "") for g in st.goals)
            goal_n += 1
            goal_ok += want == got
            fix_err = float(np.hypot(st.fixture.x - e.fixture_pose.x, st.fixture.y - e.fixture_pose.y))
            for pn, tn in pmap.items():
                ps, (kit, shape, tp, TR) = st.parts[pn], truth[tn]
                r = {"task": task, "seed": seed, "part": tn, "kit_true": kit, "kit_est": ps.kit_id, "pose_est": ps.cls(),
                     "err0_mm": round(1000 * float(np.linalg.norm(ps.pos[:2] - tp[:2])), 1),
                     "dz0_mm": round(1000 * float(ps.pos[2] - tp[2]), 1), "fix_mm": round(1000 * fix_err, 2),
                     "is_goal": tn in {g.part for g in e.task.goals}}
                if shape == "bolt":
                    r["axis_cos0"] = round(float(ps.R[:, 0] @ TR[:, 0]), 3)
                elif shape == "nut":
                    r["yaw60_err0_deg"] = round(math.degrees(yaw60(ps.yaw - math.atan2(TR[1, 0], TR[0, 0]))), 1)
                rows.append(r)
            # wrist re-look above each goal part (steps only increase: a smaller step means a new episode)
            k_step = 0
            for g in e.task.goals:
                pn = next((k for k, v in pmap.items() if v == g.part), None)
                if pn is None:
                    continue
                tp = truth[g.part][2]
                ps = st.parts[pn]
                target = np.array([ps.pos[0], ps.pos[1], ps.pos[2] + a.hover])
                gyaw = float(np.random.default_rng(seed * 13 + k_step).uniform(-math.pi, math.pi)) if a.random_yaw else 0.0
                q = ik.solve(target, down_mat(gyaw), np.asarray(HOME_Q, float)).q
                e.data.qpos[:6] = q
                mujoco.mj_forward(e.model, e.data)
                raw = e._obs()
                k_step += 1
                o2 = cell._to_obs(raw, k_step)
                req2 = obs_to_envelope(o2, "t", cameras=("wrist", "left", "right"), goal_camera="goal")
                req2["step"] = k_step
                est.hint("hover", pn, k_step)
                st2 = est.update(req2, k_step)
                p2 = st2.parts[pn]
                rr = next(x for x in rows if x["task"] == task and x["seed"] == seed and x["part"] == g.part)
                rr["err_relook_mm"] = round(1000 * float(np.linalg.norm(p2.pos[:2] - tp[:2])), 1)
                # follow-up look: re-aim 0.14 m above the corrected estimate, as the teacher does on its way down
                target2 = np.array([p2.pos[0], p2.pos[1], p2.pos[2] + 0.14])
                q2 = ik.solve(target2, down_mat(gyaw), q).q
                e.data.qpos[:6] = q2
                mujoco.mj_forward(e.model, e.data)
                k_step += est.followup_steps
                o3 = cell._to_obs(e._obs(), k_step)
                req3 = obs_to_envelope(o3, "t", cameras=("wrist", "left", "right"), goal_camera="goal")
                req3["step"] = k_step
                st3 = est.update(req3, k_step)
                p3 = st3.parts[pn]
                rr["err_follow_mm"] = round(1000 * float(np.linalg.norm(p3.pos[:2] - tp[:2])), 1)
                # signed error in the wrist camera frame (x right, y up in the image) for bias analysis
                ci = e.model.camera("wrist").id
                Rc = np.asarray(e.data.cam_xmat[ci]).reshape(3, 3)
                de = Rc.T @ np.array([p3.pos[0] - tp[0], p3.pos[1] - tp[1], 0.0])
                rr["cam_dx_mm"], rr["cam_dy_mm"] = round(1000 * float(de[0]), 1), round(1000 * float(de[1]), 1)
                if truth[g.part][1] == "bolt":
                    ax = truth[g.part][3][:, 0][:2]
                    if np.linalg.norm(ax) > 0.3:
                        ax = ax / np.linalg.norm(ax)
                        de2 = np.array([p3.pos[0] - tp[0], p3.pos[1] - tp[1]])
                        rr["along_mm"] = round(1000 * float(de2 @ ax), 1)            # + toward the head
                        rr["across_mm"] = round(1000 * float(de2 @ np.array([-ax[1], ax[0]])), 1)
                if truth[g.part][1] == "nut":
                    TR = truth[g.part][3]
                    rr["yaw60_err_follow_deg"] = round(math.degrees(yaw60(p3.yaw - math.atan2(TR[1, 0], TR[0, 0]))), 1)
                if truth[g.part][1] == "bolt":
                    rr["axis_cos_relook"] = round(float(p2.R[:, 0] @ truth[g.part][3][:, 0]), 3)
                elif truth[g.part][1] == "nut":
                    TR = truth[g.part][3]
                    rr["yaw60_err_relook_deg"] = round(math.degrees(yaw60(p2.yaw - math.atan2(TR[1, 0], TR[0, 0]))), 1)
                rr["relook_log"] = est.log[-1]
            # goals after the wrist looks (sizes re-measured, matching seats re-derived): what the teacher acts on
            stf = est.state
            got_f = sorted((pmap.get(g.part, "?" + g.part), g.seat, pmap.get(g.on, g.on) if g.on else "") for g in stf.goals)
            goal_ok_final += want == got_f
            print(f"{task} s{seed}: goals {'OK' if want == got else 'WRONG'} {got if want != got else ''} | final {'OK' if want == got_f else 'WRONG ' + str(got_f)} | "
                  + "; ".join(f"{r['part']}:{r['kit_est']} {r['err0_mm']}mm" + (f"->{r['err_relook_mm']}mm" if 'err_relook_mm' in r else "")
                              + (f" cos {r.get('axis_cos0')}" if 'axis_cos0' in r else "") + (f" yaw {r.get('yaw60_err0_deg')}" if 'yaw60_err0_deg' in r else "")
                              for r in rows if r["task"] == task and r["seed"] == seed and r["is_goal"]), flush=True)
    gl = [r for r in rows if r["is_goal"]]
    print(f"\ngoals right: {goal_ok}/{goal_n}")
    print(f"goals right after wrist looks: {goal_ok_final}/{goal_n}")
    for key in ("err0_mm", "err_relook_mm", "err_follow_mm"):
        v = [r[key] for r in gl if key in r]
        if v:
            print(f"goal parts {key}: median {np.median(v):.1f}  p90 {np.percentile(v, 90):.1f}  n {len(v)}")
    cos = [r["axis_cos0"] for r in gl if "axis_cos0" in r]
    if cos:
        print(f"bolt axis cos at step 0: median {np.median(cos):.3f}, sign-flipped {sum(c < 0 for c in cos)}/{len(cos)}")
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1, default=str))


if __name__ == "__main__":
    main()
