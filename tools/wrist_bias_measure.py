"""Wrist re-look bias of flat nuts and washers: the raw detector estimate vs simulator truth, in the camera right/up frame.

Per scene: reset (pack task, profile public or the pack's eval profile), Estimator.update at step 0, match every
perceived nut / washer to the true part of the same shape (nearest, < 8 cm), keep those lying flat. Then K looks per
part: arm teleported (exact IK, no physics) to hover at a random height above the current estimate (+ a random aim
offset, as when the estimate is off), random gripper yaw, HOVER hint, update. The re-look runs with RC_WRIST_BIAS=off,
so the logged raw_xy is the detector-only estimate; the legacy residual adds WRIST_BIAS_M along the horizontal camera
right/up axes exactly as _wrist_relook does.

    RC_ENGINE=... RC_WEIGHTS_DIR=... python tools/wrist_bias_measure.py --pack configs/fastener_tasks --tasks all \
        --seeds 9700000-9700003 --looks 3 --out /tmp/wb.jsonl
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
sys.path.insert(0, str(HERE / "submission" / "teacher"))           # the shipped (vendored) perception: ghost.perception
sys.path.append(str(HERE / "submission" / "teacher" / "ghost" / "perception"))
HEIGHTS = [float(v) for v in os.environ.get("RC_WB_HEIGHTS", "").split(",") if v.strip()]   # site height above the part
ALONG_OFF = float(os.environ.get("RC_WB_ALONG_OFF", "0"))     # lying bolts: aim offset along the axis, fraction of length
os.environ.setdefault("RC_WRIST_BIAS", "off")    # off: the logged final estimate equals raw_xy


def run(pack: str, tasks: list[str], seeds: list[int], looks: int, profile: str, out: str, tag: str = "") -> int:
    import mujoco

    from eval_fastener import limit_threads
    limit_threads()
    from rc.common.types import obs_to_envelope
    import ghost.perception as FSRC
    from rc.sim.tabletop_env import TabletopCell
    from vlm_local.classical.kinematics import HOME_Q, BoundedDampedIK, down_mat  # type: ignore

    ids = []
    if pack:
        from fastener_pack import register_pack
        ids = register_pack(pack)
        if profile == "eval":
            from rc_engine.tasks import variation
            if variation.load_eval_profile(pack) is None:
                raise SystemExit(f"{pack}: no profiles/eval.json")
    if tasks == ["all"]:
        tasks = ids
    cell = TabletopCell()
    ik = BoundedDampedIK()
    n_rows = 0
    fh = open(out, "a")
    for task in tasks:
        for seed in seeds:
            try:
                cell._get(task).profile = profile
                obs = cell.reset(task, seed)
            except Exception as exc:  # noqa: BLE001
                print(f"{task} s{seed}: reset failed {exc!r}", flush=True)
                continue
            e = cell.env
            est = FSRC.Estimator()
            req = obs_to_envelope(obs, "t", cameras=("wrist", "left", "right"), goal_camera="goal")
            req["step"] = 0
            st = est.update(req, 0)
            truth = {}
            for n, tp in e._parts.items():
                p, R = e.part_pose(n)
                R = np.asarray(R, float).reshape(3, 3)
                if p[2] > -0.1 and tp.part.shape in ("nut", "washer"):
                    truth[n] = (tp.part.part_id, tp.part.shape, np.asarray(p, float), R)
            pmap = {}
            for pn, ps in st.parts.items():
                cands = [(float(np.linalg.norm(t[2][:2] - ps.pos[:2])), tn) for tn, t in truth.items()
                         if t[1] == ps.shape and tn not in pmap.values()]
                if cands:
                    d, tn = min(cands)
                    if d < 0.08:
                        pmap[pn] = tn
            rng = np.random.default_rng(seed * 7919 + (abs(hash(task)) % 100000))
            k_step = 0
            for pn, tn in pmap.items():
                kit, shape, tp, TR = truth[tn]
                if abs(TR[2, 2]) < 0.9:         # not lying flat (on edge / tilted): bias is not applied there
                    continue
                for j in range(looks):
                    cur = est.state.parts.get(pn)
                    if cur is None:
                        break
                    h = float(rng.choice(HEIGHTS or [0.12, 0.14, 0.17, 0.20, 0.22]))
                    gyaw = float(rng.uniform(-math.pi, math.pi))
                    off = rng.normal(0.0, 0.005, 2)
                    target = np.array([cur.pos[0] + off[0], cur.pos[1] + off[1], cur.pos[2] + h])
                    q = ik.solve(target, down_mat(gyaw), np.asarray(HOME_Q, float)).q
                    e.data.qpos[:6] = q
                    mujoco.mj_forward(e.model, e.data)
                    k_step += 1
                    o2 = cell._to_obs(e._obs(), k_step)
                    req2 = obs_to_envelope(o2, "t", cameras=("wrist", "left", "right"), goal_camera="goal")
                    req2["step"] = k_step
                    nlog = len(est.log)
                    est.hint("hover", pn, k_step)
                    est.update(req2, k_step)
                    lg = [x for x in est.log[nlog:] if x.get("kind") == "relook" and x.get("part") == pn]
                    if not lg:
                        kinds = [x.get("kind") for x in est.log[nlog:]]
                        fh.write(json.dumps({"tag": tag, "pack": pack, "profile": profile, "task": task, "seed": seed,
                                             "part": tn, "kit": kit, "shape": shape, "look": j, "h": h,
                                             "yaw": round(gyaw, 3), "nomatch": True, "kinds": kinds}) + "\n")
                        continue
                    lg = lg[-1]
                    ci = e.model.camera("wrist").id
                    Rc = np.asarray(e.data.cam_xmat[ci]).reshape(3, 3)
                    r, u = Rc[:, 0].copy(), Rc[:, 1].copy()
                    r[2] = u[2] = 0.0
                    r, u = r / np.linalg.norm(r), u / np.linalg.norm(u)
                    raw = np.asarray(lg["raw_xy"], float)
                    dxy = raw - tp[:2]
                    M = np.stack([r[:2], u[:2]], axis=1)
                    c = np.linalg.solve(M, dxy)             # raw residual along (right, up), metres
                    lb = FSRC.WRIST_BIAS_M.get(shape, (0.0, 0.0))
                    cl = c + np.asarray(lb)                 # legacy estimate = raw + bias along right/up
                    row = {"tag": tag, "pack": pack, "profile": profile, "task": task, "seed": seed, "part": tn,
                           "kit": kit, "kit_est": cur.kit_id, "shape": shape, "look": j, "h": h, "yaw": round(gyaw, 3),
                           "aim_off_mm": [round(1000 * float(v), 1) for v in off], "kp0": lg.get("kp0"),
                           "cls": lg.get("cls"), "wrist_cls": lg.get("wrist_cls"), "conf": lg.get("wrist_conf"),
                           "z_true": round(float(tp[2]), 4),
                           "raw_r_mm": round(1000 * float(c[0]), 2), "raw_u_mm": round(1000 * float(c[1]), 2),
                           "raw_err_mm": round(1000 * float(np.linalg.norm(dxy)), 2),
                           "leg_r_mm": round(1000 * float(cl[0]), 2), "leg_u_mm": round(1000 * float(cl[1]), 2),
                           "leg_err_mm": round(1000 * float(np.linalg.norm(cl)), 2)}
                    fin = est.state.parts[pn].pos[:2] if pn in est.state.parts else raw
                    cf = np.linalg.solve(M, np.asarray(fin, float) - tp[:2])
                    row.update({"mode": os.environ.get("RC_WRIST_BIAS"), "fin_r_mm": round(1000 * float(cf[0]), 2),
                                "fin_u_mm": round(1000 * float(cf[1]), 2)})
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    n_rows += 1
            print(f"{task} s{seed} [{profile}]: {len(pmap)} matched, rows so far {n_rows}", flush=True)
    fh.close()
    return n_rows


def _ax_err(xy, tp, t):
    d = np.asarray(xy, float)[:2] - tp[:2]
    return float(d @ t), float(d @ np.array([-t[1], t[0]]))


def run_bolts(pack: str, tasks: list[str], seeds: list[int], looks: int, profile: str, out: str) -> int:
    """Lying bolts: step-0 along/across error with STEP0_LYING_ALONG_M on vs off (two estimators on the same request),
    then `looks` wrist re-looks (legacy step-0 state, as shipped) logging the raw keypoint origin, the legacy shift and
    the shipped along-keep rule, so both RC_LYING_ALONG_BIAS arms can be scored from one look."""
    import mujoco

    from eval_fastener import limit_threads
    limit_threads()
    from rc.common.types import obs_to_envelope
    import ghost.perception as FSRC
    from rc.sim.tabletop_env import TabletopCell
    from vlm_local.classical.kinematics import HOME_Q, BoundedDampedIK, down_mat  # type: ignore

    ids = []
    if pack:
        from fastener_pack import register_pack
        ids = register_pack(pack)
        if profile == "eval":
            from rc_engine.tasks import variation
            if variation.load_eval_profile(pack) is None:
                raise SystemExit(f"{pack}: no profiles/eval.json")
    if tasks == ["all"]:
        tasks = ids
    cell = TabletopCell()
    ik = BoundedDampedIK()
    n_rows = 0
    fh = open(out, "a")
    for task in tasks:
        for seed in seeds:
            try:
                cell._get(task).profile = profile
                obs = cell.reset(task, seed)
            except Exception as exc:  # noqa: BLE001
                print(f"{task} s{seed}: reset failed {exc!r}", flush=True)
                continue
            e = cell.env
            req = obs_to_envelope(obs, "t", cameras=("wrist", "left", "right"), goal_camera="goal")
            req["step"] = 0
            ests = {}
            for mode in ("off", "legacy"):
                os.environ["RC_STEP0_LYING_ALONG"] = mode
                ests[mode] = FSRC.Estimator()
                ests[mode].update(dict(req), 0)
            os.environ["RC_STEP0_LYING_ALONG"] = "legacy"
            est = ests["legacy"]
            truth = {}
            for n, tp in e._parts.items():
                p, R = e.part_pose(n)
                R = np.asarray(R, float).reshape(3, 3)
                if p[2] > -0.1 and tp.part.shape == "bolt" and abs(R[2, 0]) < 0.3:      # lying: axis horizontal
                    t = R[:2, 0] / np.linalg.norm(R[:2, 0])
                    truth[n] = (tp.part.part_id, np.asarray(p, float), t)
            pmap = {}
            for pn, ps in est.state.parts.items():
                if ps.shape != "bolt":
                    continue
                cands = [(float(np.linalg.norm(v[1][:2] - ps.pos[:2])), tn) for tn, v in truth.items() if tn not in pmap.values()]
                if cands:
                    d, tn = min(cands)
                    if d < 0.08:
                        pmap[pn] = tn
            base = {"pack": pack, "profile": profile, "task": task, "seed": seed}
            for pn, tn in pmap.items():
                kit, tp, t = truth[tn]
                po, pl = ests["off"].state.parts.get(pn), est.state.parts[pn]
                r0 = dict(base, kind="step0", part=tn, kit=kit, kit_est=pl.kit_id, cls=str(pl.cls()))
                if po is not None:
                    r0["off_along_mm"], r0["off_across_mm"] = (round(1000 * v, 2) for v in _ax_err(po.pos, tp, t))
                r0["leg_along_mm"], r0["leg_across_mm"] = (round(1000 * v, 2) for v in _ax_err(pl.pos, tp, t))
                r0["applied"] = po is not None and float(np.linalg.norm(po.pos[:2] - pl.pos[:2])) > 1e-5
                fh.write(json.dumps(r0) + "\n")
                n_rows += 1
            rng = np.random.default_rng(seed * 7919 + (abs(hash(task)) % 100000))
            k_step = 0
            for pn, tn in pmap.items():
                kit, tp, t = truth[tn]
                for j in range(looks):
                    cur = est.state.parts.get(pn)
                    if cur is None:
                        break
                    h = float(rng.choice(HEIGHTS or [0.14, 0.17, 0.20, 0.22, 0.25]))
                    gyaw = float(rng.uniform(-math.pi, math.pi))
                    off = rng.normal(0.0, 0.005, 2)
                    if ALONG_OFF:          # aim at a grasp point along the shank, not the body origin
                        u = float(rng.uniform(-ALONG_OFF, ALONG_OFF)) * float(cur.kit.length)
                        off = off + u * cur.R[:2, 0] / max(1e-9, float(np.linalg.norm(cur.R[:2, 0])))
                    target = np.array([cur.pos[0] + off[0], cur.pos[1] + off[1], cur.pos[2] + h])
                    q = ik.solve(target, down_mat(gyaw), np.asarray(HOME_Q, float)).q
                    e.data.qpos[:6] = q
                    mujoco.mj_forward(e.model, e.data)
                    k_step += 1
                    o2 = cell._to_obs(e._obs(), k_step)
                    req2 = obs_to_envelope(o2, "t", cameras=("wrist", "left", "right"), goal_camera="goal")
                    req2["step"] = k_step
                    nlog = len(est.log)
                    est.hint("hover", pn, k_step)
                    est.update(req2, k_step)
                    lg = [x for x in est.log[nlog:] if x.get("kind") == "relook" and x.get("part") == pn]
                    row = dict(base, kind="relook", part=tn, kit=kit, look=j, h=h, yaw=round(gyaw, 3), aim_along_mm=round(1000 * float(off @ t), 1))
                    if not lg or "bolt_raw_xy" not in lg[-1]:
                        row["nomatch"] = True
                        row["cls"] = lg[-1].get("cls") if lg else None
                        fh.write(json.dumps(row) + "\n")
                        continue
                    lg = lg[-1]
                    p2 = est.state.parts[pn]
                    ax = p2.R[:2, 0] / max(1e-9, float(np.linalg.norm(p2.R[:2, 0])))      # estimated axis (keep rule)
                    L = float(cur.kit.length + cur.kit.head_height)
                    raw, curxy = np.asarray(lg["bolt_raw_xy"], float), np.asarray(lg["bolt_cur_xy"], float)
                    frac_leg = float(FSRC.LYING_BOLT_ALONG_BIAS_KIT.get(cur.kit_id, FSRC.LYING_BOLT_ALONG_BIAS))
                    if lg["bolt_branch"] != "ht":
                        frac_leg = 0.0
                    for mode, fr in (("off", 0.0), ("leg", frac_leg)):
                        cand = raw - fr * L * ax
                        dal = float((cand - curxy) @ ax)
                        fin = cand - dal * ax if abs(dal) < FSRC.LYING_ALONG_MOVE_M else cand
                        row[f"{mode}_cand_along_mm"], row[f"{mode}_cand_across_mm"] = (round(1000 * v, 2) for v in _ax_err(cand, tp, t))
                        row[f"{mode}_fin_along_mm"], row[f"{mode}_fin_across_mm"] = (round(1000 * v, 2) for v in _ax_err(fin, tp, t))
                        row[f"{mode}_moved_along"] = abs(dal) >= FSRC.LYING_ALONG_MOVE_M
                    row["shipped_fin_along_mm"], _ = (round(1000 * v, 2) for v in _ax_err(p2.pos, tp, t))
                    row.update(branch=lg["bolt_branch"], frac_leg=frac_leg, kit_est=cur.kit_id, cls=lg.get("cls"),
                               axis_cos=round(float(abs(ax @ t)), 4))
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    n_rows += 1
            print(f"{task} s{seed} [{profile}]: {len(pmap)} lying bolts, rows so far {n_rows}", flush=True)
    fh.close()
    return n_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="")
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--seeds", default="9700000-9700001")
    ap.add_argument("--looks", type=int, default=3)
    ap.add_argument("--profile", default="public", choices=["public", "eval"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--bolts", action="store_true", help="lying-bolt along-axis constants instead of the flat-part bias")
    a = ap.parse_args()
    from eval_fastener import parse_seeds
    (run_bolts if a.bolts else run)(a.pack, a.tasks.split(","), parse_seeds(a.seeds), a.looks, a.profile, a.out)


if __name__ == "__main__":
    main()
