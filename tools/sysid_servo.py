"""System identification of the engine's arm servo, as the policy sees it (one sample per 50 ms control step).

    python tools/sysid_servo.py steps  --out $RC_STORE/runs/sysid/steps.json
    python tools/sysid_servo.py sag    --out $RC_STORE/runs/sysid/sag.json
    python tools/sysid_servo.py teacher --seeds 0-5 --out $RC_STORE/runs/sysid/teacher.jsonl

steps:   open-loop joint step / ramp / stop responses from HOME, per joint (no contact, hand empty), plus the same
         from two other arm poses. Rows: commanded target, live joints, joint velocities after every step.
sag:     static offset of the live joints (and of the gripperframe site) from a still command, hand empty vs holding
         each kit (M12 .. M36 nuts, M16 .. M30 bolts, washers), at a few arm poses.
teacher: true-state teacher episodes through the judge path (tools/eval_teacher_submission run_one), logging every
         step's target, live joints, phase and held part (for the tracking error at release and the settle tails).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "tools"), str(ROOT / "submission" / "teacher")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _cell(task: str = "bolt_to_tray", seed: int = 0):
    from rc.sim.tabletop_env import TabletopCell
    cell = TabletopCell(render=False)
    cell.reset(task, seed)
    return cell


def _step(cell, dq, grip: float = 1.0):
    env = cell.env
    env.step(cell._EngineDelta([float(v) for v in dq], float(grip)))
    d = env.data
    return (np.asarray(env.target, float).copy(), d.qpos[:6].copy(), d.qvel[:6].copy())


def _rec(rows, tgt, q, qd):
    rows.append({"t": tgt.round(7).tolist(), "q": q.round(7).tolist(), "qd": qd.round(6).tolist()})


def cmd_steps(a) -> dict:
    out = {}
    cell = _cell()
    env = cell.env
    snap = None
    import mujoco
    snap = mujoco.MjData(env.model)
    mujoco.mj_copyData(snap, env.model, env.data)
    tgt0, qc0 = env.target.copy(), env.q_cmd.copy()

    def restore():
        mujoco.mj_copyData(env.data, env.model, snap)
        env.target[:] = tgt0
        env.q_cmd = qc0.copy()
        env.protective_stop = None
        env.step_count = 0

    profiles = {
        # one 0.05 rad step, then hold
        "impulse": [0.05] + [0.0] * 14,
        # 10 steps at 0.03 rad/step (ramp), then hold
        "ramp03": [0.03] * 10 + [0.0] * 14,
        # 8 steps at the step limit, then hold
        "ramp05": [0.05] * 8 + [0.0] * 14,
        # tiny moves (fine positioning): 0.002 rad/step x 5
        "fine": [0.002] * 5 + [0.0] * 12,
        # bang-coast-bang shaped: ramp up, cruise, ramp down
        "trap": [0.01, 0.02, 0.03, 0.04, 0.05, 0.05, 0.05, 0.04, 0.03, 0.02, 0.01] + [0.0] * 12,
    }
    for j in range(6):
        for name, prof in profiles.items():
            for sign in (1.0, -1.0):
                restore()
                rows = []
                for v in prof:
                    dq = np.zeros(6)
                    dq[j] = sign * v
                    _rec(rows, *_step(cell, dq))
                out[f"j{j}_{name}_{'p' if sign > 0 else 'n'}"] = {"joint": j, "profile": prof, "sign": sign,
                                                                   "rows": rows, "stop": env.protective_stop}
    out["_q0"] = snap.qpos[:6].round(7).tolist()
    return out


def cmd_sag(a) -> dict:
    """Hold the arm still at a few poses with and without a part welded in the hand (the part's mass and inertia
    added to the gripper base body for the test only, on a scratch copy of the model)."""
    import mujoco

    from rc.oracle.fastener_engine import EngineView
    cell = _cell("bolt_and_nut_to_fixture", 0)
    env = cell.env
    m0 = env.model
    view = EngineView(env)
    hand = m0.body("gripper/base").id if any(m0.body(i).name == "gripper/base" for i in range(m0.nbody)) else None
    if hand is None:        # the gripper's root body: parent of the pads chain under tool0
        tool = m0.body("tool0").id
        hand = next(b for b in range(m0.nbody) if int(m0.body_parentid[b]) == tool)
    out = {"hand_body": m0.body(hand).name, "rows": []}
    kits = {"m12_nut~": 0.010, "m30_nut~": 0.11, "m30x100_bolt~": 0.75, "heavy_1kg": 1.0}
    for n in env.part_body:
        k = env._parts[n].part.part_id
        kits.setdefault(k, float(env.mass(n)))
    poses = {"home": np.asarray(env.target, float).copy()}
    q = poses["home"].copy()
    # a low reach pose (over the fixture side) and a far reach
    poses["low"] = q + np.array([0.0, 0.25, 0.35, -0.6, 0.0, 0.0])
    poses["far"] = q + np.array([0.3, 0.45, 0.15, -0.6, 0.0, 0.0])
    site = view.site
    import copy
    # the pad midpoint in the hand body's frame (where a held part's centre of mass sits)
    d0 = env.data
    Rh = d0.xmat[hand].reshape(3, 3)
    pad_mid = 0.5 * (d0.geom_xpos[view.pads[0]] + d0.geom_xpos[view.pads[1]])
    pad_local = Rh.T @ (pad_mid - d0.xpos[hand])
    out["gravcomp"] = {m0.body(b).name: float(m0.body_gravcomp[b]) for b in range(m0.nbody)
                       if m0.body(b).name.startswith(("gripper", "wrist", "flange", "tool"))}
    out["gripper_mass"] = float(sum(m0.body_mass[b] for b in range(m0.nbody)
                                    if m0.body(b).name.startswith("gripper") and m0.body_gravcomp[b] < 0.5))
    for pname, qp in poses.items():
        for kit, mass in [("empty", 0.0)] + sorted(kits.items(), key=lambda t: t[1]):
            # the gripper bodies are gravity-compensated, a held part is not: its weight as an external force at
            # the pad midpoint (a free part held by friction)
            m = copy.deepcopy(m0)
            d = mujoco.MjData(m)
            d.qpos[:] = env.data.qpos
            d.qpos[:6] = qp
            d.ctrl[:6] = qp
            d.ctrl[env.grip_act] = env.grip_open_ctrl
            for _ in range(800):       # 4 s
                mujoco.mj_kinematics(m, d)
                Rb = d.xmat[hand].reshape(3, 3)
                arm = Rb @ pad_local
                f = np.array([0.0, 0.0, -9.81 * mass])
                d.xfrc_applied[hand, :3] = f
                d.xfrc_applied[hand, 3:] = np.cross(arm - Rb @ m.body_ipos[hand], f)
                mujoco.mj_step(m, d)
            mujoco.mj_forward(m, d)
            p_live = d.site_xpos[site].copy()
            dd = mujoco.MjData(m)
            dd.qpos[:] = d.qpos
            dd.qpos[:6] = qp
            mujoco.mj_kinematics(m, dd)
            p_cmd = dd.site_xpos[site].copy()
            out["rows"].append({"pose": pname, "kit": kit, "mass": round(mass, 4),
                                "dq_mrad": (1000 * (d.qpos[:6] - qp)).round(3).tolist(),
                                "site_err_mm": (1000 * (p_live - p_cmd)).round(3).tolist(),
                                "qd_max": float(np.abs(d.qvel[:6]).max())})
    return out


ARM_LINKS = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link")


def cmd_inertia(a) -> dict:
    """Mass, centre of mass and inertia (about the COM, in the link frame) of the six arm links, the wrist 3 link
    carrying everything mounted on it (flange, tool, camera, gripper at its open pose): the constants of
    fastener_servo.mass_matrix. Checked against MuJoCo's mj_fullM (arm block) at random poses."""
    import mujoco

    from rc.oracle import fastener_servo as fs
    cell = _cell()
    m = cell.env.model
    d = mujoco.MjData(m)
    mujoco.mj_copyData(d, m, cell.env.data)
    mujoco.mj_forward(m, d)

    def subtree(b):
        out = [b]
        for k in range(m.nbody):
            if k != b and int(m.body_parentid[k]) == b:
                out += subtree(k)
        return out

    rows = []
    for i, name in enumerate(ARM_LINKS):
        b = m.body(name).id
        bodies = subtree(b) if i == 5 else [b]
        Rb, pb = d.xmat[b].reshape(3, 3), d.xpos[b]
        mass = float(sum(m.body_mass[k] for k in bodies))
        com_w = sum(m.body_mass[k] * d.xipos[k] for k in bodies) / mass
        I_w = np.zeros((3, 3))
        for k in bodies:
            Rk = d.ximat[k].reshape(3, 3)
            Ik = Rk @ np.diag(m.body_inertia[k]) @ Rk.T
            r = d.xipos[k] - com_w
            I_w += Ik + m.body_mass[k] * (float(r @ r) * np.eye(3) - np.outer(r, r))
        rows.append({"link": name, "mass": mass, "com": (Rb.T @ (com_w - pb)).tolist(),
                     "inertia": (Rb.T @ I_w @ Rb).tolist()})
    out = {"links": rows, "armature": m.dof_armature[:6].tolist()}
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(a.n):
        q = np.asarray(cell.env.target, float) + rng.uniform(-0.6, 0.6, 6)
        d.qpos[:6] = q
        mujoco.mj_forward(m, d)
        M = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, M)
        Mn = fs.mass_matrix(q, rows)
        errs.append(float(np.max(np.abs(Mn - M[:6, :6]) / np.max(np.abs(M[:6, :6])))))
    out["check_rel_err_max"] = max(errs) if errs else None
    print(json.dumps(out, indent=1))
    return out


def cmd_teacher(a) -> list:
    import eval_teacher_submission as ets
    ets._init("truth", a.pack or "", False, "official", False, a.cfg, a.profile)
    cell = ets._W["cell"]
    rows = []
    orig = ets._official_step
    log: list = []
    ctx = {"pol": None}

    def logged(cell_, action):
        env = cell_.env
        t_before = np.asarray(env.target, float).copy()
        r = orig(cell_, action)
        d = env.data
        tch = None
        try:
            from policy import teacher as _pt  # noqa: F401
        except Exception:  # noqa: BLE001
            pass
        tch = getattr(ctx.get("pol"), "ctrl", None)
        tch = tch.teacher if tch is not None else None
        log.append({"k": int(env.step_count), "dq": [round(float(v), 6) for v in action.values],
                    "g": round(float(action.gripper), 3),
                    "t": np.asarray(env.target, float).round(7).tolist(),
                    "t0": t_before.round(7).tolist(),
                    "q": d.qpos[:6].round(7).tolist(), "qd": d.qvel[:6].round(5).tolist(),
                    "site": (d.site_xpos[env.model.site("gripperframe").id]).round(6).tolist(),
                    "ph": getattr(tch, "phase", ""), "held": getattr(tch, "held", None)})
        return r

    ets._official_step = logged
    from policy.teacher import TeacherPolicy
    orig_load = TeacherPolicy.load

    def load(self, *k, **kw):
        ctx["pol"] = self
        return orig_load(self, *k, **kw)

    TeacherPolicy.load = load
    tasks = a.tasks.split(",")
    lo, hi = (int(v) for v in a.seeds.split("-"))
    for task in tasks:
        for seed in range(lo, hi + 1):
            log.clear()
            res = ets.run_one((task, seed, False))
            res.pop("phases", None)
            rows.append({"res": res, "log": list(log)})
            print(task, seed, res.get("success"), res.get("steps"), res.get("points"), res.get("end_reason"), flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("steps", "sag", "teacher", "inertia"))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--tasks", default="bolt_and_nut_to_fixture,bolt_to_tray")
    ap.add_argument("--pack", default="")
    ap.add_argument("--cfg", default="")
    ap.add_argument("--profile", default="public")
    a = ap.parse_args()
    res = {"steps": cmd_steps, "sag": cmd_sag, "teacher": cmd_teacher, "inertia": cmd_inertia}[a.cmd](a)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.cmd == "teacher":
        with open(a.out, "w") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
    else:
        Path(a.out).write_text(json.dumps(res))
    print("wrote", a.out)


if __name__ == "__main__":
    os.environ.setdefault("RC_MAX_WORKERS", "1")
    main()
