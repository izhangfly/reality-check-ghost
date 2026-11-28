"""Measure the engine-free constants the judge-time teacher runtime needs (`submission/teacher/ghost/calib.json`):

* gripper command -> pad inner gap and pad-centre reach along the site z (as `fastener_engine.calibrate_gripper`),
* proprio `gripper` reading -> pad gap (the reading is the measured opening, so this also holds when gripping a part),
* the two pads' corner points in the site frame as a function of the gap (for `pad_low_z`),
* pad half sizes.

    python tools/calib_teacher_runtime.py --out submission/teacher/ghost/calib.json

Needs RC_ENGINE. Re-run on a new engine (kick-off) and commit the JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import math

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "submission" / "teacher" / "ghost" / "calib.json"))
    a = ap.parse_args()
    from rc.common.types import JointDelta
    from rc.oracle.fastener_engine import PAD_GEOMS, SITE, pad_gap_reach
    from rc.sim.tabletop_env import TabletopCell

    cell = TabletopCell(render=False)
    cell.reset("bolt_to_tray", 0)
    env = cell.env
    m, d = env.model, env.data
    site = m.site(SITE).id
    pads = [m.geom(n).id for n in PAD_GEOMS]
    half = [float(x) for x in m.geom_size[pads[0]]]
    rows = []
    for g in list(np.linspace(1.0, 0.0, 41)) + list(np.linspace(0.0, 1.0, 41)):
        last = None
        for i in range(40):
            res = cell.step(JointDelta((0.0,) * 6, float(g)))
            gap, reach = pad_gap_reach(m, d, site, pads)
            if i > 4 and last is not None and abs(gap - last) < 1e-5:
                break
            last = gap
        s_p, s_R = d.site_xpos[site].copy(), d.site_xmat[site].reshape(3, 3).copy()
        corners = []
        for pg in pads:
            gp = s_R.T @ (d.geom_xpos[pg] - s_p)
            gR = s_R.T @ d.geom_xmat[pg].reshape(3, 3)
            h = m.geom_size[pg]
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        corners.append((gp + gR @ (np.array([sx, sy, sz]) * h)).tolist())
        rows.append({"cmd": float(g), "reading": float(res.obs.proprio.gripper), "gap": gap, "reach": reach,
                     "corners": corners})
    rows.sort(key=lambda r: r["gap"])
    # ---- collision sphere sets: arm links (static in each link body frame) and gripper (site frame, per gap)
    root = int(m.body_rootid[m.site_bodyid[site]])
    links = ["shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link"]
    link_ids = [m.body(n).id for n in links]

    def geom_spheres(g):
        """Sphere centres (geom frame) and radii covering one collision geom."""
        t, sz = int(m.geom_type[g]), m.geom_size[g]
        if t == mujoco.mjtGeom.mjGEOM_CAPSULE or t == mujoco.mjtGeom.mjGEOM_CYLINDER:
            r, h = float(sz[0]), float(sz[1])
            n = max(2, int(math.ceil(2 * h / max(r, 0.01))) + 1)
            return [(np.array([0, 0, z]), r) for z in np.linspace(-h, h, n)]
        if t == mujoco.mjtGeom.mjGEOM_BOX:
            r = float(min(sz))
            axes = [np.linspace(-max(s - r, 0), max(s - r, 0), max(1, int(math.ceil(2 * max(s - r, 0) / max(r, 0.004))) + 1))
                    for s in sz]
            return [(np.array([x, y, z]), r) for x in axes[0] for y in axes[1] for z in axes[2]]
        if t == mujoco.mjtGeom.mjGEOM_MESH:
            mid = int(m.geom_dataid[g])
            a, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            v = m.mesh_vert[a:a + n]
            step = max(1, n // 40)
            return [(np.asarray(x, float), 0.004) for x in v[::step]]
        return [(np.zeros(3), float(sz[0]))]

    robot_geoms = [g for g in range(m.ngeom) if int(m.body_rootid[m.geom_bodyid[g]]) == root and m.geom_bodyid[g] != 0
                   and (m.geom_contype[g] or m.geom_conaffinity[g])]
    import mujoco as _mj  # noqa: F401
    arm_spheres = {i: [] for i in range(6)}
    grip_geoms = []
    for g in robot_geoms:
        b = int(m.geom_bodyid[g])
        if b in link_ids:
            i = link_ids.index(b)
            gp, gR = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)
            bp, bR = d.xpos[b], d.xmat[b].reshape(3, 3)
            for c, r in geom_spheres(g):
                arm_spheres[i].append([round(float(x), 4) for x in (bR.T @ (gp + gR @ c - bp))] + [round(r, 4)])
        else:
            grip_geoms.append(g)
    # gripper spheres in the site frame at every calibration gap (fingers move with the command)
    grip_rows, grip_gap = [], []
    for k in np.unique(np.linspace(0, len(rows) - 1, 12).astype(int)):
        row = rows[int(k)]
        for _ in range(40):
            cell.step(JointDelta((0.0,) * 6, float(row["cmd"])))
        s_p, s_R = d.site_xpos[site].copy(), d.site_xmat[site].reshape(3, 3).copy()
        sph = []
        for g in grip_geoms:
            gp, gR = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)
            for c, r in geom_spheres(g):
                sph.append([round(float(x), 4) for x in (s_R.T @ (gp + gR @ c - s_p))] + [round(r, 4)])
        grip_rows.append(sph)
        grip_gap.append(pad_gap_reach(m, d, site, pads)[0])
    # FK frame check: MuJoCo body frames vs the NumPy chain used at judge time
    sys.path.insert(0, str(ROOT / "submission" / "teacher"))
    from ghost.kin import forward_kinematics
    fk = forward_kinematics(np.asarray(d.qpos[:6], float))
    fk_err = max(float(np.linalg.norm(fk.joint_pos_world[i] - d.xpos[link_ids[i]])) for i in range(6))
    print(f"FK body-frame check: max link origin error {fk_err * 1000:.4f} mm; "
          f"{sum(len(v) for v in arm_spheres.values())} arm spheres, {len(grip_rows[0])} gripper spheres")
    out = {
        "engine_note": "measured on the contestant-pack engine with the arm at HOME and nothing between the pads",
        "pad_half": half,
        "cmd": [r["cmd"] for r in rows], "reading": [r["reading"] for r in rows],
        "gap": [r["gap"] for r in rows], "reach": [r["reach"] for r in rows],
        "corners": [r["corners"] for r in rows],
        "arm_spheres": [arm_spheres[i] for i in range(6)],
        "grip_spheres": grip_rows,
        "grip_sphere_gap": grip_gap,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out))
    for r in rows[::8]:
        print(f"cmd {r['cmd']:.3f} reading {r['reading']:.3f} gap {r['gap'] * 1000:6.1f} mm reach {r['reach'] * 1000:6.1f} mm")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
