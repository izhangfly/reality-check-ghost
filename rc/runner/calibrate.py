"""Write a geom weights dir calibrated for an EnvAdapter (MockCell, rc_engine wrapper, FakeCell).

    python -m rc.runner.calibrate --out <dir> [--env rc.sim.mockcell:MockCell] [--task cup_lift_v0]

- cameras: K / T_world_cam / w / h / convention from env.privileged().cameras
- kinematics: base yaw, TCP offset and TCP rotation fitted (rc.policy.kin.fit_tcp) to proprio
  (joint_pos, ee_pos, ee_quat) over a short random-motion rollout; the approach axis is the TCP-frame
  axis that points down at the home pose
- heights: grasp at the target's centre height (privileged object pose at reset) when the TCP is a
  fingertip pinch point; the rest are offsets above it
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from rc.common.types import HOME_Q, JointDelta


def _listify(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {k: _listify(v) for k, v in x.items()}
    return x


def calibrate_env(env: Any, task_id: str, seed: int = 0, n: int = 60) -> dict[str, Any]:
    from rc.policy.kin import _mat_to_quat, fit_tcp  # noqa: F401

    obs = env.reset(task_id, seed)
    pv = env.privileged()
    cams = {c: _listify(v) for c, v in (pv.cameras or {}).items()}
    tgt = pv.objects.get(pv.spec.target)
    extra = getattr(pv, "extra", None) or {}
    table_z = float(extra.get("table_z", 0.0))
    target_z = float(tgt.pos[2]) if tgt is not None else table_z + 0.03
    # ee_pos is the PALM (contract: 0.107 m from the flange); the fingers close further out. Heights below are palm
    # heights, so they must include the palm-to-pinch distance, or the fingertips are driven into the object/table.
    robot = extra.get("robot") or {}
    pinch = robot.get("tcp_pos")
    pinch_offset = float(np.linalg.norm(np.asarray(pinch) - np.asarray(obs.proprio.ee_pos))) if pinch is not None \
        else float(os.environ.get("RC_PINCH_OFFSET", "0.06"))
    rng = np.random.default_rng(seed)
    qs, ps, qts = [obs.proprio.joint_pos], [obs.proprio.ee_pos], [obs.proprio.ee_quat]
    for _ in range(n):
        res = env.step(JointDelta(tuple(rng.uniform(-0.03, 0.03, 6)), 1.0))
        p = res.obs.proprio
        qs.append(p.joint_pos), ps.append(p.ee_pos), qts.append(p.ee_quat)
    fit = fit_tcp(np.array(qs), np.array(ps), np.array(qts))
    # TCP-frame axis that points down at home
    from types import SimpleNamespace
    from rc.policy.kin import Kinematics
    k = Kinematics(kc=SimpleNamespace(dh=fit["dh"], base_yaw=fit["base_yaw"], tcp_pos=fit["tcp_pos"],
                                      tcp_rot=fit["tcp_rot"], site="tcp", approach_axis=[0, 0, 1]))
    _, R = k.fk(np.array(HOME_Q))
    down = R.T @ np.array([0.0, 0.0, -1.0])
    axis = np.zeros(3)
    i = int(np.argmax(np.abs(down)))
    axis[i] = float(np.sign(down[i]))                               # nearest TCP-frame unit axis
    return {"calibration": cams, "fit": fit, "approach_axis": axis.tolist(), "target_z": target_z,
            "table_z": table_z, "pinch_offset": pinch_offset}


def write_geom_weights_for_env(out: str | Path, env: Any, task_id: str, seed: int = 0, **overrides: Any) -> Path:
    from rc.policy.config import write_example_weights
    c = calibrate_env(env, task_id, seed)
    f = c["fit"]
    t0 = c["table_z"]
    plane = c["target_z"] - t0                                      # object centre above the table (for projection)
    tz = plane + c["pinch_offset"]                                  # PALM height that puts the pinch at the centre
    kin = {"dh": f["dh"], "base_yaw": f["base_yaw"], "tcp_pos": f["tcp_pos"], "tcp_rot": f["tcp_rot"],
           "approach_axis": c["approach_axis"]}
    geom = {"table_z": t0, "target_plane_dz": plane, "grasp_dz": tz, "hover_dz": tz + 0.12, "top_dz": tz + 0.22,
            "lift_dz": tz + 0.15, "place_dz": tz + 0.03, "retreat_dz": tz + 0.18,
            # tip pushes are absolute heights above the table written for the pinch point: lift them to palm heights
            "tip_start": [0.0, 0.10, 0.09 + c["pinch_offset"]], "tip_end": [0.0, -0.08, 0.07 + c["pinch_offset"]]}
    safety = {"workspace_lo": [-1.3, -1.3, t0 + 0.005]}
    kw: dict[str, Any] = dict(calibration=c["calibration"], kin=kin, geom=geom, safety=safety)
    for k_, v in overrides.items():
        if isinstance(v, dict) and isinstance(kw.get(k_), dict):
            kw[k_] = {**kw[k_], **v}
        else:
            kw[k_] = v
    # destination heights per object kind, measured from tasks that have one (perspective: a thin plate projected
    # at a cup's centre height lands several cm off)
    by_noun = {}
    for t in ("cup_place_v0", "cup_stack_v0", "cube_bin_v0"):
        try:
            env.reset(t, seed)
            pv = env.privileged(masks=False) if "masks" in env.privileged.__code__.co_varnames else env.privileged()
            dn = pv.spec.destination
            if dn and dn in pv.objects:
                by_noun[dn.split("_")[-1]] = float(pv.objects[dn].pos[2] - float((pv.extra or {}).get("table_z", t0)))
        except Exception:  # noqa: BLE001
            pass
    if by_noun:
        kw["geom"] = {**kw["geom"], "dest_plane_by_noun": by_noun}
    d = write_example_weights(out, "geom", **kw)
    (Path(d) / "calibration_fit.json").write_text(json.dumps({"residual_m": f["residual"], "table_z": t0, "target_dz": tz,
                                                               "pinch_offset": c["pinch_offset"],
                                                               "task_id": task_id}, indent=2))
    return d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rc.runner.calibrate")
    ap.add_argument("--out", required=True)
    ap.add_argument("--env", default="rc.sim.mockcell:MockCell")
    ap.add_argument("--task", default="cup_lift_v0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--perception", default="", help="JSON perception cfg for the weights (default backend color)")
    a = ap.parse_args(argv)
    from rc.runner.practice import make_env
    env = make_env(a.env)
    over = {"perception": json.loads(a.perception)} if a.perception else {}
    d = write_geom_weights_for_env(a.out, env, a.task, a.seed, **over)
    print(json.dumps({"weights": str(d), **json.loads((Path(d) / "calibration_fit.json").read_text())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
