"""Tripod calibration bench for RC_CAL_ARM (the robot arm as a calibration target).

capture: run the judge-time teacher (camera perception, default flags) for the first --steps steps of each scene and
save every request envelope (JPEG views + proprio), the true tripod poses and the true part poses.

    RC_ENGINE=... RC_WEIGHTS_DIR=... MUJOCO_GL=cgl python tools/bench_arm_calib.py capture JOBS.json OUTDIR
    JOBS.json: [[task, seed, "public" | "wide"], ...]   ("wide" = the pack's profiles/eval.json)

score: per scene and arm (base = RC_CALIB_WIDE2=0, wide2, arm), the calibrated tripod pose error and the step-0
part xy error (nearest same-kit estimate per true task part), from the saved envelopes only.

    python tools/bench_arm_calib.py score OUTDIR OUT.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_W: dict = {}


def _paths() -> None:
    os.chdir(str(ROOT))
    for p in (str(ROOT / "submission" / "teacher"), str(ROOT / "tools"), str(ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _init_capture(pack: str) -> None:
    _paths()
    import eval_teacher_submission as m
    m._init("perception", pack, True, "official", False, "", None)
    from rc_engine.tasks import variation
    if variation.load_eval_profile(pack) is None:
        raise SystemExit(f"{pack} needs profiles/eval.json")
    _W["m"] = m


def capture_one(job) -> str:
    task, seed, profile, outdir, steps = job
    out = Path(outdir) / f"{task}__{seed}__{profile}.pkl"
    if out.exists():
        return str(out)
    from eval_fastener import _actions
    from policy.teacher import TeacherPolicy
    from rc.common.types import obs_to_envelope
    m = _W["m"]
    cell = m._W["cell"]
    cell._get(task).profile = "eval" if profile == "wide" else "public"
    obs = cell.reset(task, seed, nudge=False)
    env = cell.env
    mdl, dat = env.model, env.data
    cams = {}
    for name in ("left", "right"):
        i = mdl.camera(name).id
        cams[name] = (np.asarray(dat.cam_xpos[i], float).copy(), np.asarray(dat.cam_xmat[i], float).reshape(3, 3).copy())
    truth = {}
    for n in env.part_body:
        p, R = env.part_pose(n)
        p = np.asarray(p, float)
        if p[2] > -0.1:
            truth[n] = {"kit": env._parts[n].part.part_id, "shape": env._parts[n].part.shape, "pos": p.tolist(),
                        "clutter": n.startswith("clutter")}
    pol = TeacherPolicy()
    pol.load()
    eid = f"{task}-{seed}-{profile}"
    envs, step, res = [], 0, None
    while step < steps:
        env_d = obs_to_envelope(obs, eid, cameras=("wrist", "left", "right"), goal_camera="goal")
        envs.append(env_d)
        acts = _actions(pol.act(env_d))
        for a in acts:
            res = m._official_step(cell, a)
            obs, step = res.obs, step + 1
            if res.done:
                break
        if res is not None and res.done:
            break
    off = getattr(getattr(env, "episode", None), "camera_offset", None) or {}
    rec = {"task": task, "seed": seed, "profile": profile, "cams": cams, "truth": truth, "envs": envs,
           "cam_off": {k: (np.asarray(v[0]).tolist(), np.asarray(v[1]).tolist()) for k, v in off.items()}}
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(rec))
    tmp.rename(out)
    return str(out)


def cmd_capture(a) -> None:
    jobs = [tuple(j) + (a.outdir, a.steps) for j in json.loads(Path(a.jobs).read_text())]
    Path(a.outdir).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with get_context("spawn").Pool(a.workers, initializer=_init_capture, initargs=(a.pack,)) as pool:
        for i, r in enumerate(pool.imap_unordered(capture_one, jobs)):
            print(f"[{i + 1}/{len(jobs)} {time.time() - t0:.0f}s] {r}", flush=True)


def _init_score() -> None:
    _paths()
    sys.path.insert(0, str(ROOT / "submission" / "fastener_v3"))
    from vlm_local.classical import detector as D
    from vlm_local.classical import vision as V
    _W["V"], _W["D"] = V, D
    D.warmup_detector()


def _rot_err_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip(0.5 * (np.trace(Ra.T @ Rb) - 1.0), -1.0, 1.0))))


ARMS = ("base", "wide2", "arm", "oracle")


def score_one(path: str) -> dict:
    V, D = _W["V"], _W["D"]
    rec = pickle.loads(Path(path).read_bytes())
    env0 = dict(rec["envs"][0])
    gt = rec["cams"]
    out = {"task": rec["task"], "seed": rec["seed"], "profile": rec["profile"]}
    orig = V._calibrate_side_camera
    for arm in _W["arms"]:
        os.environ["RC_CALIB_WIDE2"] = "0" if arm == "base" else "1"
        os.environ["RC_CAL_ARM"] = "1" if arm == "arm" else "0"
        V._HINT_CACHE.clear()
        V._TRIPOD_CACHE.clear()
        getattr(V, "_ARM_CAL", {}).clear()
        D._PRED_MEMO = None
        if arm == "oracle":
            def cal(img, name, *a, **k):
                H, W = img.shape[:2]
                return V.Camera(name, gt[name][0].copy(), gt[name][1].copy(), V.SIDE_CAMERA_FOVY, W, H), {}
            V._calibrate_side_camera = cal
        if arm == "arm":
            for e in rec["envs"][:_W["arm_steps"]]:
                V.arm_cal_observe(e)
        try:
            t0 = time.perf_counter()
            res = V.estimate_scene(env0)
            dt = time.perf_counter() - t0
        finally:
            V._calibrate_side_camera = orig
        r = {"ms": round(1000 * dt)}
        for name in ("left", "right"):
            est = res["cameras"][name]
            r[f"{name}_pos_mm"] = round(1000 * float(np.linalg.norm(est.pos - gt[name][0])), 1)
            r[f"{name}_rot_deg"] = round(_rot_err_deg(est.mat, gt[name][1]), 2)
        errs = {}
        for n, t in rec["truth"].items():
            if t["clutter"]:
                continue
            ds = [float(np.linalg.norm(np.asarray(p["position"][:2]) - np.asarray(t["pos"][:2])))
                  for p in res["parts"] if p.get("kind") == t["kit"]]
            errs[n] = round(1000 * min(ds), 1) if ds else None
        r["errs"] = errs
        r["cal"] = res.get("camera_calibration", {})
        out[arm] = r
    return out


def summary(rows: list, arms) -> None:
    for prof in ("public", "wide"):
        sub = [r for r in rows if r["profile"] == prof]
        if not sub:
            continue
        print(f"--- {prof} ({len(sub)} scenes)")
        for arm in arms:
            e = np.array([v for r in sub for v in r[arm]["errs"].values() if v is not None])
            miss = sum(v is None for r in sub for v in r[arm]["errs"].values())
            cp = np.array([r[arm][f"{c}_pos_mm"] for r in sub for c in ("left", "right")])
            cr = np.array([r[arm][f"{c}_rot_deg"] for r in sub for c in ("left", "right")])
            print(f"{arm:7s} cam pos med {np.median(cp):5.1f} p90 {np.percentile(cp, 90):5.1f} mm  rot med "
                  f"{np.median(cr):4.2f} p90 {np.percentile(cr, 90):4.2f} deg | parts {len(e):3d} (+{miss} unseen) "
                  f"xy med {np.median(e):5.1f} p90 {np.percentile(e, 90):5.1f}  >20 {(e > 20).mean():.2f}  "
                  f">50 {(e > 50).mean():.2f}")


def cmd_score(a) -> None:
    files = sorted(str(p) for p in Path(a.outdir).glob("*.pkl"))
    if a.limit:
        files = files[:a.limit]
    arms = tuple(a.arms.split(","))
    rows = []

    def init():
        _init_score()
        _W["arms"], _W["arm_steps"] = arms, a.arm_steps
    with get_context("fork").Pool(a.workers, initializer=init) as pool, open(a.out, "w") as fh:
        for r in pool.imap_unordered(score_one, files):
            rows.append(r)
            fh.write(json.dumps(r) + "\n")
            fh.flush()
    summary(rows, arms)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("jobs")
    c.add_argument("outdir")
    c.add_argument("--pack", default="configs/census_evalcap")
    c.add_argument("--steps", type=int, default=48)
    c.add_argument("--workers", type=int, default=3)
    s = sub.add_parser("score")
    s.add_argument("outdir")
    s.add_argument("out")
    s.add_argument("--arms", default="base,wide2,oracle")
    s.add_argument("--arm-steps", type=int, default=24)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    if a.cmd == "capture":
        cmd_capture(a)
    else:
        cmd_score(a)


if __name__ == "__main__":
    main()
