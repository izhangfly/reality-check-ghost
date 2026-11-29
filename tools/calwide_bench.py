"""Step-0 tripod-calibration bench: RC_CAL_WIDE off vs on, one perception call per arm per scene.

For every true task part (clutter excluded), the xy distance to the nearest estimated part of the same kit, plus each
tripod calibration's public vs wide edge fit. No episode is run, so a scene costs ~1 s per arm (local, 3 workers).

    RC_ENGINE=... RC_WEIGHTS_DIR=... MUJOCO_GL=cgl python tools/calwide_bench.py JOBS.json OUT.jsonl
    JOBS.json: [[task, seed, "public" | "wide"], ...]; --pack (default configs/census_evalcap) needs profiles/eval.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_W: dict = {}


def _init(pack: str) -> None:
    os.chdir(str(ROOT))
    for p in (str(ROOT / "submission" / "teacher"), str(ROOT / "tools"), str(ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import eval_teacher_submission as m
    m._init("perception", pack, True, "official", False, "", None)
    from rc_engine.tasks import variation
    if variation.load_eval_profile(pack) is None:
        raise SystemExit(f"{pack} needs profiles/eval.json")
    _W["m"], _W["cal"] = m, []


def _wrap_calibration() -> None:
    for name, mod in list(sys.modules.items()):
        if name.endswith("classical.vision") and hasattr(mod, "_calibrate_side_camera") and \
                not hasattr(mod, "_bench_wrapped"):
            orig = mod._calibrate_side_camera

            def wrapped(*a, _o=orig, **k):
                cam, info = _o(*a, **k)
                _W["cal"].append({"cam": a[1], **info.get("wide", {})})
                return cam, info
            mod._calibrate_side_camera = wrapped
            mod._bench_wrapped = True


def one(job) -> dict:
    task, seed, profile = job
    from policy.teacher import TeacherPolicy
    from rc.common.types import obs_to_envelope
    cell = _W["m"]._W["cell"]
    cell._get(task).profile = "eval" if profile == "wide" else "public"
    out = {"task": task, "seed": seed, "profile": profile}
    for arm in ("off", "on"):
        os.environ["RC_CAL_WIDE"] = "1" if arm == "on" else "0"
        obs = cell.reset(task, seed, nudge=False)
        pol = TeacherPolicy()
        pol.load()
        _wrap_calibration()
        _W["cal"].clear()
        env_d = obs_to_envelope(obs, f"{task}-{seed}-{arm}", cameras=("wrist", "left", "right"), goal_camera="goal")
        t0 = time.perf_counter()
        pol.act(env_d)
        dt = time.perf_counter() - t0
        env = cell.env
        errs = {}
        for n in env.part_body:
            if n.startswith("clutter"):
                continue
            kit, p = env._parts[n].part.part_id, np.asarray(env.part_pose(n)[0])
            ds = [float(np.linalg.norm(q.pos[:2] - p[:2])) for q in pol.state.parts.values() if q.kit_id == kit]
            errs[n] = round(1000 * min(ds), 1) if ds else None
        out[arm] = {"errs": errs, "act_s": round(dt, 2), "cal": list(_W["cal"])}
    ep = getattr(cell.env, "episode", None)
    if ep is not None and ep.camera_offset:
        out["cam_off_mm"] = {k: np.round(np.asarray(v[0]) * 1000, 1).tolist() for k, v in ep.camera_offset.items()}
    return out


def summary(rows: list) -> None:
    for prof in ("public", "wide"):
        for arm in ("off", "on"):
            e = np.array([v for r in rows if r["profile"] == prof for v in r[arm]["errs"].values() if v is not None])
            if not len(e):
                continue
            print(f"{prof:6s} RC_CAL_WIDE {arm:3s} parts {len(e):3d} median {np.median(e):5.1f} mm  p90 "
                  f"{np.percentile(e, 90):5.1f}  >20 mm {(e > 20).mean():.2f}  >50 mm {(e > 50).mean():.2f}  "
                  f">80 mm {(e > 80).mean():.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("out")
    ap.add_argument("--pack", default="configs/census_evalcap")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    jobs = [tuple(j) for j in json.loads(Path(a.jobs).read_text())]
    rows = []
    with get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a.pack,)) as pool, \
            open(a.out, "w") as fh:
        for r in pool.imap_unordered(one, jobs):
            rows.append(r)
            fh.write(json.dumps(r) + "\n")
            fh.flush()
    summary(rows)


if __name__ == "__main__":
    main()
