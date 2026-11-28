"""Step-0 perception attribution (issue #117): where do 40-160 mm step-0 position errors and small-part size misreads
come from? Render + perceive only (one reset per job, no episode).

For each (task, seed, profile) job: reset the engine, build the judged request, run the package's perception
Estimator at step 0 with eval-only hooks that capture the detector's 2D detections per view, the (self-calibrated)
cameras and the raw multi-view clusters. Next to them, from the simulator: every true part's kit / pose class /
position, and per camera (TRUE MuJoCo camera) its projection, in-image and truncation, a ray-cast visibility fraction
(occlusion by the fixture, other parts, the arm), the camera distance and the local table brightness.

    python tools/step0_attrib.py run --pack configs/fastener_tasks_hl1 --limit 2 --out /tmp/a.jsonl     # local
    modal run tools/step0_attrib.py --pack configs/fastener_tasks_hl1 --out /tmp/a.jsonl               # fan-out
    python tools/step0_attrib.py report /tmp/a.jsonl [...]

Measurement only: nothing here changes what the policy does.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "tools"), str(ROOT / "submission" / "teacher"),
           str(ROOT / "submission" / "teacher" / "ghost" / "perception")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_S: dict = {}
VIEWS = ("left", "right", "wrist")


def _init(pack: str) -> None:
    import eval_suite_fastener as s
    s.init_worker("perception", pack, False)
    _S["s"] = s
    _S["pack"] = pack
    from vlm_local.classical import detector as D
    if not getattr(D, "_s0_hooked", False):
        orig = D.reconstruct_parts

        def hooked(part_dets_by_view, cams, imgs_rgb, fixture_info):
            out = orig(part_dets_by_view, cams, imgs_rgb, fixture_info)
            _S.setdefault("calls", []).append({"dets": part_dets_by_view, "cams": cams, "raw": out,
                                               "fix": {k: fixture_info.get(k) for k in ("fixture_position", "fixture_yaw")}})
            return out
        D.reconstruct_parts = hooked
        D._s0_hooked = True


def _true_cams(env):
    """name -> vision.Camera built from the MuJoCo camera (the jittered tripods on the eval profile)."""
    import mujoco
    import numpy as np
    from vlm_local.classical import vision as V
    m, d = env.model, env.data
    out = {}
    for i in range(m.ncam):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, i) or ""
        role = next((v for v in VIEWS if nm == v or nm.endswith(v) or nm.endswith("/" + v)), None)
        if role is None or role in out:
            continue
        out[role] = V.Camera(role, np.asarray(d.cam_xpos[i], float).copy(), np.asarray(d.cam_xmat[i], float).reshape(3, 3).copy(),
                             float(m.cam_fovy[i]), 640, 360)
    return out


def _samples(kit, R, pos):
    """Points on a part's surface-ish envelope (world): centre, along the body axes at +-0.45 of the extents."""
    import numpy as np
    if kit.shape == "bolt":
        full = kit.length + kit.head_height
        ext = (0.5 * full, 0.45 * kit.across_flats, 0.45 * kit.across_flats)
    elif kit.shape == "nut":
        ext = (0.45 * kit.across_flats, 0.45 * kit.across_flats, 0.45 * kit.thickness)
    else:
        ext = (0.45 * kit.outer_diameter, 0.45 * kit.outer_diameter, 0.45 * kit.thickness)
    pts = [pos]
    for ax in range(3):
        for sgn in (-1, 1):
            pts.append(pos + sgn * ext[ax] * R[:, ax])
    return np.asarray(pts)


def _vis(env, cam, pts, body_id: int) -> float:
    """Fraction of sample points whose ray from the camera reaches the part (first hit is the part's own body)."""
    import mujoco
    import numpy as np
    m, d = env.model, env.data
    gg = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    gid = np.zeros(1, dtype=np.int32)
    ok = 0
    for p in pts:
        v = p - cam.pos
        dist = float(np.linalg.norm(v))
        v = v / dist
        h = mujoco.mj_ray(m, d, cam.pos, v, gg, 1, -1, gid)
        if h < 0 or h >= dist - 0.004:
            ok += 1
        elif gid[0] >= 0 and int(m.geom_bodyid[gid[0]]) == body_id:
            ok += 1
    return ok / len(pts)


def _gray(img):
    import numpy as np
    return (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.float32)


def _det_dict(d) -> dict:
    return {"cls": d.class_name, "kind": d.kind, "conf": round(float(d.conf), 3),
            "xyxy": [round(float(v), 1) for v in d.xyxy],
            "k": [[round(float(d.kpts_xy[i, 0]), 1), round(float(d.kpts_xy[i, 1]), 1), round(float(d.kpts_conf[i]), 2)]
                  for i in range(min(3, len(d.kpts_xy)))]}


def run_job(job) -> dict:
    import numpy as np
    task, seed, profile = job[0], int(job[1]), (job[2] if len(job) > 2 else "public")
    s = _S["s"]
    m = s._S["mod"]
    cell = m._W["cell"]
    t0 = time.time()
    row = {"task": task, "seed": seed, "profile": profile, "pack": _S["pack"]}
    try:
        from rc.common.types import obs_to_envelope
        env = cell._get(task)
        env.profile = profile
        obs = cell.reset(task, seed)
        env_d = obs_to_envelope(obs, f"{task}-{seed}-p", cameras=("wrist", "left", "right"), goal_camera="goal")
        env_d["step"] = 0
        from ghost.perception import Estimator, _decode
        from ghost import fastener_state as GFS
        _S["calls"] = []
        est = Estimator()
        t1 = time.perf_counter()
        est.update(env_d, 0)
        row["ms"] = round(1000 * (time.perf_counter() - t1), 1)
        row["instruction"] = str(env_d.get("instruction") or "")
        # ---- truth
        from rc.oracle.fastener_state import TruthSource
        ts = TruthSource(cell).observe(0)
        base = np.asarray(env.data.xpos[env.model.body("base_link").id], float)
        tcams = _true_cams(env)
        imgs = {v: _decode((env_d.get("images") or {}).get(v)) for v in VIEWS}
        grays = {v: (_gray(im) if im is not None else None) for v, im in imgs.items()}
        row["img_med"] = {v: (round(float(np.median(g)), 1) if g is not None else None) for v, g in grays.items()}
        row["goals_true"] = [{"part": g.part, "seat": g.seat, "on": g.on} for g in ts.goals]
        decoys = {d.part for d in (*(env.task.decoys or ()), *getattr(env, "_clutter_decoys", ()))}
        tparts = []
        for n, p in ts.parts.items():
            pw = np.asarray(p.pos, float) + base
            if pw[2] < -0.1:
                continue
            k = GFS.KIT[p.kit_id]
            pts = _samples(k, np.asarray(p.R, float), pw)
            views = {}
            for v, c in tcams.items():
                u, vv, dep = c.project(pts)
                inside = (dep > 0) & (u >= 0) & (u < 640) & (vv >= 0) & (vv < 360)
                bb = [float(u.min()), float(vv.min()), float(u.max()), float(vv.max())]
                g = grays.get(v)
                bg = None
                if g is not None:
                    x0, y0, x1, y1 = (int(max(0, min(639, bb[0] - 12))), int(max(0, min(359, bb[1] - 12))),
                                      int(max(1, min(640, bb[2] + 12))), int(max(1, min(360, bb[3] + 12))))
                    if x1 > x0 + 2 and y1 > y0 + 2:
                        patch = g[y0:y1, x0:x1].copy()
                        ix0, iy0 = int(max(0, bb[0] - x0)), int(max(0, bb[1] - y0))
                        ix1, iy1 = int(min(x1 - x0, bb[2] - x0)), int(min(y1 - y0, bb[3] - y0))
                        mask = np.ones(patch.shape, bool)
                        if ix1 > ix0 and iy1 > iy0:
                            mask[iy0:iy1, ix0:ix1] = False
                        if mask.any():
                            bg = round(float(np.median(patch[mask])), 1)
                views[v] = {"uv": [round(float(u[0]), 1), round(float(vv[0]), 1)], "depth": round(float(dep[0]), 3),
                            "in": bool(inside[0]), "in_frac": round(float(inside.mean()), 2),
                            "bb": [round(x, 1) for x in bb], "vis": round(_vis(env, c, pts, env.part_body[n]), 2),
                            "bg": bg}
            tparts.append({"name": n, "kit": p.kit_id, "shape": k.shape, "cls": p.cls(), "pos": [round(float(x), 4) for x in p.pos],
                           "R0": [round(float(x), 3) for x in np.asarray(p.R)[:, 0]],
                           "R2": [round(float(x), 3) for x in np.asarray(p.R)[:, 2]],
                           "goal": any(g.part == n or g.on == n for g in ts.goals), "decoy": n in decoys, "views": views})
        row["truth"] = tparts
        row["base"] = [round(float(x), 4) for x in base]
        # ---- perception internals (first reconstruct_parts call = step 0)
        calls = _S.get("calls") or []
        if calls:
            c0 = calls[0]
            row["dets"] = {v: [_det_dict(d) for d in ds] for v, ds in (c0["dets"] or {}).items()}
            row["cams_est"] = {v: {"pos": [round(float(x), 4) for x in c.pos],
                                   "mat": [round(float(x), 5) for x in np.asarray(c.mat).ravel()],
                                   "fovy": float(c.fovy_deg)} for v, c in (c0["cams"] or {}).items() if v in VIEWS}
            row["cams_true"] = {v: {"pos": [round(float(x), 4) for x in c.pos],
                                    "mat": [round(float(x), 5) for x in np.asarray(c.mat).ravel()],
                                    "fovy": float(c.fovy_deg)} for v, c in tcams.items()}
            row["raw"] = [{"kind": r.get("kind"), "cls": r.get("class_name"), "pos": [round(float(x), 4) for x in r["position"]],
                           "views": r.get("views"), "uv": r.get("uv_by_view"), "conf": round(float(r.get("confidence", 0)), 3),
                           "pose": r.get("pose")} for r in (c0["raw"] or [])]
            row["n_calls"] = len(calls)
        # ---- the Estimator's step-0 state (obs frame) and plan
        st = est._out(est.state)
        row["est"] = [{"name": n, "kit": p.kit_id, "cls": p.cls(), "conf": round(float(p.confidence), 3),
                       "pos": [round(float(x), 4) for x in p.pos]} for n, p in st.parts.items()]
        row["plan"] = [{"part": g.part, "seat": g.seat, "on": g.on} for g in st.goals]
        row["ordered"] = bool(st.ordered)
        row["fixture_err_mm"] = round(1000 * float(np.hypot(st.fixture.x - ts.fixture.x, st.fixture.y - ts.fixture.y)), 1)
        row["log"] = [x for x in est.log if x.get("kind") in ("dedup", "dedup_single_view", "plan")]
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["trace"] = traceback.format_exc()[-2500:]
    row["wall_s"] = round(time.time() - t0, 1)
    return row


def make_jobs(pack: str, seeds: str = "", profile: str = "public", seed_offset: int = 0) -> list:
    if seeds:
        from eval_fastener import parse_seeds

        from tools.fastener_pack import pack_ids
        return [[t, s, profile] for t in pack_ids(ROOT / pack) for s in parse_seeds(seeds)]
    jobs = json.loads((ROOT / pack / "meta" / "jobs.json").read_text())
    return [[j[0], int(j[1]) + seed_offset, j[2]] for j in jobs]


# ------------------------------------------------------------------ Modal fan-out (CPU, step 0 only)
try:
    import modal
except ImportError:  # pragma: no cover
    modal = None

if modal is not None:
    ENGINE = Path(os.environ.get("RC_ENGINE", "/home/deploy/team/pack-60b22ac/x/reality-check-practice/engine"))
    WEIGHTS = Path(os.environ.get("RC_WEIGHTS_DIR", "/home/deploy/team/weights-det-real-v3/det_real_v3"))
    MAXC = int(os.environ.get("RC_MODAL_MAX", "40"))
    IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4", ".cache",
              "**/.cache", "notes"]
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
        .pip_install("torch==2.15.0", "torchvision==0.29.2", index_url="https://download.pytorch.org/whl/cpu")
        .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                     "scipy==1.18.1", "pyyaml==6.0.4", "ultralytics==8.4.216")
        .env({"RC_ENGINE": "/engine", "RC_WEIGHTS_DIR": "/weights", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "2",
              "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", "YOLO_OFFLINE": "1"})
        .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
        .add_local_dir(str(WEIGHTS), "/weights", ignore=IGNORE)
        .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
    )
    app = modal.App(os.environ.get("RC_MODAL_APP", "alex-step0-attrib"), image=image)

    @app.function(cpu=2.0, memory=6144, timeout=3600, max_containers=MAXC, retries=1)
    def probe_chunk(jobs: list, pack: str, env_vars: dict) -> list:
        os.environ.update(env_vars or {})
        os.chdir("/repo")
        for p in ("/repo", "/repo/tools", "/repo/submission/teacher", "/repo/submission/teacher/ghost/perception"):
            if p not in sys.path:
                sys.path.insert(0, p)
        import step0_attrib as g
        if g._S.get("pack") != pack:
            g._init(pack)
        out = []
        for j in jobs:
            r = g.run_job(j)
            r["env"] = env_vars
            out.append(r)
        return out

    @app.local_entrypoint()
    def main(pack: str = "configs/fastener_tasks_hl1", seeds: str = "", profile: str = "public", seed_offset: str = "0",
             limit: int = 0, chunk: int = 6, out: str = "/tmp/s0.jsonl", env_vars: str = "", tasks: str = ""):
        jobs = [j for off in seed_offset.split(",") for j in make_jobs(pack, seeds, profile, int(off))]
        if tasks:
            jobs = [j for j in jobs if j[0] in tasks.split(",")]
        if limit:
            jobs = jobs[:limit]
        ev = dict(kv.split("=", 1) for kv in env_vars.split(",") if kv)
        chunks = [jobs[i:i + chunk] for i in range(0, len(jobs), chunk)]
        print(f"[s0] {len(jobs)} jobs in {len(chunks)} chunks, pack={pack}, env={ev}, engine={ENGINE}, weights={WEIGHTS}",
              flush=True)
        n = 0
        with Path(out).open("a") as fh:
            for rows in probe_chunk.map(chunks, kwargs={"pack": pack, "env_vars": ev}, order_outputs=False,
                                        return_exceptions=True):
                if isinstance(rows, Exception):
                    print(f"[s0] chunk error {rows!r}", flush=True)
                    continue
                for r in rows:
                    fh.write(json.dumps(r, default=str) + "\n")
                    n += 1
                fh.flush()
                print(f"[s0] {n} rows ({rows[0]['task']} {rows[0].get('error', '')})", flush=True)
        print("[s0] DONE", n, flush=True)


def cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--pack", default="configs/fastener_tasks_hl1")
    ap.add_argument("--limit", type=int, default=2)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--profile", default="public")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    jobs = make_jobs(a.pack, a.seeds, a.profile, a.seed_offset)
    if a.tasks:
        jobs = [j for j in jobs if j[0] in a.tasks.split(",")]
    jobs = jobs[: a.limit] if a.limit else jobs
    _init(a.pack)
    fh = open(a.out, "a") if a.out else None
    for j in jobs:
        r = run_job(j)
        line = json.dumps(r, default=str)
        print(line[:1500] if not fh else f"{r['task']} {r['seed']} {r.get('error', '')} {r['wall_s']}s", flush=True)
        if fh:
            fh.write(line + "\n")
            fh.flush()


if __name__ == "__main__":
    cli()
