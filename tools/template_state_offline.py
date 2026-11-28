"""Offline accuracy of the template-lookup pose state (RC_TEMPLATE_STATE=shadow) vs the current classical rules,
against engine truth, on fresh train-like scenes (v3 / v4 / coverage / G2 / public; never hl1 / jl1 / champion_gate).

Per scene (one process per scene, packed 12 per L40S): reset, step-0 perception through the judged package's
Estimator (ghost.perception.CellPerceptionSource, det weights in /weights) with the template classifier in shadow
mode, then wrist re-looks above every true bolt / nut on the table at the teacher's look heights (site 0.14 / 0.22 m
above the part, xy +-1 cm, any wrist yaw), each through Estimator._wrist_relook. Rows:
  s0      per true part: truth class, classical raw (reconstruct_parts pose_hint), classical final (Estimator state),
          teacher-effective (Teacher.state_of: 'standing' next to a block face -> tilted), template class + margin
  relook  per wrist look: truth, classical before / after (#105 nut fit included), template (bolts)

    MODAL_PROFILE=naturefiaqueduct RC_ENGINE=<a4979fc>/engine RC_WEIGHTS_DIR=<det_alex_v1> \
        modal run tools/template_state_offline.py --plan plan.json --out rows.jsonl
    python tools/template_state_offline.py report rows.jsonl
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKS = {"v3": "configs/fastener_tasks_v3", "v4": "configs/fastener_tasks_v4", "cov": "configs/fastener_coverage_v1",
         "g2": "configs/fastener_stress_v1"}
_W: dict = {}


def bolt_class(R) -> str:
    az = float(R[2, 0])
    if abs(az) < math.sin(math.radians(20)):
        return "lying"
    if az < -math.cos(math.radians(10)):
        return "standing"
    if az > math.sin(math.radians(20)):
        return "head_up"
    return "leaning"


def flat_class(R) -> str:
    nz = abs(float(R[2, 2]))
    if nz > math.cos(math.radians(25)):
        return "flat"
    if nz < math.sin(math.radians(25)):
        return "on_edge"
    return "tilted"


NORM = {"lying": "lying", "flat": "flat", "standing": "standing", "tilted": "leaning", "leaning": "leaning",
        "on_edge": "on_edge", "": "?"}


def _setup(repo: str = "/repo") -> None:
    for p in (repo, f"{repo}/tools", f"{repo}/submission/teacher", f"{repo}/submission/teacher/ghost/perception"):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(repo)
    os.environ.setdefault("RC_TEMPLATE_STATE", "shadow")
    from fastener_pack import register_pack
    for p in PACKS.values():
        if (Path(repo) / p).is_dir():
            register_pack(p)
    from rc_engine.tasks import variation
    variation.load_eval_profile(Path(repo) / "configs/fastener_tasks_v4")
    from rc.sim.tabletop_env import TabletopCell
    _W["cell"] = TabletopCell()


def _truth(e):
    import numpy as np
    out = {}
    for n, tp in e._parts.items():
        pos, R = e.part_pose(n)
        pos, R = np.asarray(pos, float), np.asarray(R, float).reshape(3, 3)
        if pos[2] < -0.05:
            continue
        sh = tp.part.shape
        out[n] = {"kit": tp.part.part_id, "shape": sh, "pos": pos, "R": R,
                  "cls": bolt_class(R) if sh == "bolt" else flat_class(R)}
    return out


def _nearest(pos, shape, truth, maxd=0.06):
    import numpy as np
    best = None
    for n, t in truth.items():
        if t["shape"] != shape:
            continue
        d = float(np.linalg.norm(np.asarray(pos, float)[:2] - t["pos"][:2]))
        if d < maxd and (best is None or d < best[0]):
            best = (d, n)
    return best


def _ang(a, b, mod180=False) -> float:
    import numpy as np
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = float(a @ b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12)
    d = math.degrees(math.acos(max(-1.0, min(1.0, c))))
    return min(d, 180 - d) if mod180 else d


def run_scene(job) -> list[dict]:
    import mujoco
    import numpy as np
    from types import SimpleNamespace
    pack, task, seed, profile = job
    cell = _W["cell"]
    rows: list[dict] = []
    key = {"pack": pack, "task": task, "seed": int(seed), "profile": profile}
    try:
        import ghost.perception as GP
        from ghost.fastener_teacher import Teacher, TeacherConfig
        import importlib
        cell._get(task).profile = "public" if profile == "public" else "eval"
        cell.reset(task, int(seed), nudge=False)
        e = cell.env
        key["profile_played"] = str(getattr(cell._get(task), "profile", "?"))
        truth = _truth(e)
        src = GP.CellPerceptionSource(cell)
        TS = importlib.import_module(src.est.D.__name__.rsplit(".", 1)[0] + ".template_state")
        t0 = time.time()
        TS.RELOOKS.clear()
        src.observe(0)
        key["s0_s"] = round(time.time() - t0, 2)
        est = src.est
        last = list(TS.LAST)
        st = est.state
        cfg = TeacherConfig()
        fake = SimpleNamespace(s=st, cfg=cfg)
        # template / raw classical per raw cluster -> truth
        raw_by_truth: dict[str, dict] = {}
        for r in last:
            if "error" in r:
                continue
            m = _nearest(r["pos"], r["kind"], truth)
            if m is None:
                continue
            if m[1] not in raw_by_truth or len(r["views"]) > len(raw_by_truth[m[1]]["views"]):
                raw_by_truth[m[1]] = r
        est_by_truth: dict[str, tuple] = {}
        for pn, p in st.parts.items():
            if p.shape not in ("bolt", "nut"):
                continue
            m = _nearest(p.pos, p.shape, truth)
            if m is not None and (m[1] not in est_by_truth or m[0] < est_by_truth[m[1]][0]):
                est_by_truth[m[1]] = (m[0], pn)
        for tn, t in truth.items():
            if t["shape"] not in ("bolt", "nut") or t["pos"][2] > 0.09:
                continue
            row = dict(key, type="s0", part=tn, kit=t["kit"], shape=t["shape"], truth=t["cls"])
            r = raw_by_truth.get(tn)
            if r is not None:
                tm = "flat" if (t["shape"] == "nut" and r["tmpl"] == "lying") else r["tmpl"]
                raw = "flat" if (t["shape"] == "nut" and r["classical"] == "lying") else NORM.get(r["classical"], r["classical"])
                row.update(raw=raw, tmpl=tm, margin=r["margin"],
                           iou=r["iou"], views=r["views"], ms=r["ms"], det_kit=r["kit"])
                if r.get("tmpl_axis") is not None:
                    a = r["tmpl_axis"]
                    if t["shape"] == "bolt":
                        row["tmpl_axis_err"] = round(_ang(a, t["R"][:, 0]), 1)
                    elif r["tmpl"] == "on_edge":
                        row["tmpl_axis_err"] = round(_ang(a, t["R"][:, 2], True), 1)
            em = est_by_truth.get(tn)
            if em is not None:
                p = st.parts[em[1]]
                c = p.cls()
                row["est"] = NORM.get(c, c)
                eff = c
                if c == "standing" and p.shape == "bolt" and Teacher._lean_face(fake, p) is not None:
                    eff = "tilted"
                row["teacher"] = NORM.get(eff, eff)
                row["est_xy_mm"] = round(1000 * em[0], 1)
                if t["shape"] == "bolt":
                    row["est_axis_err"] = round(_ang(p.R[:, 0], t["R"][:, 0]), 1)
                elif c == "on_edge":
                    row["est_axis_err"] = round(_ang(p.R[:, 2], t["R"][:, 2], True), 1)
                row["est_name"] = em[1]
            rows.append(row)
        # wrist re-looks
        KM = importlib.import_module(src.est.D.__name__.rsplit(".", 1)[0] + ".kinematics")
        HOME_Q, BoundedDampedIK, down_mat = KM.HOME_Q, KM.BoundedDampedIK, KM.down_mat
        ik = BoundedDampedIK()
        rng = random.Random(int(seed) * 31 + len(task))
        step = 10
        for tn, t in truth.items():
            if t["shape"] not in ("bolt", "nut") or t["pos"][2] > 0.09 or tn not in est_by_truth:
                continue
            pn = est_by_truth[tn][1]
            for h in (0.14, 0.22):
                if pn not in est.state.parts:
                    break
                cur = est.state.parts[pn]
                before = NORM.get(cur.cls(), cur.cls())
                target = np.array([cur.pos[0] + rng.uniform(-0.01, 0.01), cur.pos[1] + rng.uniform(-0.01, 0.01),
                                   cur.pos[2] + h + rng.uniform(-0.01, 0.01)])
                q = np.asarray(ik.solve(target, down_mat(rng.uniform(-math.pi, math.pi)),
                                        np.asarray(HOME_Q, float)).q, float)
                e.data.qpos[:6] = q
                e.data.qvel[:] = 0
                mujoco.mj_forward(e.model, e.data)
                cell._obs = cell._to_obs(e._obs(), step)
                obs = src._env(cell.observe(), "cell", cameras=("wrist", "left", "right"), goal_camera="goal",
                               jpeg_quality=src.q)
                obs["step"] = step
                n_before = len(TS.RELOOKS)
                nlog = len(est.log)
                t1 = time.time()
                ok = est._wrist_relook(obs, step, pn)
                dt = time.time() - t1
                after = est.state.parts.get(pn)
                row = dict(key, type="relook", part=tn, kit=t["kit"], shape=t["shape"], truth=t["cls"], h=h,
                           ok=bool(ok), before=before, after=NORM.get(after.cls(), after.cls()) if after else None,
                           relook_s=round(dt, 3), events=[x.get("kind") for x in est.log[nlog:]])
                if after is not None:
                    if t["shape"] == "bolt":
                        row["after_axis_err"] = round(_ang(after.R[:, 0], t["R"][:, 0]), 1)
                    elif after.cls() == "on_edge":
                        row["after_axis_err"] = round(_ang(after.R[:, 2], t["R"][:, 2], True), 1)
                for x in est.log[nlog:]:
                    if x.get("kind") == "relook" and "fit" in x:
                        row["fit"] = x["fit"]
                if len(TS.RELOOKS) > n_before:
                    tr = TS.RELOOKS[-1]
                    row.update(tmpl=tr["tmpl"], margin=tr["margin"], iou=tr["iou"], ms=tr["ms"])
                rows.append(row)
                step += 10
        rows.append(dict(key, type="scene", ok=True, ts_stats=dict(TS.STATS)))
    except Exception as exc:  # noqa: BLE001
        rows.append(dict(key, type="scene", ok=False, error=f"{type(exc).__name__}: {exc}",
                         tb=traceback.format_exc()[-1500:]))
    return rows


# ------------------------------------------------------------------------------------------------- Modal

if os.environ.get("RC_ENGINE") and os.environ.get("RC_WEIGHTS_DIR") and "report" not in sys.argv[1:2] \
        and "local" not in sys.argv[1:2]:
    import modal
    ENGINE = Path(os.environ["RC_ENGINE"])
    WEIGHTS = Path(os.environ["RC_WEIGHTS_DIR"])
    GPU = os.environ.get("RC_MODAL_GPU", "L40S") or None
    PROCS = int(os.environ.get("RC_MODAL_PROCS", "12"))
    IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4", "notes",
              "configs/fastener_tasks_hl1", "configs/fastener_tasks_jl1", "configs/judged_like_v1",
              "configs/champion_gate"]
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
        .pip_install("torch==2.15.0", "torchvision==0.29.2")
        .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                     "scipy==1.18.1", "pyyaml==6.0.4", "ultralytics==8.4.216")
        .env({"RC_ENGINE": "/engine", "RC_WEIGHTS_DIR": "/weights", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "1",
              "MUJOCO_GL": "egl" if GPU else "osmesa", "PYOPENGL_PLATFORM": "egl" if GPU else "osmesa",
              "YOLO_OFFLINE": "1", "RC_TEMPLATE_STATE": "shadow",
              **{k: v for k, v in os.environ.items() if k.startswith("RC_TEMPLATE_")}})
        .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
        .add_local_dir(str(WEIGHTS), "/weights", ignore=IGNORE)
        .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
    )
    app = modal.App(os.environ.get("RC_MODAL_APP", "alex-tmplstate-offline"), image=image)

    @app.function(gpu=GPU, cpu=float(PROCS + 2), memory=3072 * PROCS + 4096, timeout=2 * 3600,
                  max_containers=int(os.environ.get("RC_MODAL_MAX", "4")), retries=0)
    def batch(jobs: list) -> list:
        from multiprocessing import get_context
        sys.path.insert(0, "/engine")
        out = []
        with get_context("spawn").Pool(PROCS, initializer=_setup) as pool:
            for rows in pool.imap_unordered(run_scene, jobs):
                out.extend(rows)
        return out

    @app.local_entrypoint()
    def main(plan: str, out: str, per_call: int = 48):
        jobs = json.loads(Path(plan).read_text())
        chunks = [jobs[i:i + per_call] for i in range(0, len(jobs), per_call)]
        print(f"[tmpl] {len(jobs)} scenes in {len(chunks)} calls", flush=True)
        t0 = time.time()
        with open(out, "w") as f:
            for i, rows in enumerate(batch.map(chunks, order_outputs=False, return_exceptions=True)):
                if isinstance(rows, Exception):
                    print(f"[tmpl] call error {rows!r}", flush=True)
                    continue
                for r in rows:
                    f.write(json.dumps(r, default=float) + "\n")
                f.flush()
                nerr = sum(1 for r in rows if r.get("type") == "scene" and not r.get("ok"))
                print(f"[tmpl] {i + 1}/{len(chunks)} rows {len(rows)} scene_err {nerr} {time.time() - t0:.0f}s",
                      flush=True)


# ------------------------------------------------------------------------------------------------- report

def report(paths: list[str], split: str = "all") -> str:
    from collections import Counter
    rows = []
    for p in paths:
        rows += [json.loads(l) for l in open(p) if l.strip()]
    if split != "all":
        rows = [r for r in rows if (r.get("seed", 0) % 2 == (0 if split == "tune" else 1))]
    scenes = [r for r in rows if r["type"] == "scene"]
    lines = [f"scenes {len(scenes)} ok {sum(1 for r in scenes if r.get('ok'))} split {split}"]
    s0 = [r for r in rows if r["type"] == "s0"]

    def acc(rs, key, truth_set, pos):
        """fraction of rows with truth in truth_set read as `pos` by `key` (None counts as wrong)."""
        sel = [r for r in rs if r["truth"] in truth_set]
        if not sel:
            return "n/a"
        k = sum(1 for r in sel if (r.get(key) or "?") == pos)
        return f"{k}/{len(sel)} ({100.0 * k / len(sel):.0f}%)"

    def dec(r, fallback="raw"):
        return r.get("tmpl") or r.get(fallback)

    for shape, classes in (("bolt", ("lying", "standing", "leaning")), ("nut", ("flat", "on_edge"))):
        rs = [r for r in s0 if r["shape"] == shape]
        lines.append(f"\n## step 0 {shape}: {len(rs)} true parts ({Counter(r['truth'] for r in rs)})")
        lines.append("truth -> | raw classical | est (final) | teacher-eff | template (abstain=?) | template else raw")
        for c in classes:
            sel = [r for r in rs if r["truth"] == c]
            for r in sel:
                r["_tr"] = dec(r, "raw") if r.get("raw") is not None else None
                r["_te"] = r.get("tmpl") or r.get("teacher")
            tgt = "flat" if c == "flat" else c
            lines.append(f"{c:9s} | {acc(sel, 'raw', {c}, tgt)} | {acc(sel, 'est', {c}, tgt)} | "
                         f"{acc(sel, 'teacher', {c}, tgt)} | {acc(sel, 'tmpl', {c}, tgt)} | {acc(sel, '_te', {c}, tgt)}")
            conf = Counter((r.get("teacher") or "miss", r.get("tmpl") or "abst") for r in sel)
            lines.append(f"    (teacher, template) pairs: {dict(conf.most_common(8))}")
        ab = [r for r in rs if r.get("tmpl") is None and r.get("raw") is not None]
        lines.append(f"template abstained {len(ab)}/{sum(1 for r in rs if r.get('raw') is not None)}")
        ae = [r["tmpl_axis_err"] for r in rs if r.get("tmpl_axis_err") is not None and r.get("tmpl") == r["truth"]]
        ee = [r["est_axis_err"] for r in rs if r.get("est_axis_err") is not None and r.get("est") == r["truth"]]
        if ae:
            ae.sort()
            lines.append(f"template axis err (correct class) med {ae[len(ae) // 2]} p90 {ae[int(0.9 * len(ae))]} n={len(ae)}")
        if ee:
            ee.sort()
            lines.append(f"classical axis err (correct class) med {ee[len(ee) // 2]} p90 {ee[int(0.9 * len(ee))]} n={len(ee)}")
    rl = [r for r in rows if r["type"] == "relook" and r.get("ok")]
    for shape, classes in (("bolt", ("lying", "standing", "leaning")), ("nut", ("flat", "on_edge"))):
        rs = [r for r in rl if r["shape"] == shape]
        lines.append(f"\n## wrist re-look {shape}: {len(rs)} looks")
        lines.append("truth -> | classical before | classical after | template | template else after")
        for c in classes:
            sel = [r for r in rs if r["truth"] == c]
            for r in sel:
                r["_te"] = r.get("tmpl") or r.get("after")
            lines.append(f"{c:9s} | {acc(sel, 'before', {c}, c)} | {acc(sel, 'after', {c}, c)} | "
                         f"{acc(sel, 'tmpl', {c}, c)} | {acc(sel, '_te', {c}, c)}")
    ms = sorted(r["ms"] for r in s0 if r.get("ms") is not None)
    if ms:
        lines.append(f"\ntemplate ms per cluster: med {ms[len(ms) // 2]} p95 {ms[int(0.95 * len(ms))]} max {ms[-1]}")
    ms = sorted(r["ms"] for r in rl if r.get("ms") is not None)
    if ms:
        lines.append(f"template ms per bolt re-look: med {ms[len(ms) // 2]} p95 {ms[int(0.95 * len(ms))]} max {ms[-1]}")
    errs = [r for r in scenes if not r.get("ok")]
    if errs:
        lines.append(f"\nscene errors {len(errs)}: {errs[0].get('error')}")
    return "\n".join(lines)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "report":
    split = "all"
    args = sys.argv[2:]
    if "--split" in args:
        i = args.index("--split")
        split = args[i + 1]
        args = args[:i] + args[i + 2:]
    print(report(args, split))
elif __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "local":
    # python tools/template_state_offline.py local PACK TASK SEED PROFILE
    _setup(str(ROOT))
    for r in run_scene(tuple(sys.argv[2:5]) + (sys.argv[5] if len(sys.argv) > 5 else "public",)):
        print(json.dumps(r, default=float))
