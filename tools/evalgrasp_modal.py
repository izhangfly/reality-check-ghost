"""Eval-profile grasp/place census + paired A/B (camera path), every arm of a job in the SAME container.

    EG_RUN=census1 EG_ARMS=BASE_v3,BASE_a1 EG_JOBS=jobs_census.json modal run tools/evalgrasp_modal.py

Layout under $EG_ROOT (default /home/deploy/team/evalgrasp): pkgs/<pkg>/ (built judged packages), suite/v4 (stand-ins),
suite/cg/profiles/eval.json (champion-gate eval-like profile), arms.json, <jobs>.json, runs/<run>/<arm>.jsonl.
The hl1 pack (and its own eval profile) comes from $EG_HL1 (default /home/deploy/team/intmatrix/suite2/hl1).

A job is [task, seed, profile, profdir]: profile 'public' or 'eval'; profdir 'cg' or 'hl1' picks the eval.json that is
mounted as the engine's eval profile. With EG_CENSUS=1 each row also carries truth snapshots at every teacher phase
change (target estimate vs the nearest true part of its kit, the nearest other part and its gap, the parts in contact
with the robot, the pad gap), the start layout with touching pairs, and the full teacher event list.
Measurement only: the policy package is unchanged; arms differ only by package, detector weights and env flags.
"""
import json
import os
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
EG = Path(os.environ.get("EG_ROOT", "/home/deploy/team/evalgrasp"))
HL1 = Path(os.environ.get("EG_HL1", "/home/deploy/team/intmatrix/suite2/hl1"))
ENGINE = Path(os.environ.get("EG_ENGINE", "/home/deploy/team/pack-b19c5a6/x/reality-check-practice/engine"))
LOCAL = modal.is_local() and (EG / "arms.json").is_file()
ARMS_CFG = json.loads((EG / "arms.json").read_text()) if LOCAL else {}
ARMS = [a for a in os.environ.get("EG_ARMS", "").split(",") if a] if LOCAL else []
GPU = os.environ.get("EG_GPU", "L40S") or None
JPC = int(os.environ.get("EG_JPC", "3"))          # jobs per container (each runs every arm)
MAXC = int(os.environ.get("EG_MAX", "40"))
CENSUS = os.environ.get("EG_CENSUS", "1")
ACT_SCALE = float(os.environ.get("EG_ACT_SCALE", "5"))
IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4", ".cache",
          "**/.cache", "notes", "submission", "portal", "configs/planner_stress", "configs/fastener_corpus_v1.json"]
NPROC = max(1, len(ARMS)) * JPC

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.14.1", "torchvision==0.29.1")
    .pip_install("mujoco==4.0.1", "numpy==2.2.6", "opencv-contrib-python-headless==4.13.0.92", "pillow==13.0.0",
                 "scipy==1.18.1", "pyyaml==6.0.4", "ultralytics==8.4.216")
    .run_commands("pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python "
                  "opencv-contrib-python-headless", "pip install --no-deps opencv-contrib-python-headless==4.13.0.92")
    .env({"RC_ENGINE": "/engine", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "2",
          "MUJOCO_GL": "egl" if GPU else "osmesa", "PYOPENGL_PLATFORM": "egl" if GPU else "osmesa",
          "YOLO_OFFLINE": "1", "RC_TEACHER_LEAN_S": str(35 * ACT_SCALE), "RC_TEACHER_HOLD_S": str(50 * ACT_SCALE)})
    .add_local_dir(str(ENGINE), "/engine", ignore=[".git", "**/__pycache__"], copy=True)
    .add_local_dir(str(EG / "suite"), "/suite", copy=True)
    .add_local_dir(str(HL1), "/suite_hl1", copy=True)
)
for w in sorted({ARMS_CFG["arms"][a]["weights"] for a in ARMS}):
    image = image.add_local_dir(w, f"/weights/{Path(w).name}", ignore=["**/*.mp4"], copy=True)
for p in sorted({ARMS_CFG["arms"][a]["pkg"] for a in ARMS}):
    image = image.add_local_dir(str(EG / "pkgs" / p), f"/pkgs/{p}", ignore=["**/__pycache__"], copy=True)
image = image.add_local_dir(str(ROOT), "/harness", ignore=IGNORE)

app = modal.App(os.environ.get("EG_APP", "alex-evalgrasp"), image=image)


# ------------------------------------------------------------------ census hooks (truth, eval-only)

def _body_gap_mm(env, a: str, b: str, cap: float = 0.03) -> float:
    import mujoco
    m, d = env.model, env.data
    ba, bb = env.part_body[a], env.part_body[b]
    ga = [g for g in range(m.ngeom) if m.geom_bodyid[g] == ba]
    gb = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bb]
    best = cap
    for g1 in ga:
        for g2 in gb:
            dist = mujoco.mj_geomDistance(m, d, g1, g2, cap, None)
            best = min(best, dist)
    return round(1000 * best, 1)


def _live_parts(env) -> list:
    out = []
    for n in env.part_body:
        pos, _ = env.part_pose(n)
        if float(pos[2]) > -0.02:          # unused clutter waits under the table
            out.append(n)
    return out


def _kit(env, n: str) -> str:
    return env._parts[n].part.part_id


def _snap(cell, teacher, phase: str) -> dict:
    import numpy as np
    env = cell.env
    rec = {"st": int(teacher.step), "ph": phase}
    try:
        rec["touch"] = sorted(env._contact_parts())
    except Exception:  # noqa: BLE001
        pass
    try:
        rec["gap"] = round(1000 * float(teacher.r.gap()), 1)
    except Exception:  # noqa: BLE001
        pass
    if ":" not in phase:
        return rec
    name = phase.split(":", 1)[1]
    try:
        est = np.asarray(teacher.pose(name)[0], float)
        p = teacher.s.parts.get(name)
        kit = p.kit_id if p is not None else None
        rec["est"] = [round(float(v), 4) for v in est]
        live = _live_parts(env)
        cands = [n for n in live if kit is None or _kit(env, n) == kit]
        if cands:
            tn = min(cands, key=lambda n: float(np.linalg.norm(np.asarray(env.part_pose(n)[0]) - est)))
            tp = np.asarray(env.part_pose(tn)[0], float)
            rec["true"] = tn
            rec["err_mm"] = round(1000 * float(np.linalg.norm((tp - est)[:2])), 1)
            rec["ez_mm"] = round(1000 * float(tp[2] - est[2]), 1)
            rec["tup"] = round(float(np.asarray(env.part_pose(tn)[1])[2, 2]), 2)   # true local z . world z
            rec["pcls"] = p.cls() if p is not None else None          # perceived class
            if phase.startswith(("close", "descend", "approach", "push")):
                others = [n for n in live if n != tn]
                if others:
                    gaps = sorted((_body_gap_mm(env, tn, o), o) for o in others)
                    rec["nb"] = [[o, _kit(env, o), g] for g, o in gaps[:2] if g < 30]
        else:
            rec["true"] = None
    except Exception as exc:  # noqa: BLE001
        rec["snap_err"] = repr(exc)[:120]
    return rec


def _layout(cell) -> dict:
    import numpy as np
    env = cell.env
    live = _live_parts(env)
    parts = {}
    for n in live:
        pos, R = env.part_pose(n)
        parts[n] = {"kit": _kit(env, n), "xyz": [round(float(v), 4) for v in pos],
                    "up": round(float(np.asarray(R)[2, 2]), 2)}
    touching = []
    for i, a in enumerate(live):
        for b in live[i + 1:]:
            g = _body_gap_mm(env, a, b, 0.012)
            if g < 12:
                touching.append([a, b, g])
    ep = getattr(env, "episode", None)
    fx = getattr(ep, "fixture", None)
    return {"parts": parts, "near": touching, "clutter": list(getattr(env, "active_clutter", ())),
            "fixture": repr(fx)[:160] if fx is not None else None}


def _worker(arm: dict, job: list, q) -> None:
    import traceback
    t0 = time.time()
    task, seed, profile, profdir = job[0], int(job[1]), job[2], job[3]
    base = {"task": task, "seed": seed, "profile": profile, "profdir": profdir, "arm": arm["name"]}
    try:
        os.environ.update(arm.get("env") or {})
        os.environ["RC_WEIGHTS_DIR"] = f"/weights/{Path(arm['weights']).name}"
        os.chdir("/harness")
        for p in ("/harness", "/harness/tools"):
            if p not in sys.path:
                sys.path.insert(0, p)
        import eval_teacher_submission as m
        sys.path[:] = [p for p in sys.path if not p.startswith("/harness/submission")]
        sys.path.insert(0, f"/pkgs/{arm['pkg']}")
        m._init("perception", "", True, "official", False, arm.get("cfg", ""))
        from tools.fastener_pack import register_pack
        register_pack("/suite/v4")
        register_pack("/suite_hl1")
        from rc_engine.tasks import variation
        variation.load_eval_profile("/suite/cg" if profdir == "cg" else "/suite_hl1")
        import policy.teacher as pt
        assert pt.__file__.startswith(f"/pkgs/{arm['pkg']}/"), pt.__file__
        cell = m._W["cell"]
        cell._get(task).profile = profile
        snaps, lay, holder = [], {}, {}
        if CENSUS == "1":
            import ghost.fastener_teacher as ft
            orig = ft.Teacher._set_phase

            def _sp(self, name, _o=orig):
                _o(self, name)
                holder["t"] = self
                if not lay:
                    try:
                        lay.update(_layout(cell))
                    except Exception as exc:  # noqa: BLE001
                        lay["err"] = repr(exc)[:200]
                if len(snaps) < 400:
                    snaps.append(_snap(cell, self, name))
            ft.Teacher._set_phase = _sp
        r = m.run_one((task, seed, False))
        r["profile_played"] = getattr(getattr(cell.env, "episode", None), "profile", None)
        ps = r.get("protective_stop") or getattr(cell.env, "protective_stop", None)
        r["protective_stop"] = dict(ps) if ps else None
        if CENSUS == "1":
            t = holder.get("t")
            r["snaps"] = snaps
            r["layout"] = lay
            r["events"] = list(t.trace.events) if t is not None else r.get("events")
            r["attempts"] = dict(t.trace.attempts) if t is not None else None
            try:
                import numpy as np
                env = cell.env
                r["end_parts"] = {n: [round(float(v), 4) for v in env.part_pose(n)[0]] for n in _live_parts(env)}
                r["end_touch"] = sorted(env._contact_parts())
            except Exception:  # noqa: BLE001
                pass
        else:
            r.pop("events", None)
    except Exception as exc:  # noqa: BLE001
        r = {"points": 0.0, "success": False, "steps": 0, "error": f"harness {exc!r}",
             "trace": traceback.format_exc()[-1200:]}
    r.update(base)
    if r.get("error"):
        r["end_reason"] = "exception"
    elif r.get("protective_stop"):
        r["end_reason"] = "protective_stop"
    r["wall_s"] = round(time.time() - t0, 1)
    r.pop("phase_errors", None)
    q.put(json.loads(json.dumps(r, default=str)))


@app.function(cpu=2.0 * NPROC, memory=5120 * NPROC, timeout=3600, gpu=GPU, max_containers=MAXC, retries=1)
def multi(arms: list, jobs: list) -> list:
    """Every (job, arm) as its own process, all at once in this one container."""
    from multiprocessing import get_context
    ctx = get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(a, j, q)) for j in jobs for a in arms]
    for p in procs:
        p.start()
    rows = []
    for _ in procs:
        try:
            rows.append(q.get(timeout=3300))
        except Exception:  # noqa: BLE001
            break
    for p in procs:
        p.join(timeout=30)
    got = {(r["task"], r["seed"], r["arm"]) for r in rows}
    for j in jobs:
        for a in arms:
            if (j[0], int(j[1]), a["name"]) not in got:
                rows.append({"task": j[0], "seed": int(j[1]), "profile": j[2], "profdir": j[3], "arm": a["name"],
                             "points": 0.0, "success": False, "steps": 0, "error": "worker died",
                             "end_reason": "exception"})
    host = os.uname().nodename
    for r in rows:
        r["container"] = host
    return rows


@app.local_entrypoint()
def main(limit: int = 0):
    jobs = json.loads((EG / os.environ["EG_JOBS"]).read_text())["jobs"]
    jobs = jobs[:limit] if limit else jobs
    out = EG / "runs" / os.environ["EG_RUN"]
    out.mkdir(parents=True, exist_ok=True)
    have = {}
    for a in ARMS:
        p = out / f"{a}.jsonl"
        have[a] = {(json.loads(x)["task"], int(json.loads(x)["seed"]), json.loads(x)["profile"])
                   for x in p.read_text().splitlines()} if p.exists() else set()
    todo = [j for j in jobs if any((j[0], int(j[1]), j[2]) not in have[a] for a in ARMS)]
    todo.sort(key=lambda j: (j[0] != "bolt_and_nut_to_fixture", j[2] != "eval"))
    shard = os.environ.get("EG_SHARD", "")
    if shard:                         # "k/n": this launch takes every n-th job (several workspaces in parallel)
        k, nsh = (int(x) for x in shard.split("/"))
        todo = todo[k::nsh]
    arms = [dict(ARMS_CFG["arms"][a], name=a) for a in ARMS]
    chunks = [todo[i:i + JPC] for i in range(0, len(todo), JPC)]
    print(f"[eg] {len(jobs)} jobs, {len(todo)} to run x {len(arms)} arms in {len(chunks)} containers", flush=True)
    suffix = f".{shard.replace('/', 'of')}" if shard else ""
    fh = {a: (out / f"{a}.jsonl{suffix}").open("a") for a in ARMS}
    t0, n = time.time(), 0
    for rows in multi.map([arms] * len(chunks), chunks, order_outputs=False, return_exceptions=True):
        if isinstance(rows, Exception):
            print(f"[eg] call error: {rows!r}", flush=True)
            continue
        n += 1
        for r in rows:
            if r["arm"] in fh:
                fh[r["arm"]].write(json.dumps(r) + "\n")
                fh[r["arm"]].flush()
        if n % 5 == 0 or n == len(chunks):
            print(f"[eg] {n}/{len(chunks)} containers t={time.time() - t0:.0f}s", flush=True)
    for f in fh.values():
        f.close()
    print(f"[eg] ALL DONE in {time.time() - t0:.0f}s", flush=True)
