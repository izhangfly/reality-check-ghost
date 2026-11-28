"""(#127 placement precision: + placeq_hooks diagnostics, judge-like guards x5) Paired multi-arm A/B on Modal CPU (OSMesa): one container per (pack, task, seed, profile) job runs that job under
EVERY arm (TeacherConfig override string) at once, one spawn process per arm, so arms share the container.

    RC_ENGINE=... RC_WEIGHTS_DIR=... modal run tools/ab_pair_cpu_modal.py --spec SPEC.json --out OUT_PREFIX

SPEC.json as tools/ab_pair_modal.py. Rows stream to OUT_PREFIX.<arm>.jsonl (finished (task, seed, profile) jobs with
every arm present are skipped on a re-run).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ["RC_ENGINE"])
WEIGHTS = Path(os.environ["RC_WEIGHTS_DIR"])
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
          "RC_TEACHER_LEAN_S": "175", "RC_TEACHER_HOLD_S": "250", "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", "YOLO_OFFLINE": "1"})
    .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
    .add_local_dir(str(WEIGHTS), "/weights", ignore=IGNORE)
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)
app = modal.App(os.environ.get("RC_APP_NAME", "alex-placeq-ab-cpu"), image=image)


def _paths():
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools", "/repo/submission/teacher"):
        if p not in sys.path:
            sys.path.insert(0, p)


def _init(pack, cfg):
    _paths()
    import eval_suite_fastener as s
    guards = "plan_soft_s=3.0,plan_hard_s=10.0"       # x5 (RC_TIME_SCALE=5, PR #122): CPU containers are slower
    s.init_worker("perception", pack, True, guards + ("," + cfg if cfg else ""), 0.0, "")
    import placeq_hooks
    placeq_hooks.install()


def _run(job):
    _paths()
    import traceback
    import eval_suite_fastener as s
    import placeq_hooks
    placeq_hooks.reset()
    try:
        r = s.run_job(job)
    except Exception as exc:  # noqa: BLE001
        r = {"task": job[0], "seed": int(job[1]), "profile": job[2], "error": repr(exc),
             "trace": traceback.format_exc()[-1500:], "points": 0.0, "success": False, "steps": 0}
    r["host"] = os.uname().nodename
    try:
        r["pq"] = placeq_hooks.collect(s._S["mod"]._W["cell"].env)
    except Exception as exc:  # noqa: BLE001
        r["pq"] = {"error": repr(exc)}
    for k in ("events", "phase_errors", "plan"):
        r.pop(k, None)
    try:
        import policy.teacher as T
        r["guards"] = [T.EP_LEAN_S, T.EP_HOLD_S]
    except Exception:  # noqa: BLE001
        pass
    return r


@app.function(cpu=float(os.environ.get("RC_MODAL_CPU", "8")), memory=18432, timeout=3600, max_containers=MAXC, retries=1)
def triple(job: list, arms: dict) -> list:
    from multiprocessing import get_context
    ctx = get_context("spawn")
    pools = {a: ctx.Pool(1, initializer=_init, initargs=(job[0], cfg)) for a, cfg in arms.items()}
    try:
        futs = {a: p.apply_async(_run, ([job[1], job[2], job[3]],)) for a, p in pools.items()}
        out = []
        for a, f in futs.items():
            r = f.get()
            r["arm"], r["pack"], r["gpu"] = a, job[0], "cpu"
            out.append(r)
        return out
    finally:
        for p in pools.values():
            p.terminate()


@app.local_entrypoint()
def main(spec: str, out: str):
    sp = json.loads(Path(spec).read_text())
    arms, jobs = sp["arms"], sp["jobs"]
    files = {a: Path(f"{out}.{a}.jsonl") for a in arms}
    seen: dict = {}
    for a, f in files.items():
        if f.exists():
            for line in f.read_text().splitlines():
                r = json.loads(line)
                seen.setdefault((r["task"], int(r["seed"]), r.get("profile", "public")), set()).add(a)
    todo = [j for j in jobs if seen.get((j[1], int(j[2]), j[3]), set()) != set(arms)]
    print(f"[ab-cpu] {len(jobs)} jobs x {len(arms)} arms ({len(todo)} to run), max containers {MAXC}", flush=True)
    fhs = {a: f.open("a") for a, f in files.items()}
    n, t0 = 0, time.time()
    for res in triple.map(todo, kwargs={"arms": arms}, order_outputs=False, return_exceptions=True):
        if isinstance(res, Exception):
            print(f"[ab-cpu] container error: {res!r}", flush=True)
            continue
        n += 1
        for r in res:
            fhs[r["arm"]].write(json.dumps(r, default=str) + "\n")
            fhs[r["arm"]].flush()
        print(f"[ab-cpu] {n:4d} {res[0]['task']:32s} s{res[0]['seed']} {res[0].get('profile', ''):6s} " +
              " ".join(f"{r['arm']}={'OK' if r.get('success') else 'no'}/{float(r.get('points') or 0):.0f}/"
                       f"{int(r.get('steps') or 0)}{'/ERR' if r.get('error') else ''}" for r in res), flush=True)
    print(f"[ab-cpu] DONE {n} jobs in {time.time() - t0:.0f} s", flush=True)
