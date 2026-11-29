"""Integration matrix v2 (issue #58): configs/integration_suite_v2.json (hl1 camera + public, the 17:25 yardstick), every
arm of a batch on the SAME job in the SAME container (one process per arm), so pairs share hardware.

    IM_ARMS=X0_S3,X1_36v3 IM_ARMS_FILE=integration_arms_v2.json modal run tools/intmatrix_modal2.py

CPU containers by default (OSMesa; IM_GPU=L40S for EGL). One call = one job x all arms. Rows stream to
$IM_ROOT/runs2/<arm>.jsonl; re-runs skip jobs every arm already has. Compute guards scaled by IM_ACT_SCALE as in
tools/intmatrix_modal.py.

Timing (#120): every arm runs with RC_TIME_SCALE (IM_TIME_SCALE, else IM_ACT_SCALE, default 5) unless the arm's own
env sets RC_TIME_SCALE; tools/eval_timing.py scales LEAN/HOLD and plan_*_s from the package's own defaults. The
engine must be given explicitly (IM_ENGINE or RC_ENGINE) and be 60b22ac / b19c5a6. An arm may name its package
folder with "pkg" (default: the arm name), so one package can run at several time scales in the same container.
"""
import json
import os
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
IM = Path(os.environ.get("IM_ROOT", "/home/deploy/team/intmatrix"))
ENGINE = Path(os.environ.get("IM_ENGINE") or os.environ.get("RC_ENGINE") or "/nonexistent-set-IM_ENGINE")
ARMS_FILE = ROOT / "configs" / os.environ.get("IM_ARMS_FILE", "integration_arms_v2.json")
LOCAL = modal.is_local() and ARMS_FILE.is_file()
ARMS_CFG = json.loads(ARMS_FILE.read_text()) if LOCAL else {"arms": [], "weights": {}}
ARMS = [a for a in os.environ.get("IM_ARMS", "").split(",") if a] if LOCAL else []
GPU = os.environ.get("IM_GPU", "") or None
GPU_SPEC = GPU.split(",") if GPU and "," in GPU else GPU
ACT_SCALE = float(os.environ.get("IM_TIME_SCALE") or os.environ.get("IM_ACT_SCALE") or "5")
if LOCAL:      # (spawned worker processes inside the container also report is_local(); ARMS_FILE is absent there)
    sys.path.insert(0, str(ROOT / "tools"))
    import eval_timing as _et
    ENGINE_SHA = _et.require_engine(str(ENGINE))    # refuse to launch on an unknown / implicit engine
else:
    ENGINE_SHA = os.environ.get("RC_ENGINE_PUBLISHED_FROM", "")
CPU_PER_ARM = float(os.environ.get("IM_CPU_PER_ARM", "2"))
MAXC = int(os.environ.get("IM_MAX", "150"))
IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4", ".cache",
          "**/.cache", "notes", "submission", "portal", "configs/planner_stress", "configs/fastener_corpus_v1.json"]

_by = {a["name"]: a for a in ARMS_CFG["arms"]}
# IM_PINS=judged (default): policy-side versions of the judged image (rc-policy v13 lock, as PR #102); legacy = the
# earlier torch 2.15.0 / numpy 2.5.5 / opencv-python-headless 5.1.0.95 image
_PINS = {"judged": dict(torch="2.14.1", torchvision="0.29.1", numpy="2.2.6",
                        cv="opencv-contrib-python-headless==4.13.0.92"),
         "legacy": dict(torch="2.15.0", torchvision="0.29.2", numpy="2.5.5", cv="opencv-python-headless==5.1.0.95")}
_pin = _PINS[os.environ.get("IM_PINS", "judged")]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install(f"torch=={_pin['torch']}", f"torchvision=={_pin['torchvision']}",
                 index_url="https://download.pytorch.org/whl/cpu" if GPU is None else None)
    .pip_install("mujoco==4.0.1", f"numpy=={_pin['numpy']}", _pin["cv"], "pillow==13.0.0",
                 "scipy==1.18.1", "pyyaml==6.0.4", "ultralytics==8.4.216")
    .run_commands("pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python "
                  "opencv-contrib-python-headless", f"pip install --no-deps {_pin['cv']}",
                  "python -c \"import cv2, numpy, torch; print('pins', cv2.__version__, numpy.__version__, torch.__version__)\"")
    .env({"RC_ENGINE": "/engine", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "2",
          "MUJOCO_GL": "egl" if GPU else "osmesa", "PYOPENGL_PLATFORM": "egl" if GPU else "osmesa",
          "YOLO_OFFLINE": "1", "RC_TIME_SCALE": repr(ACT_SCALE), "IM_PACK": os.environ.get("IM_PACK", "hl1"), "RC_ENGINE_PUBLISHED_FROM": ENGINE_SHA})
    .add_local_dir(str(ENGINE), "/engine", ignore=[".git", "**/__pycache__"], copy=True)
    .add_local_dir(os.environ.get("IM_SUITE_DIR", str(IM / "suite2")), "/suite", copy=True)
)
for w in sorted({_by[a]["weights"] for a in ARMS}):
    image = image.add_local_dir(ARMS_CFG["weights"][w], f"/weights/{w}", ignore=["**/*.mp4"], copy=True)
for pk in sorted({_by[a].get("pkg", a) for a in ARMS}):
    image = image.add_local_dir(str(IM / "pkgs" / pk), f"/pkgs/{pk}", ignore=["**/__pycache__"])
image = image.add_local_dir(str(ROOT), "/harness", ignore=IGNORE)

app = modal.App(os.environ.get("IM_APP", "alex-intmatrix2"), image=image)


def _worker(arm: str, weights: str, cfg: str, job: list, q, env: dict | None = None, pkg: str | None = None) -> None:
    """One process: the harness cell + this arm's package, one episode, the row on q."""
    import traceback
    t0 = time.time()
    task, seed, profile = job[0], int(job[1]), job[2]
    pkg = pkg or arm
    base = {"task": task, "seed": seed, "profile": profile, "arm": arm, "pkg": pkg, "weights": weights, "cfg": cfg,
            "host": os.uname().nodename}
    # capture the policy's own log lines that match IM_LOG_GREP (e.g. did the state head load?) into the row
    import io
    import re as _re
    _pat = _re.compile(os.environ.get("IM_LOG_GREP", r"statehead|state head|state_head|onedge_abort"), _re.I)
    _cap: list = []

    class _Tee(io.TextIOBase):
        def __init__(self, inner):
            self.inner = inner

        def write(self, s):
            for line in s.splitlines():
                if _pat.search(line) and len(_cap) < 12:
                    _cap.append(line[:300])
            return self.inner.write(s)

        def flush(self):
            return self.inner.flush()
    sys.stdout, sys.stderr = _Tee(sys.stdout), _Tee(sys.stderr)
    try:
        os.environ.update(env or {})        # per-arm policy env flags (e.g. RC_ONEDGE_FIX=1)
        os.environ["RC_WEIGHTS_DIR"] = f"/weights/{weights}"
        os.chdir("/harness")
        for p in ("/harness", "/harness/tools"):
            if p not in sys.path:
                sys.path.insert(0, p)
        import eval_teacher_submission as m
        sys.path[:] = [p for p in sys.path if not p.startswith("/harness/submission")]
        sys.path.insert(0, f"/pkgs/{pkg}")
        m._init("perception", "", True, "official", False, cfg)
        from tools.fastener_pack import register_pack
        _pack = "/suite/" + os.environ.get("IM_PACK", "hl1")
        register_pack(_pack)
        from rc_engine.tasks import variation
        variation.load_eval_profile(_pack)
        import policy.teacher as pt
        assert pt.__file__.startswith(f"/pkgs/{pkg}/"), pt.__file__
        cell = m._W["cell"]
        cell._get(task).profile = profile
        # size identity (mis-size check): est kit vs the nearest true part's kit at every descend/close phase, and
        # which parts moved (a non-goal part of a goal's shape that moved = the wrong size was handled)
        import numpy as _np
        _kits: list = []

        def _pe(cell_, teacher, phase, step):
            if ":" not in phase or phase.split(":")[0] not in ("descend", "close"):
                return None
            name = phase.split(":", 1)[1]
            st = getattr(teacher, "s", None)
            pp = st.parts.get(name) if st is not None else None
            if pp is None:
                return None
            try:
                pos = _np.asarray(teacher.pose(name)[0], float)
            except Exception:  # noqa: BLE001
                pos = _np.asarray(pp.pos, float)
            e = cell_.env
            best = min(((n, _np.asarray(e.part_pose(n)[0], float)) for n in e.part_body),
                       key=lambda t: float(_np.linalg.norm(t[1][:2] - pos[:2])))
            _kits.append({"step": step, "phase": phase.split(":")[0], "track": name, "est_kit": pp.kit_id,
                          "true_part": best[0], "true_kit": e._parts[best[0]].part.part_id,
                          "xy_mm": round(1000 * float(_np.linalg.norm(best[1][:2] - pos[:2])), 1)})
            return None
        m._phase_error = _pe
        m._W["phase_errors"] = True
        _orig_reset = cell.reset
        _start: dict = {}

        def _reset(*a, **k):
            o = _orig_reset(*a, **k)
            _start.update({n: _np.asarray(cell.env.part_pose(n)[0], float) for n in cell.env.part_body})
            return o
        cell.reset = _reset
        # full teacher event log (watchdog / look-cap counters): keep every Teacher built in this episode
        _teachers: list = []
        try:
            import ghost.fastener_teacher as _ft
            if not getattr(_ft.Teacher, "_im_wrapped", False):
                _oi = _ft.Teacher.__init__

                def _ti(self, *a, **k):
                    _oi(self, *a, **k)
                    _teachers.append(self)
                _ft.Teacher.__init__ = _ti
                _ft.Teacher._im_wrapped = True
        except Exception:  # noqa: BLE001
            pass
        r = m.run_one((task, seed, False))
        try:
            import re as _re2
            evs = [e for t in _teachers for e in getattr(getattr(t, "trace", None), "events", [])]
            pats = {"wd_replace": r"re-?plac", "wd_futile": r"futile", "wd_any": r"\bwd\b|watchdog", "look_cap": r"look cap",
                    "grasp_missed": r"grasp missed", "laid_down": r"laid down",
                    "sup_perched_rim": r"perched on the pocket rim", "sup_hung_press": r"hung on the shank: press",
                    "sup_hung_unsafe": r"press is not safe", "sup_perched_miss": r"perched grasp missed",
                    "ss_any": r"supervisor:", "ss_seated": r"supervisor: (press seated|yaw sweep seated)",
                    "ss_verify": r"verify-in-seat", "ss_regrip_missed": r"rim regrip missed"}
            r["ev_counts"] = {k: sum(1 for e in evs if _re2.search(v, str(e), _re2.I)) for k, v in pats.items()}
            r["ev_n"] = len(evs)
            r["ev_tail"] = [str(e)[:160] for e in evs[-8:]]
        except Exception as exc:  # noqa: BLE001
            r["ev_err"] = repr(exc)[:120]
        cell.reset = _orig_reset
        try:
            e = cell.env
            goal_parts = {g.part for g in e.task.goals}
            kit = {n: e._parts[n].part.part_id for n in e.part_body}
            shape = lambda k: k.split("_")[0]  # noqa: E731
            goal_shapes = {shape(kit[g]) for g in goal_parts}
            moved = []
            for n, p0 in _start.items():
                d = float(_np.linalg.norm(_np.asarray(e.part_pose(n)[0], float)[:2] - p0[:2]))
                if d > 0.03:
                    moved.append({"part": n, "kit": kit[n], "goal": n in goal_parts, "move_mm": round(1000 * d)})
            r["moved"] = moved
            r["goal_kits"] = {g: kit[g] for g in goal_parts}
            r["wrong_size_moved"] = [x for x in moved if not x["goal"] and shape(x["kit"]) in goal_shapes]
            r["kit_checks"] = _kits
            r["kit_mismatch"] = [x for x in _kits if x["est_kit"] != x["true_kit"] and x["xy_mm"] < 20]
        except Exception as exc:  # noqa: BLE001
            r["size_err"] = repr(exc)[:200]
        r.setdefault("profile_played", getattr(getattr(cell.env, "episode", None), "profile", None))  # run_one reads it at reset
        ps = r.get("protective_stop") or getattr(cell.env, "protective_stop", None)
        r["protective_stop"] = dict(ps) if ps else None
    except Exception as exc:  # noqa: BLE001
        r = {"points": 0.0, "success": False, "steps": 0, "error": f"harness {exc!r}",
             "trace": traceback.format_exc()[-1200:]}
    r.update(base)
    r["log_grep"] = _cap
    try:                                     # state head (#145): did it load, and was it used (SH_STATS telemetry)?
        sh = {"loaded": None, "stats": {}}
        for name, mod in list(sys.modules.items()):
            if name.endswith("classical.statehead") and hasattr(mod, "_HEAD"):
                h = getattr(mod, "_HEAD", {})
                sh["loaded"] = (h.get("m") is not None) if "m" in h else "not-requested"
                sh["module"] = name
            if name.endswith("classical.detector") and hasattr(mod, "SH_STATS"):
                sh["stats"] = {k: round(float(v), 2) for k, v in getattr(mod, "SH_STATS", {}).items()}
        sh["env"] = os.environ.get("RC_STATEHEAD")
        sh["file"] = os.path.exists(f"/weights/{weights}/perception/statehead.ts")
        r["statehead"] = sh
        gp = sys.modules.get("ghost.perception")
        sc = getattr(gp, "_SC", "no-attr") if gp is not None else "no-module"
        r["seatcheck"] = {"loaded": (sc not in (None, False, "no-attr", "no-module")),
                          "state": sc if isinstance(sc, str) else (None if sc is None else (False if sc is False else type(sc).__name__)),
                          "file": os.path.exists(f"/weights/{weights}/perception/seatcheck.pt")}
    except Exception as exc:  # noqa: BLE001
        r["statehead"] = {"err": repr(exc)[:120]}
    if r.get("error"):
        r["end_reason"] = "exception"
    elif r.get("protective_stop"):
        r["end_reason"] = "protective_stop"
    r["wall_s"] = round(time.time() - t0, 1)
    r["act_total_s"] = round(float(r.get("act_ms_mean") or 0) * int(r.get("steps") or 0) / 1000.0, 2)
    r.pop("phase_errors", None)
    r.pop("events", None)
    q.put(json.loads(json.dumps(r, default=str)))


@app.function(cpu=CPU_PER_ARM * max(1, len(ARMS)), memory=int(os.environ.get("IM_MEM_PER_ARM", "6144")) * max(1, len(ARMS)), timeout=3600, gpu=GPU_SPEC, max_containers=MAXC, retries=1)
def multi(arms: list, job: list) -> list:
    """The same job for every arm, concurrently, in this one container."""
    from multiprocessing import get_context
    ctx = get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(x[0], x[1], x[2], job, q, x[3] if len(x) > 3 else None,
                                               x[4] if len(x) > 4 else None)) for x in arms]
    for p in procs:
        p.start()
    rows = []
    for _ in procs:
        try:
            rows.append(q.get(timeout=3000))
        except Exception:  # noqa: BLE001
            break
    for p in procs:
        p.join(timeout=30)
    got = {r["arm"] for r in rows}
    for x in arms:
        a = x[0]
        if a not in got:
            rows.append({"task": job[0], "seed": int(job[1]), "profile": job[2], "arm": a, "points": 0.0,
                         "success": False, "steps": 0, "error": "worker died", "end_reason": "exception"})
    host = os.uname().nodename
    for r in rows:
        r["container"] = host
    return rows


@app.local_entrypoint()
def main(limit: int = 0):
    suite = json.loads((ROOT / "configs" / os.environ.get("IM_SUITE", "integration_suite_v2.json")).read_text())
    jobs = suite["jobs"][:limit] if limit else suite["jobs"]
    out = IM / os.environ.get("IM_RUNS", "runs2")
    out.mkdir(parents=True, exist_ok=True)
    have = {}
    for a in ARMS:
        p = out / f"{a}.jsonl"
        have[a] = {(json.loads(x)["task"], int(json.loads(x)["seed"])) for x in p.read_text().splitlines()} \
            if p.exists() else set()
    todo = [j for j in jobs if any((j[0], int(j[1])) not in have[a] for a in ARMS)]
    # long jobs first: public b&n and 2-goal hl1 tasks
    if os.environ.get("IM_HL1_FIRST"):
        todo.sort(key=lambda j: j[0].startswith("bolt_"))
    else:
        todo.sort(key=lambda j: (j[0] != "bolt_and_nut_to_fixture", not j[0].startswith("tr")))
    shard = os.environ.get("IM_SHARD", "")
    if shard:                         # "k/n": this launch takes every n-th job (several accounts in parallel)
        k, nsh = (int(x) for x in shard.split("/"))
        todo = todo[k::nsh]
    arms = [(a, _by[a]["weights"], _by[a].get("cfg", ""), _by[a].get("env", {}), _by[a].get("pkg", a)) for a in ARMS]
    suffix = f".{shard.replace('/', 'of')}" if shard else ""
    print(f"[im2] {len(jobs)} jobs, {len(todo)} to run x {len(arms)} arms: {ARMS}", flush=True)
    fh = {a: (out / f"{a}.jsonl{suffix}").open("a") for a in ARMS}
    t0, n = time.time(), 0
    for rows in multi.map([arms] * len(todo), todo, order_outputs=False, return_exceptions=True):
        if isinstance(rows, Exception):
            print(f"[im2] call error: {rows!r}", flush=True)
            continue
        n += 1
        for r in rows:
            if r["arm"] in fh:
                fh[r["arm"]].write(json.dumps(r) + "\n")
                fh[r["arm"]].flush()
        if n % 20 == 0 or n == len(todo):
            print(f"[im2] {n}/{len(todo)} jobs t={time.time() - t0:.0f}s", flush=True)
    for f in fh.values():
        f.close()
    print(f"[im2] ALL DONE in {time.time() - t0:.0f}s", flush=True)
