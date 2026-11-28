"""Adversarial stress episodes on Modal (eval only): tools/eval_teacher_submission.run_one on a stress pack
(tools/gen_fastener_stress.py) with extra per-episode diagnostics for failure clustering.

    modal run tools/modal_stress.py --pack configs/fastener_stress_v1 --seeds 0-3
    modal run tools/modal_stress.py --pack configs/fastener_stress_v1 --state truth --only RUN.json   # failures only
    modal run tools/modal_stress.py --pack configs/fastener_stress_v1 --seeds 0-1 --perturb "blur:1;noise:1;none"
    modal run tools/modal_stress.py --pack PACK --seed-per-task 40000 --reps 2    # sweep: seed 40000+i per task

On top of the run_one row, each episode records:
  * `percep`: per true part, the policy's first state estimate vs truth at that step (matched by kit, else by
    shape): xy/z error mm, kit and pose class right or wrong, missed parts, phantom estimates;
  * `percep_last`: the same at the last state of the episode;
  * `violations`, `decoys_clear`, `order_ok`, `counted` from the engine's final evaluation;
  * `perturb`: the #20 perturbation spec of the episode ("" = none).
`--perturb` takes ';'-separated specs (each a rc/robust/fastener_perturb.py axis list, or "none"); every
(task, seed) runs once per spec. `--only` re-runs the failed (task, seed, perturb) rows of an earlier output, e.g.
on truth to split perception from control and planner. Defaults: engine a4979fc, det_real_v3 weights, profile wide.
Analyse with tools/stress_report.py.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
STORE = Path(os.environ.get("RC_STORE", str(Path.home() / "rc_store")))
ENGINE = Path(os.environ.get("RC_ENGINE", str(STORE / "org" / "reality-check-practice-a4979fc" / "engine")))
WEIGHTS = Path(os.environ.get("RC_WEIGHTS_DIR", str(STORE / "weights" / "det_real_v3" / "det_real_v3")))

IGNORE = [".git", ".board", ".secrets", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4",
          "docs/runs"]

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

WORKSPACE_LIMIT = 250        # Modal containers across ALL running apps in the workspace (as tools/modal_eval.py)
HEADROOM = 6


def fit_containers(want: int) -> int:
    """Two thirds of what other running apps leave free, capped at `want` (copied from tools/modal_eval.py)."""
    if not modal.is_local():
        return want
    import json as _json
    import shutil as _sh
    import subprocess as _sp
    try:
        cli = _sh.which("modal") or os.path.expanduser("~/.local/bin/modal")
        apps = _json.loads(_sp.run([cli, "app", "list", "--json"], capture_output=True, text=True,
                                   timeout=60).stdout)
        used = sum(int(a.get("tasks") or 0) for a in apps if a.get("state") != "stopped")
    except Exception:  # noqa: BLE001
        return min(want, 32)
    free = WORKSPACE_LIMIT - HEADROOM - used
    n = max(8, min(want, free * 2 // 3))
    print(f"[modal] workspace containers in use {used}/{WORKSPACE_LIMIT}; this launch uses up to {n}", flush=True)
    return n


app = modal.App("rc-fastener-stress", image=image)
_READY: dict = {}


def _part_errors(cell, state) -> dict:
    """Per true part: the policy's estimate of it (same kit nearest, else same shape nearest) vs truth, now."""
    import numpy as np
    from ghost.fastener_state import PartState
    env = cell.env
    try:        # the policy's state is in the observation frame: world minus the base_link position
        base = np.asarray(env.data.xpos[env.model.body("base_link").id], float)
    except (KeyError, AttributeError):
        base = np.zeros(3)
    est = list((getattr(state, "parts", None) or {}).values())
    used, rows = set(), {}
    for n in env.part_body:
        kit = env._parts[n].part.part_id
        tp, tR = env.part_pose(n)
        tp, tR = np.asarray(tp, float) - base, np.asarray(tR, float)
        try:
            tcls = PartState(n, kit, tp, tR).cls()
        except Exception:  # noqa: BLE001
            tcls = "?"
        shape = kit.split("_")[0]
        cands = [p for p in est if id(p) not in used and p.kit_id == kit] or \
                [p for p in est if id(p) not in used and p.kit_id.split("_")[0] == shape]
        best = min(cands, key=lambda p: float(np.linalg.norm(np.asarray(p.pos)[:2] - tp[:2])), default=None)
        if best is None or float(np.linalg.norm(np.asarray(best.pos)[:2] - tp[:2])) > 0.06:
            rows[n] = {"kit": kit, "cls": tcls, "missed": True}
            continue
        used.add(id(best))
        d = np.asarray(best.pos, float) - tp
        rows[n] = {"kit": kit, "cls": tcls, "est_kit": best.kit_id, "est_cls": best.cls(),
                   "xy_mm": round(float(np.linalg.norm(d[:2])) * 1000, 1), "z_mm": round(float(d[2]) * 1000, 1)}
    phantoms = [p.kit_id for p in est if id(p) not in used]
    return {"parts": rows, "phantoms": phantoms}


def _hook(m) -> None:
    """Wrap TeacherPolicy.act to snapshot the first and the latest perception error (once per container)."""
    from policy.teacher import TeacherPolicy
    if getattr(TeacherPolicy, "_g2_hooked", False):
        return
    orig = TeacherPolicy.act

    def act(self, obs):
        out = orig(self, obs)
        _READY["pol"] = self
        try:
            if self.state is not None:
                snap = _part_errors(m._W["cell"], self.state)
                snap["step"] = int(m._W["cell"].env.step_count)
                if "first" not in _READY["snap"]:
                    _READY["snap"]["first"] = snap
                _READY["snap"]["last"] = snap
        except Exception as exc:  # noqa: BLE001
            _READY["snap"]["error"] = repr(exc)
        return out

    TeacherPolicy.act = act
    TeacherPolicy._g2_hooked = True


@app.function(cpu=2.0, memory=6144, timeout=1800, max_containers=fit_containers(int(os.environ.get("RC_MODAL_MAX", "200"))))
def episode(job: tuple, state: str, pack: str, profile: str) -> dict:
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools", "/repo/submission/teacher"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import eval_teacher_submission as m
    task, seed, perturb = job
    key = (state, pack, profile)
    if _READY.get("key") != key:
        import inspect
        args = dict(state=state, pack=pack, render=state == "perception", limits="official", phase_errors=True)
        params = inspect.signature(m._init).parameters
        if "profile" in params:
            args["profile"] = profile
        m._init(**args)
        _READY["key"] = key
        _hook(m)
    if perturb in ("", "none"):
        m._W["perturb"] = {}
    else:       # needs the #20 perturbation layer (rc/robust/fastener_perturb.py, wired into run_one)
        import inspect
        if "perturb" not in inspect.getsource(m.run_one):
            raise RuntimeError("this checkout's run_one has no perturbation layer (PR #20): cannot run --perturb")
        from rc.robust.fastener_perturb import parse_spec
        m._W["perturb"] = parse_spec(perturb)
    _READY["snap"], _READY["pol"] = {}, None
    r = m.run_one((task, seed, False))
    try:
        ev = m._W["cell"].evaluation()
        r.update(violations=list(ev.violations), decoys_clear=bool(ev.decoys_clear), order_ok=bool(ev.order_ok),
                 counted=int(ev.counted))
    except Exception as exc:  # noqa: BLE001
        r["eval_error"] = repr(exc)
    try:        # planned goals as kit ids (the plan names parts by the policy's state names)
        pol = _READY.get("pol")
        parts = pol.state.parts if pol is not None and pol.state is not None else {}
        kit = lambda n: parts[n].kit_id if n in parts else n  # noqa: E731
        r["planned_kits"] = [(kit(g.part), g.seat, kit(g.on) if g.on else None) for g in (getattr(pol.state, "goals", None) or pol._goals or [])]
        r["truth_kits"] = [(k, s, m._W["cell"].env._parts[o].part.part_id if o else None)
                           for _, k, s, o in r.get("truth_goals", [])]
    except Exception as exc:  # noqa: BLE001
        r["plan_error"] = repr(exc)
    r["percep"] = _READY["snap"].get("first")
    r["percep_last"] = _READY["snap"].get("last")
    r["percep_error"] = _READY["snap"].get("error")
    r["perturb"] = perturb if perturb != "none" else ""
    r["state"] = state
    r["host"] = os.uname().nodename
    return r


@app.local_entrypoint()
def main(pack: str = "configs/fastener_stress_v1", state: str = "perception", tasks: str = "all", seeds: str = "0-3",
         perturb: str = "", only: str = "", profile: str = "wide", out: str = "", seed_per_task: int = -1,
         reps: int = 1):
    sys.path.insert(0, str(ROOT / "tools"))
    sys.path.insert(0, str(ROOT))
    from eval_fastener import parse_seeds
    from tools.fastener_pack import pack_ids
    if only:
        prev = json.loads(Path(only).read_text())["episodes"]
        jobs = sorted({(r["task"], r["seed"], r.get("perturb") or "none") for r in prev if not r.get("success")})
    else:
        task_list = pack_ids(pack) if tasks == "all" else tasks.split(",")
        specs = [s.strip() for s in perturb.split(";")] if perturb else ["none"]
        if seed_per_task >= 0:   # sweep: a distinct seed per (task, rep), so scene variation (camera jitter, fixture
            # pose, light) is not one shared draw across the whole pack (the engine keys it on the seed)
            jobs = [(t, seed_per_task + r * len(task_list) + i, p) for r in range(reps)
                    for i, t in enumerate(task_list) for p in specs]
        else:
            jobs = [(t, s, p) for t in task_list for s in parse_seeds(seeds) for p in specs]
    print(f"[stress] {len(jobs)} episodes, state={state}, pack={pack}, profile={profile}, engine={ENGINE.parent.name}, "
          f"weights={WEIGHTS.name}", flush=True)
    t0, rows = time.time(), []
    path = Path(out or STORE / "runs" / "fastener" / "stress" / f"stress_{state}_{int(t0)}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    for r in episode.map(jobs, kwargs={"state": state, "pack": pack, "profile": profile}, order_outputs=False,
                         return_exceptions=True):
        if isinstance(r, Exception):
            print(f"[stress] container error: {r!r}", flush=True)
            continue
        rows.append(r)
        g = " ".join(f"{x['part']}->{x['seat']}:{'ok' if x['met'] else x['distance']}" for x in r.get("goals", []))
        stop = r.get("protective_stop")
        print(f"[stress] {len(rows):4d}/{len(jobs)} {r['task']:28s} s{r['seed']:<3d} {r.get('perturb') or '-':14s} "
              f"{'OK ' if r['success'] else 'no '} {r['points']:6.1f} {r.get('steps', 0):4d}st "
              f"{'STOP ' + str(stop.get('limit') if isinstance(stop, dict) else stop) + ' ' if stop else ''}"
              f"{'VIOL ' + str(r.get('violations')) + ' ' if r.get('violations') else ''}| {g} {r.get('error', '')}",
              flush=True)
        if len(rows) % 50 == 0:
            path.write_text(json.dumps({"episodes": rows, "partial": True}, default=str))
    ok = sum(bool(r["success"]) for r in rows)
    print(f"TOTAL {ok}/{len(rows)} of {len(jobs)}, mean {sum(r['points'] for r in rows) / max(len(rows), 1):.1f} pts, "
          f"{time.time() - t0:.0f}s")
    path.write_text(json.dumps({"episodes": rows, "args": {"pack": pack, "state": state, "tasks": tasks, "seeds": seeds,
                                                           "perturb": perturb, "only": only, "profile": profile,
                                                           "engine": ENGINE.parent.name, "weights": WEIGHTS.name}},
                               indent=1, default=str))
    print("wrote", path)
