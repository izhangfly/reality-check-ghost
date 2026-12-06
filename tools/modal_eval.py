"""Run `tools/eval_teacher_submission.py` episodes on Modal instead of the laptop: one container call per (task, seed).

Same code path and the same JSON as the local evaluator (`run_one`), so results compare directly. The repo, the
contestant-pack engine and a weights folder are copied into the image at launch, so the run uses your working tree.

    modal run tools/modal_eval.py --state perception --seeds 100-111
    modal run tools/modal_eval.py --state truth --pack configs/fastener_tasks_v3 --tasks all --seeds 0-7
    modal run tools/modal_eval.py --state perception --seeds 100-199 --gpu L4     # EGL rendering on a GPU

Options: --state truth|truth-planner|perception, --tasks (comma list or "all" with --pack), --pack, --seeds,
--cfg (TeacherConfig overrides), --gpu "" (CPU, OSMesa rendering) or L4/A10G/T4 (EGL), --out. Parallel containers: as many as the workspace's 250-container limit leaves free when you launch
(other running apps counted), up to RC_MODAL_MAX (default 200). Launch whenever you like; the tool fits itself.
Engine: RC_PACK=a4979fc (default; safety box, the judged pack) or f864e36, or an explicit RC_ENGINE folder
(default $RC_STORE/org/reality-check-practice-$RC_PACK/engine). Rows carry `protective_stop` (a4979fc). Weights: RC_WEIGHTS_DIR (default
$RC_STORE/weights/det_real_v2/det_real_v2). Spend shows at https://modal.com/settings/usage (Tejas's workspace
tng4480 has a $100 agent limit: check before big sweeps).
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
PACK = os.environ.get("RC_PACK", "a4979fc")      # contestant pack: a4979fc (safety box, judged now) or f864e36
ENGINE = Path(os.environ.get("RC_ENGINE", str(STORE / "org" / f"reality-check-practice-{PACK}" / "engine")))
WEIGHTS = Path(os.environ.get("RC_WEIGHTS_DIR", str(STORE / "weights" / "det_real_v2" / "det_real_v2")))
GPU = os.environ.get("RC_MODAL_GPU", "") or None

IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.15.0", "torchvision==0.29.2", index_url="https://download.pytorch.org/whl/cpu"
                 if GPU is None else None)
    .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                 "scipy==1.18.1", "pyyaml==6.0.4", "ultralytics==8.4.216")
    # The pack marker sits beside engine/ and does not travel in the /engine mount.
    .env({"RC_ENGINE_PUBLISHED_FROM": (ENGINE.parent / "PUBLISHED_FROM").read_text().strip()
                                      if (ENGINE.parent / "PUBLISHED_FROM").is_file() else os.environ.get("RC_ENGINE_PUBLISHED_FROM", ""),
          "RC_PHASE_ERRORS": os.environ.get("RC_PHASE_ERRORS", "0"), "RC_ENGINE": "/engine", "RC_WEIGHTS_DIR": "/weights", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "2",
          "MUJOCO_GL": "egl" if GPU else "osmesa", "PYOPENGL_PLATFORM": "egl" if GPU else "osmesa",
          "YOLO_OFFLINE": "1"})
    .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
    .add_local_dir(str(WEIGHTS), "/weights", ignore=IGNORE)
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)

WORKSPACE_LIMIT = 250        # Modal containers across ALL running apps in the workspace
HEADROOM = 6


def fit_containers(want: int) -> int:
    """Containers this launch may use without the workspace going over its limit: two thirds of what other running
    apps leave free (so a launch right after still fits), capped at `want`. Only evaluated on the launching machine; containers keep the default."""
    if want < 1:
        raise ValueError("RC_MODAL_MAX must be positive")
    if not modal.is_local():
        return want
    import json as _json
    import subprocess as _sp
    try:
        result = _sp.run([sys.executable, "-m", "modal", "app", "list", "--json"], capture_output=True,
                         text=True, timeout=60, check=True)
        apps = _json.loads(result.stdout)
        used = sum(int(a.get("tasks") or 0) for a in apps if a.get("state") != "stopped")
    except Exception:  # noqa: BLE001  (no CLI or no network: fall back to a conservative share)
        return min(want, 32)
    free = WORKSPACE_LIMIT - HEADROOM - used
    if free <= 0:
        raise SystemExit(f"No free evaluation slots with {used} containers in use and {HEADROOM} reserved")
    n = min(want, max(1, free * 2 // 3))    # leave a third of the free room for whoever launches next
    print(f"[modal] workspace containers in use {used}/{WORKSPACE_LIMIT}; this launch uses up to {n}", flush=True)
    return n


app = modal.App("rc-teacher-eval", image=image)
_READY: dict = {}


@app.function(cpu=2.0, memory=6144, timeout=1800, gpu=GPU, max_containers=fit_containers(int(os.environ.get("RC_MODAL_MAX", "200"))))
def episode(job: tuple, state: str, pack: str, cfg: str, profile: str = "public") -> dict:
    """One episode through the judged-like package path (tools/eval_teacher_submission.run_one)."""
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools", "/repo/submission/teacher"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import eval_teacher_submission as m
    key = (state, pack, cfg, profile)
    if _READY.get("key") != key:            # once per container (warm containers reuse the cell)
        m._init(state, pack, state == "perception", "official", os.environ.get("RC_PHASE_ERRORS") == "1", cfg, profile)
        _READY["key"] = key
    r = m.run_one(job)
    r["host"] = os.uname().nodename
    stop = getattr(getattr(m._W.get("cell"), "env", None), "protective_stop", None)
    r["protective_stop"] = dict(stop) if stop else None
    return r


@app.local_entrypoint()
def main(state: str = "perception", tasks: str = "bolt_to_tray,bolt_and_nut_to_fixture", pack: str = "",
         seeds: str = "100-111", cfg: str = "", nudge: bool = False, out: str = "", profile: str = "public"):
    sys.path.insert(0, str(ROOT / "tools"))
    from eval_fast import mapped_results, pack_plan_rows, require_complete_collection
    from eval_fastener import parse_seeds, summarise
    task_list = tasks.split(",")
    if pack and task_list == ["all"]:
        sys.path.insert(0, str(ROOT))
        from tools.fastener_pack import pack_ids
        task_list = pack_ids(pack)
    jobs = [(t, s, nudge) for t in task_list for s in parse_seeds(seeds)]
    print(f"[modal-eval] {len(jobs)} episodes, state={state}, pack={pack or '-'}, gpu={GPU or 'cpu'}, "
          f"engine={ENGINE.parent.name}, weights={WEIGHTS.name}", flush=True)
    t0 = time.time()
    rows = []
    path = Path(out or STORE / "runs" / "fastener" / f"modal_{state}_{int(time.time())}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for r in mapped_results(episode, jobs, {"state": state, "pack": pack, "cfg": cfg, "profile": profile}, errors):
        rows.append(r)
        g = " ".join(f"{x['part']}->{x['seat']}:{'ok' if x['met'] else x['distance']}" for x in r.get("goals", []))
        print(f"[teacher-sub] {r['task']:26s} s{r['seed']:<3d} {'OK ' if r['success'] else 'no '} {r['points']:6.1f} pts "
              f"{r.get('steps', 0):4d} st err {r.get('policy_errors', 0)} | {g} {r.get('error', '')}"
              f"{' PSTOP ' + str(r['protective_stop']) if r.get('protective_stop') else ''}", flush=True)
    planned = (dict(row, profile=profile) for row in pack_plan_rows(jobs))
    require_complete_collection(path, planned, rows, errors)
    for r in rows:
        r.setdefault("quality", None)
        r.setdefault("instruction", "")
    summ = summarise(rows)
    print(json.dumps(summ, indent=1))
    stops = [r for r in rows if r.get("protective_stop")]
    by = {}
    for r in stops:
        by[r["protective_stop"]["limit"]] = by.get(r["protective_stop"]["limit"], 0) + 1
    print(f"PROTECTIVE STOPS {len(stops)}/{len(rows)} {by}")
    lim = {"tcp_force_n": 150.0, "momentum_kg_m_s": 25.0, "power_w": 300.0}     # real UR12e (sim: measured only)
    pk = {k: [float((r.get("safety_peaks") or {}).get(k, 0.0)) for r in rows] for k in lim}
    print("SAFETY PEAKS max " + ", ".join(f"{k} {max(v or [0]):.1f} (over {sum(x > lim[k] for x in v)})" for k, v in pk.items())
          + f"; /act max {max([r.get('act_ms_max', 0) or 0 for r in rows] or [0]):.0f} ms")
    print(f"TOTAL {sum(v['success'] for v in summ.values())}/{len(rows)} of {len(jobs)} in {time.time() - t0:.0f}s")
    path.write_text(json.dumps({"summary": summ, "episodes": rows,
                                "args": {"state": state, "tasks": tasks, "pack": pack, "seeds": seeds, "cfg": cfg, "profile": profile,
                                         "gpu": GPU or "cpu", "engine": str(ENGINE)}}, indent=1, default=str))
    print("wrote", path)
