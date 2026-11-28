"""Run `tools/eval_teacher_submission.py` episodes on Modal instead of the laptop: one container call per (task, seed).

Same code path and the same JSON as the local evaluator (`run_one`), so results compare directly. The repo, the
contestant-pack engine and a weights folder are copied into the image at launch, so the run uses your working tree.

    modal run tools/modal_eval.py --state perception --seeds 100-111
    modal run tools/modal_eval.py --state truth --pack configs/fastener_tasks_v3 --tasks all --seeds 0-7
    modal run tools/modal_eval.py --state perception --seeds 100-199 --gpu L4     # EGL rendering on a GPU

Options: --state truth|truth-planner|perception, --tasks (comma list or "all" with --pack), --pack, --seeds,
--cfg (TeacherConfig overrides), --gpu "" (CPU, OSMesa rendering) or L4/A10G/T4 (EGL), --max-parallel, --out.
Local paths: RC_ENGINE (default: the newest of $RC_STORE/org/reality-check-practice-{60b22ac,a4979fc,f864e36}/engine)
and RC_WEIGHTS_DIR (default $RC_STORE/weights/det_real_v3/det_real_v3, the detector the submissions ship).
The image pins the policy-side packages of the judged image (rc-policy v13, reality-check-contestants
runtime/locks/requirements.amd64.txt: torch 2.14.1, numpy 2.2.6, opencv-contrib-python-headless 4.13.0.92, ...).
RC_MODAL_PINS=legacy rebuilds the earlier image (torch 2.15.0, numpy 2.5.5, opencv-python-headless 5.1.0.95) to
reproduce runs made before this change. Still not judged-identical: in-process (no HTTP / rc_runtime / read-only
uid 10001), and the engine shares the policy's numpy (the judged engine runs apart with its own). Spend shows at https://modal.com/settings/usage (Tejas's workspace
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
_ENGINES = [STORE / "org" / f"reality-check-practice-{c}" / "engine" for c in ("60b22ac", "a4979fc", "f864e36")]
ENGINE = Path(os.environ.get("RC_ENGINE") or str(next((e for e in _ENGINES if e.is_dir()), _ENGINES[0])))
WEIGHTS = Path(os.environ.get("RC_WEIGHTS_DIR", str(STORE / "weights" / "det_real_v3" / "det_real_v3")))
GPU = os.environ.get("RC_MODAL_GPU", "") or None

IGNORE = [".git", ".board", ".secrets", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4"]

# Policy-side versions of the judged image (rc-policy v13 lock). ultralytics pulls opencv-python as a dependency;
# the judged image has only opencv-contrib-python-headless, so swap it back after the install (both ship cv2).
PINS = {
    "judged": dict(torch="2.14.1", torchvision="0.29.1", numpy="2.2.6",
                   cv=("opencv-contrib-python-headless", "4.13.0.92")),
    "legacy": dict(torch="2.15.0", torchvision="0.29.2", numpy="2.5.5", cv=("opencv-python-headless", "5.1.0.95")),
}
PIN_SET = os.environ.get("RC_MODAL_PINS", "judged")
_pin = PINS[PIN_SET]
_cv = f"{_pin['cv'][0]}=={_pin['cv'][1]}"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install(f"torch=={_pin['torch']}", f"torchvision=={_pin['torchvision']}",
                 index_url="https://download.pytorch.org/whl/cpu" if GPU is None else None)
    .pip_install("mujoco==4.0.1", f"numpy=={_pin['numpy']}", _cv, "pillow==13.0.0",
                 "scipy==1.18.1", "pyyaml==6.0.4", "ultralytics==8.4.216")
    .run_commands("pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python "
                  "opencv-contrib-python-headless",
                  f"pip install --no-deps {_cv}",
                  f"python -c \"import cv2, numpy, torch; print('pins', cv2.__version__, numpy.__version__, "
                  f"torch.__version__)\"")
    .env({"RC_ENGINE": "/engine", "RC_WEIGHTS_DIR": "/weights", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "2",
          "MUJOCO_GL": "egl" if GPU else "osmesa", "PYOPENGL_PLATFORM": "egl" if GPU else "osmesa",
          "YOLO_OFFLINE": "1"})
    .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
    .add_local_dir(str(WEIGHTS), "/weights", ignore=IGNORE)
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)

app = modal.App("rc-teacher-eval", image=image)
_READY: dict = {}


@app.function(cpu=2.0, memory=6144, timeout=1800, gpu=GPU, max_containers=int(os.environ.get("RC_MODAL_MAX", "64")))
def episode(job: tuple, state: str, pack: str, cfg: str) -> dict:
    """One episode through the judged-like package path (tools/eval_teacher_submission.run_one)."""
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools", "/repo/submission/teacher"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import eval_teacher_submission as m
    key = (state, pack, cfg)
    if _READY.get("key") != key:            # once per container (warm containers reuse the cell)
        m._init(state, pack, state == "perception", "official", False, cfg)
        _READY["key"] = key
    r = m.run_one(job)
    r["host"] = os.uname().nodename
    return r


@app.local_entrypoint()
def main(state: str = "perception", tasks: str = "bolt_to_tray,bolt_and_nut_to_fixture", pack: str = "",
         seeds: str = "100-111", cfg: str = "", nudge: bool = False, out: str = ""):
    sys.path.insert(0, str(ROOT / "tools"))
    from eval_fastener import parse_seeds, summarise
    task_list = tasks.split(",")
    if pack and task_list == ["all"]:
        sys.path.insert(0, str(ROOT))
        from tools.fastener_pack import pack_ids
        task_list = pack_ids(pack)
    jobs = [(t, s, nudge) for t in task_list for s in parse_seeds(seeds)]
    print(f"[modal-eval] {len(jobs)} episodes, state={state}, pack={pack or '-'}, gpu={GPU or 'cpu'}, "
          f"engine={ENGINE.parent.name}, weights={WEIGHTS.name}, pins={PIN_SET}", flush=True)
    t0 = time.time()
    rows = []
    for r in episode.map(jobs, kwargs={"state": state, "pack": pack, "cfg": cfg}, order_outputs=False,
                         return_exceptions=True):
        if isinstance(r, Exception):
            print(f"[modal-eval] container error: {r!r}", flush=True)
            continue
        rows.append(r)
        g = " ".join(f"{x['part']}->{x['seat']}:{'ok' if x['met'] else x['distance']}" for x in r.get("goals", []))
        print(f"[teacher-sub] {r['task']:26s} s{r['seed']:<3d} {'OK ' if r['success'] else 'no '} {r['points']:6.1f} pts "
              f"{r.get('steps', 0):4d} st err {r.get('policy_errors', 0)} | {g} {r.get('error', '')}"
              f"{' STOP ' + str(r['protective_stop']) if r.get('protective_stop') else ''}", flush=True)
    for r in rows:
        r.setdefault("quality", None)
        r.setdefault("instruction", "")
    summ = summarise(rows)
    for t, v in summ.items():       # protective stops per task (a4979fc safety box), and the limit types
        stops = [r["protective_stop"]["limit"] for r in rows if r["task"] == t and r.get("protective_stop")]
        v["protective_stops"] = len(stops)
        v["stop_limits"] = {k: stops.count(k) for k in sorted(set(stops))}
    print(json.dumps(summ, indent=1))
    print(f"TOTAL {sum(v['success'] for v in summ.values())}/{len(rows)} of {len(jobs)} in {time.time() - t0:.0f}s")
    path = Path(out or STORE / "runs" / "fastener" / f"modal_{state}_{int(time.time())}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"summary": summ, "episodes": rows,
                                "args": {"state": state, "tasks": tasks, "pack": pack, "seeds": seeds, "cfg": cfg,
                                         "gpu": GPU or "cpu", "pins": PIN_SET, "engine": ENGINE.parent.name,
                                         "weights": WEIGHTS.name}}, indent=1, default=str))
    print("wrote", path)
