"""Run `tools/eval_teacher_submission.py` episodes on Modal instead of the laptop: one container call per (task, seed).

Same code path and the same JSON as the local evaluator (`run_one`), so results compare directly. The repo, the
contestant-pack engine and a weights folder are copied into the image at launch, so the run uses your working tree.

    modal run tools/modal_eval.py --state perception --seeds 100-111
    modal run tools/modal_eval.py --state truth --pack configs/fastener_tasks_v3 --tasks all --seeds 0-7
    modal run tools/modal_eval.py --state perception --seeds 100-199 --gpu L4     # EGL rendering on a GPU

Options: --state truth|truth-planner|perception, --tasks (comma list or "all" with --pack), --pack, --seeds,
--cfg (TeacherConfig overrides), --profile public|wide (wide: the pack's profiles/eval.json, tools/gen_standins.py), --gpu "" (CPU, OSMesa rendering) or L4/A10G/T4 (EGL), --max-parallel, --out.
Local paths: RC_ENGINE (default $RC_STORE/org/reality-check-practice-f864e36/engine) and RC_WEIGHTS_DIR (default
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
ENGINE = Path(os.environ.get("RC_ENGINE", str(STORE / "org" / "reality-check-practice-f864e36" / "engine")))
WEIGHTS = Path(os.environ.get("RC_WEIGHTS_DIR", str(STORE / "weights" / "det_real_v2" / "det_real_v2")))
GPU = os.environ.get("RC_MODAL_GPU", "") or None

IGNORE = [".git", ".board", ".secrets", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.15.0", "torchvision==0.29.2", index_url="https://download.pytorch.org/whl/cpu"
                 if GPU is None else None)
    .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                 "scipy==1.18.1", "pyyaml==6.0.4", "ultralytics==8.4.216")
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
def episode(job: tuple, state: str, pack: str, cfg: str, profile: str = "public") -> dict:
    """One episode through the judged-like package path (tools/eval_teacher_submission.run_one)."""
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools", "/repo/submission/teacher"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import eval_teacher_submission as m
    key = (state, pack, cfg, profile)
    if _READY.get("key") != key:            # once per container (warm containers reuse the cell)
        m._init(state, pack, state == "perception", "official", False, cfg, profile)
        _READY["key"] = key
    r = m.run_one(job)
    r["host"] = os.uname().nodename
    return r


@app.local_entrypoint()
def main(state: str = "perception", tasks: str = "bolt_to_tray,bolt_and_nut_to_fixture", pack: str = "",
         seeds: str = "100-111", cfg: str = "", nudge: bool = False, out: str = "", profile: str = "public"):
    sys.path.insert(0, str(ROOT / "tools"))
    from eval_fastener import parse_seeds, summarise
    task_list = tasks.split(",")
    if pack and task_list == ["all"]:
        sys.path.insert(0, str(ROOT))
        from tools.fastener_pack import pack_ids
        task_list = pack_ids(pack)
    jobs = [(t, s, nudge) for t in task_list for s in parse_seeds(seeds)]
    print(f"[modal-eval] {len(jobs)} episodes, state={state}, pack={pack or '-'}, gpu={GPU or 'cpu'}, "
          f"engine={ENGINE.name}/.., weights={WEIGHTS.name}", flush=True)
    t0 = time.time()
    rows = []
    for r in episode.map(jobs, kwargs={"state": state, "pack": pack, "cfg": cfg, "profile": profile}, order_outputs=False,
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
                                "args": {"state": state, "tasks": tasks, "pack": pack, "seeds": seeds, "cfg": cfg, "profile": profile,
                                         "gpu": GPU or "cpu"}}, indent=1, default=str))
    print("wrote", path)
