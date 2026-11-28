"""Camera-path episodes on Modal with the nut-placement diagnosis (`tools/diag_nut_place.py`) and paired A/B arms.

Same image and code path as `tools/modal_eval.py` (one container call per episode; repo, engine and weights baked in
at launch), but every job carries its own TeacherConfig override, so both arms of an A/B run on the same seeds in one
launch without stacking patches in warm containers.

    modal run tools/modal_nut_diag.py --seeds 6000-6023                                  # diagnosis, flag off
    modal run tools/modal_nut_diag.py --seeds 5000-5023 --arms "|seat_refine_cam=1"      # paired A/B: off | on
    modal run tools/modal_nut_diag.py --tasks cov_nut_m30_pocket,cov_three_nuts --pack configs/fastener_tasks_v3 \
        --seeds 5000-5001 --arms "|seat_refine_cam=1"

RC_ENGINE and RC_WEIGHTS_DIR as in modal_eval.py. Output: one JSON with every episode row (`cfg` = its arm).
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
GPU_SPEC = GPU.split(",") if GPU and "," in GPU else GPU     # "L40S,L4,A10G": Modal falls back in that order
BATCH_WORKERS = int(os.environ.get("RC_BATCH_WORKERS", "8"))   # GPU mode: episodes in parallel per container

IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4", ".cache"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.15.0", "torchvision==0.29.2",
                 index_url="https://download.pytorch.org/whl/cpu" if GPU is None else None)
    .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                 "scipy==1.18.1", "pyyaml==6.0.4", "ultralytics==8.4.216")
    .env({"RC_ENGINE": "/engine", "RC_WEIGHTS_DIR": "/weights", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "2",
          "MUJOCO_GL": "egl" if GPU else "osmesa", "PYOPENGL_PLATFORM": "egl" if GPU else "osmesa", "YOLO_OFFLINE": "1",
          "RC_FLANGE_CAP": os.environ.get("RC_FLANGE_CAP", "0")})   # eval-only speed governor stand-in (diag_nut_place)
    .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
    .add_local_dir(str(WEIGHTS), "/weights", ignore=IGNORE)
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)

app = modal.App("rc-nut-diag", image=image)
_READY: dict = {}


@app.function(cpu=2.0, memory=6144, timeout=1800, max_containers=int(os.environ.get("RC_MODAL_MAX", "64")))
def episode(job: tuple, state: str, pack: str) -> dict:
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools", "/repo/submission/teacher"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import diag_nut_place as d
    key = (state, pack)
    if _READY.get("key") != key:
        d.init(state, pack, state == "perception")
        _READY["key"] = key
    t0 = time.time()
    r = d.run_one(job)
    r["host"] = os.uname().nodename
    r["container_s"] = round(time.time() - t0, 1)
    return r


@app.function(cpu=float(2 * BATCH_WORKERS + 2), memory=4096 * BATCH_WORKERS + 4096, timeout=3 * 3600, gpu=GPU_SPEC,
              max_containers=int(os.environ.get("RC_MODAL_MAX_GPU", "2")))
def batch(jobs: list, state: str, pack: str, mode: str = "episode") -> list:
    """GPU mode: one container runs a slice of the jobs in BATCH_WORKERS spawned processes (EGL on the GPU),
    each with its own cell, streaming nothing back until the slice is done."""
    from multiprocessing import get_context
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools", "/repo/submission/teacher"):
        if p not in sys.path:
            sys.path.insert(0, p)
    if mode == "fixture":
        import diag_fixture_cam as d
    else:
        import diag_nut_place as d
    with get_context("spawn").Pool(min(BATCH_WORKERS, len(jobs)), initializer=d.batch_init,
                                   initargs=(state, pack)) as pool:
        return list(pool.imap_unordered(d.batch_one, [tuple(j) for j in jobs]))


@app.local_entrypoint()
def main(state: str = "perception", tasks: str = "bolt_and_nut_to_fixture", pack: str = "", seeds: str = "6000-6003",
         arms: str = "", out: str = "", mode: str = "episode"):
    sys.path.insert(0, str(ROOT / "tools"))
    from eval_fastener import parse_seeds
    arm_list = arms.split("|") if arms else [""]
    task_list = tasks.split(",")
    if pack and task_list == ["all"]:
        sys.path.insert(0, str(ROOT))
        from tools.fastener_pack import pack_ids
        task_list = pack_ids(pack)
    extra = os.environ.get("RC_EXTRA_JOBS", "")      # "task1,task2:seeds" added on top (e.g. public tasks x 12)
    pairs = [(t, s) for t in task_list for s in parse_seeds(seeds)]
    if extra:
        et, es = extra.split(":")
        pairs += [(t, s) for t in et.split(",") for s in parse_seeds(es)]
    jobs = [(t, s, False, c) for t, s in pairs for c in arm_list]     # arms adjacent: both progress together
    print(f"[nut-diag] {len(jobs)} episodes, arms={arm_list}, state={state}, pack={pack or '-'}, "
          f"engine={ENGINE}, weights={WEIGHTS}", flush=True)
    t0 = time.time()
    rows = []
    if GPU:
        k = int(os.environ.get("RC_SLICE", str(2 * BATCH_WORKERS)))
        slices = [jobs[i:i + k] for i in range(0, len(jobs), k)]
        stream = (r for out in batch.map(slices, kwargs={"state": state, "pack": pack, "mode": mode},
                                         order_outputs=False,
                                         return_exceptions=True)
                  for r in (out if isinstance(out, list) else [out]))
    else:
        stream = episode.map(jobs, kwargs={"state": state, "pack": pack}, order_outputs=False, return_exceptions=True)
    for r in stream:
        if isinstance(r, Exception):
            print(f"[nut-diag] container error: {r!r}", flush=True)
            continue
        rows.append(r)
        if mode == "fixture":
            u = r.get("used") or {}
            print(f"[fx-diag] {r['task']:28s} s{r['seed']:<5d} used dx {u.get('dx_mm')} dy {u.get('dy_mm')} "
                  f"dyaw {u.get('dyaw_deg')} {r.get('error', '')}", flush=True)
            continue
        fin = " ".join(f"{f['seat']}:{f['err_mm']}mm" for f in r.get("nut_final", []))
        print(f"[nut-diag] {r.get('cfg') or 'off':24s} {r['task']:28s} s{r['seed']:<5d} {'OK ' if r['success'] else 'no '} "
              f"{r['points']:6.1f} pts Q {r.get('quality')} {r.get('steps', 0):4d} st | {fin} {r.get('error', '')}",
              flush=True)
    path = Path(out or f"/tmp/nut_diag_{int(time.time())}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"episodes": rows, "args": {"state": state, "tasks": tasks, "pack": pack,
                                                           "seeds": seeds, "arms": arm_list}}, indent=1, default=str))
    print(f"[nut-diag] {len(rows)}/{len(jobs)} rows in {time.time() - t0:.0f}s, wrote {path}")
