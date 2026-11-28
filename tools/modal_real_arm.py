"""tools/real_arm_eval.py episodes on Modal: one container call per (task, seed, condition).

    RC_TREE=/path/to/tree RC_ENGINE=.../engine RC_WEIGHTS_DIR=.../det_real_v3 \
        modal run tools/modal_real_arm.py --conds clean,real --seeds 2200-2211 --out runs/real_arm_main.json

RC_TREE is the checkout under test (default: this repo); it must contain rc/robust/fastener_perturb.py (#20). This
file's sibling real_arm_eval.py is copied into it, so the harness is the same for every arm. CPU (OSMesa) by default,
RC_MODAL_GPU=L40S for EGL; RC_MODAL_MAX caps containers (default 30 = 60 CPUs).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
TREE = Path(os.environ.get("RC_TREE", str(HERE.parent)))
ENGINE = Path(os.environ["RC_ENGINE"]) if os.environ.get("RC_ENGINE") else None
WEIGHTS = Path(os.environ["RC_WEIGHTS_DIR"]) if os.environ.get("RC_WEIGHTS_DIR") else None
GPU = os.environ.get("RC_MODAL_GPU", "") or None
IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4", "runs"]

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
)
if ENGINE is not None:
    image = (image.add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
             .add_local_dir(str(WEIGHTS), "/weights", ignore=IGNORE)
             .add_local_dir(str(TREE), "/repo", ignore=IGNORE)
             .add_local_file(str(HERE / "real_arm_eval.py"), "/repo/tools/real_arm_eval.py"))

app = modal.App("rc-real-arm-eval", image=image)
_READY: dict = {}


@app.function(cpu=2.0, memory=6144, timeout=3600, gpu=GPU, max_containers=int(os.environ.get("RC_MODAL_MAX", "30")))
def episode(job: tuple, room: str, steps: int) -> dict:
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools", "/repo/submission/teacher"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import real_arm_eval as m
    if not _READY.get("ok"):
        m._init(room, steps)
        _READY["ok"] = True
    r = m.run_one(job)
    r["host"] = os.uname().nodename
    return r


def _winit(room: str, steps: int) -> None:
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools", "/repo/submission/teacher"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import real_arm_eval as m
    m._init(room, steps)


def _wrun(job: tuple) -> dict:
    import real_arm_eval as m
    r = m.run_one(job)
    r["host"] = os.uname().nodename
    return r


@app.function(cpu=float(os.environ.get("RC_PROCS", "4")) * 2, memory=6144 * int(os.environ.get("RC_PROCS", "4")),
              timeout=4 * 3600, gpu=GPU, max_containers=int(os.environ.get("RC_MODAL_MAX", "30")))
def batch(jobs: list, room: str, steps: int, procs: int) -> list:
    """Several episodes in one (GPU) container: `procs` worker processes, each with its own engine and EGL context."""
    from multiprocessing import get_context
    with get_context("spawn").Pool(procs, initializer=_winit, initargs=(room, steps)) as pool:
        return list(pool.imap_unordered(_wrun, jobs))


@app.local_entrypoint()
def main(conds: str = "clean,real", tasks: str = "bolt_to_tray,bolt_and_nut_to_fixture", seeds: str = "2200-2211",
         room: str = "real_cell", steps: int = 1200, out: str = "", label: str = ""):
    def parse(s):
        out_ = []
        for part in s.split(","):
            a, _, b = part.partition("-")
            out_ += list(range(int(a), int(b or a) + 1))
        return out_
    jobs = [(t, s, c) for c in conds.split(",") for t in tasks.split(",") for s in parse(seeds)]
    print(f"[real-arm] {len(jobs)} episodes tree={TREE} label={label} gpu={GPU or 'cpu'} room={room}", flush=True)
    t0 = time.time()
    rows = []
    procs = int(os.environ.get("RC_PROCS", "1"))
    if procs > 1:
        n_cont = int(os.environ.get("RC_MODAL_MAX", "2"))
        chunks = [jobs[i::n_cont * 3] for i in range(n_cont * 3)]
        stream = (r for out_ in batch.map([c for c in chunks if c], kwargs={"room": room, "steps": steps,
                                                                            "procs": procs},
                                          order_outputs=False, return_exceptions=True)
                  for r in (out_ if isinstance(out_, list) else [out_]))
    else:
        stream = episode.map(jobs, kwargs={"room": room, "steps": steps}, order_outputs=False, return_exceptions=True)
    for r in stream:
        if isinstance(r, Exception):
            print(f"[real-arm] container error: {r!r}", flush=True)
            continue
        r["label"] = label
        rows.append(r)
        print(f"[real-arm] {r['cond']:11s} {r['task']:24s} s{r['seed']} first={r.get('first_success_step')} "
              f"pts={r.get('points')} final={r.get('final_success')} trk={r.get('track_peak_rad')} "
              f"act_max={r.get('act_ms_max')} plat={r.get('platform')} {r.get('error', '')}", flush=True)
    path = Path(out or f"/tmp/real_arm_{int(time.time())}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"label": label, "tree": str(TREE), "conds": conds, "seeds": seeds, "room": room,
                                "steps": steps, "episodes": rows}, indent=1, default=str))
    print(f"wrote {path} ({len(rows)}/{len(jobs)}) in {time.time() - t0:.0f}s")
