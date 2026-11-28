"""Modal fan-out for tools/goal_view_probe.py (step-0 only: one reset + perception + goal-view parse per job, CPU).

    MODAL_PROFILE=... modal run tools/goal_view_probe_modal.py --pack configs/fastener_tasks_hl1 --out /tmp/gv_hl1.jsonl
    MODAL_PROFILE=... modal run tools/goal_view_probe_modal.py --pack configs/fastener_tasks_v4 --seeds 800-803 \
        --profile eval --out /tmp/gv_v4.jsonl

Image: RC_ENGINE (default 60b22ac), RC_WEIGHTS_DIR (det_real_v3), this working tree. Rows stream to --out (re-runs
skip finished jobs).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ.get("RC_ENGINE", "/home/deploy/team/pack-60b22ac/x/reality-check-practice/engine"))
WEIGHTS = Path(os.environ.get("RC_WEIGHTS_DIR", "/home/deploy/team/weights-det-real-v3/det_real_v3"))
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
          "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", "YOLO_OFFLINE": "1"})
    .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
    .add_local_dir(str(WEIGHTS), "/weights", ignore=IGNORE)
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)

app = modal.App("alex-goalview-probe", image=image)
_READY: dict = {}


@app.function(cpu=2.0, memory=6144, timeout=1800, max_containers=MAXC, retries=1)
def probe(job: list, pack: str) -> dict:
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools", "/repo/submission/teacher", "/repo/submission/teacher/ghost/perception"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import goal_view_probe as g
    if _READY.get("pack") != pack:
        g._init(pack)
        _READY["pack"] = pack
    return g.run_job(job)


@app.local_entrypoint()
def main(pack: str = "configs/fastener_tasks_hl1", seeds: str = "", profile: str = "public", tasks: str = "",
         limit: int = 0, out: str = "/tmp/gv_probe.jsonl"):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tools"))
    from goal_view_probe import make_jobs
    jobs = make_jobs(pack, seeds, profile)
    if tasks:
        jobs = [j for j in jobs if j[0] in tasks.split(",")]
    if limit:
        jobs = jobs[:limit]
    path = Path(out)
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if "error" not in r:
                done.add((r["task"], int(r["seed"]), r["profile"]))
    todo = [j for j in jobs if (j[0], int(j[1]), j[2]) not in done]
    print(f"[gv-probe] {len(jobs)} jobs, {len(todo)} to run, pack={pack}, engine={ENGINE}, weights={WEIGHTS}", flush=True)
    n = 0
    with path.open("a") as fh:
        for r in probe.map(todo, kwargs={"pack": pack}, order_outputs=False, return_exceptions=True):
            if isinstance(r, Exception):
                print(f"[gv-probe] error {r!r}", flush=True)
                continue
            fh.write(json.dumps(r, default=str) + "\n")
            fh.flush()
            n += 1
            print(f"[gv] {n:4d} {r['task']:28s} s{r['seed']} {r['profile']:6s} live {r.get('live', {}).get('exact')} "
                  f"-> xc {r.get('xc', {}).get('exact')} {r.get('gv_notes')} {r.get('error', '')}", flush=True)
    print("[gv-probe] DONE", n, flush=True)
