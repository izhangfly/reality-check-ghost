"""Fan tools/wrist_bias_measure.py out on Modal CPU containers (OSMesa, one subprocess per job, rows -> one JSONL).

    RC_ENGINE=... RC_WEIGHTS_DIR=... RC_WB_PACKS=/tmp/wb_packs RC_MODAL_APP=alex-wbias \
        modal run tools/wrist_bias_modal.py --jobs jobs.json --out results/wb.jsonl
jobs.json: [{"pack": "<subdir of RC_WB_PACKS>", "tasks": [...], "seeds": "9710000", "profile": "public", "looks": 3}]
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ["RC_ENGINE"])
WEIGHTS = Path(os.environ["RC_WEIGHTS_DIR"])
PACKS = Path(os.environ.get("RC_WB_PACKS", "/tmp/wb_packs"))
APP_NAME = os.environ.get("RC_MODAL_APP", "alex-wbias")
IGNORE = [".git", ".board", ".secrets", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4"]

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
    .add_local_dir(str(PACKS), "/packs", ignore=IGNORE)
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)
app = modal.App(APP_NAME, image=image)


@app.function(cpu=2.0, memory=6144, timeout=3600, max_containers=60)
def measure(job: dict) -> dict:
    import subprocess
    import tempfile
    out = tempfile.mktemp(suffix=".jsonl")
    cmd = ["python", "/repo/tools/wrist_bias_measure.py", "--pack", f"/packs/{job['pack']}" if job["pack"] != "builtin" else "",
           "--tasks", ",".join(job["tasks"]), "--seeds", str(job["seeds"]), "--looks", str(job.get("looks", 3)),
           "--profile", job.get("profile", "public"), "--out", out] + (["--bolts"] if job.get("bolts") else [])
    env = dict(os.environ, RC_WRIST_BIAS=job.get("mode", "off"), RC_WB_HEIGHTS=job.get("heights", ""),
               RC_WB_ALONG_OFF=str(job.get("along_off", 0)), **job.get("env", {}))
    p = subprocess.run(cmd, cwd="/repo", capture_output=True, text=True, env=env)
    rows = [json.loads(x) for x in open(out)] if os.path.exists(out) else []
    for r in rows:
        r["pack"] = job["pack"]
    return {"job": job, "rc": p.returncode, "rows": rows, "tail": (p.stdout[-1500:] + p.stderr[-2500:])}


@app.local_entrypoint()
def main(jobs: str, out: str):
    js = json.loads(Path(jobs).read_text())
    n = 0
    with open(out, "a") as fh:
        for res in measure.map(js, order_outputs=False, return_exceptions=True):
            if isinstance(res, Exception):
                print("EXC", repr(res)[:300], flush=True)
                continue
            for r in res["rows"]:
                fh.write(json.dumps(r) + "\n")
            n += len(res["rows"])
            print(f"{res['job']['pack']} {res['job']['tasks'][0]}.. rc={res['rc']} rows={len(res['rows'])} total={n}", flush=True)
            if res["rc"] != 0 or not res["rows"]:
                print("  TAIL:", res["tail"][-800:].replace("\n", " | "), flush=True)
