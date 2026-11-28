"""Eval only: tools/trace_grasp.py on Modal (EGL on one GPU type), one subprocess per job, several per container.
Judge timing (RC_TIME_SCALE, tools/eval_timing.py from #120) applies when that file is in the tree.

    RC_ENGINE=... RC_WEIGHTS_DIR=... modal run tools/modal_trace.py \
        --jobs "configs/sweep/b2_standins:wide:v4_22_over_washer_m20_bore_m16:41076,..." --out-dir /tmp/traces [--cfg k=v]
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ.get("RC_ENGINE") or "/nonexistent-set-RC_ENGINE")
if modal.is_local() and (ROOT / "tools" / "eval_timing.py").is_file():    # #120 judge timing + engine pin
    sys.path.insert(0, str(ROOT / "tools"))
    import eval_timing as _et
    ENGINE_SHA = _et.require_engine(str(ENGINE))
    TIME_SCALE = repr(_et.scale())
else:
    ENGINE_SHA, TIME_SCALE = os.environ.get("RC_ENGINE_PUBLISHED_FROM", ""), os.environ.get("RC_TIME_SCALE", "5")
WEIGHTS = Path(os.environ.get("RC_WEIGHTS_DIR", "/nonexistent"))
GPU = os.environ.get("RC_MODAL_GPU", "L40S")
PROCS = int(os.environ.get("RC_MODAL_PROCS", "8"))
APP_NAME = os.environ.get("RC_MODAL_APP") or "alex-trace"
IGNORE = [".git", ".board", ".secrets", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4"]
_pin = dict(torch="2.14.1", torchvision="0.29.1", numpy="2.2.6", cv="opencv-contrib-python-headless==4.13.0.92")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install(f"torch=={_pin['torch']}", f"torchvision=={_pin['torchvision']}")
    .pip_install("mujoco==4.0.1", f"numpy=={_pin['numpy']}", _pin["cv"], "pillow==13.0.0",
                 "scipy==1.18.1", "pyyaml==6.0.4", "ultralytics==8.4.216")
    .run_commands("pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python "
                  "opencv-contrib-python-headless", f"pip install --no-deps {_pin['cv']}")
    .env({"RC_ENGINE": "/engine", "RC_WEIGHTS_DIR": "/weights", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "2",
          "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "YOLO_OFFLINE": "1", "RC_TIME_SCALE": TIME_SCALE,
          "RC_ENGINE_PUBLISHED_FROM": ENGINE_SHA})
    .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
    .add_local_dir(str(WEIGHTS), "/weights", ignore=IGNORE)
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)
app = modal.App(APP_NAME, image=image)


@app.function(gpu=GPU, cpu=float(PROCS * 1.5 + 2), memory=3072 * PROCS, timeout=3600, max_containers=int(os.environ.get("RC_MODAL_MAX", "3")))
def run_batch(jobs: list, cfg: str, max_steps: int) -> list:
    procs = []
    for i, (pack, prof, task, seed) in enumerate(jobs):
        out = f"/tmp/tr_{i}.json"
        cmd = [sys.executable, "tools/trace_grasp.py", "--pack", pack, "--profile", prof, "--task", task,
               "--seed", str(seed), "--max-steps", str(max_steps), "--out", out] + (["--cfg", cfg] if cfg else [])
        procs.append((out, subprocess.Popen(cmd, cwd="/repo", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                            text=True)))
    res = []
    for out, p in procs:
        log = p.communicate()[0]
        try:
            d = json.loads(Path(out).read_text())
        except Exception as exc:  # noqa: BLE001
            d = {"error": repr(exc)}
        d["log_tail"] = log[-1500:]
        res.append(d)
    return res


@app.local_entrypoint()
def main(jobs: str, out_dir: str, cfg: str = "", max_steps: int = 1200):
    js = [tuple(j.split(":")[:3]) + (int(j.split(":")[3]),) for j in jobs.split(",") if j]
    chunks = [js[i:i + PROCS] for i in range(0, len(js), PROCS)]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for res in run_batch.map(chunks, kwargs={"cfg": cfg, "max_steps": max_steps}):
        for d in res:
            name = f"{d.get('task', 'err')}_s{d.get('seed', 0)}.json"
            Path(out_dir, name).write_text(json.dumps(d, indent=1, default=str))
            print(name, d.get("points"), d.get("steps"), d.get("error", ""), flush=True)
