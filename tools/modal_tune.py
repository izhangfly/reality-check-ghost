"""Modal CPU fan-out for `tools/tune_teacher.py`: one call per (candidate, task, seed, state) episode, physics only.

Not run directly: `python tools/tune_teacher.py run --backend modal --engine f864e36 ...` imports this module after
choosing the engine (RC_TUNE_ENGINE), starts the app and maps episodes over `episode`. The teacher repo under test
(RC_TUNE_REPO = --repo: rc/, tools/, configs/, submission/teacher), this tuner file and the engine folder are copied
into the image at launch, so the run uses those working trees as they are. The event pack is private: it only goes into the image in our own Modal workspace.

Container: 1 physical core, 2 GiB (~$0.063/h); `max_containers` is set per run (default 240).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("RC_TUNE_REPO") or ROOT)      # the teacher under test (tune_teacher.py --repo)
ENGINE = Path(os.environ.get("RC_TUNE_ENGINE") or os.environ.get("RC_ENGINE") or "/nonexistent")
MOUNT_YAW = os.environ.get("RC_TOOL_MOUNT_YAW")       # set only for the 8eda78f GitHub pack ("0")
ENGINE_IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "**/.DS_Store", "**/*.mp4"]   # assets stay
IGNORE = ENGINE_IGNORE + ["**/*.pt", "**/*.jpg", "**/*.png", "**/*.npz"]

env = {"RC_ENGINE": "/engine", "RC_TUNE_REPO": "/repo", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "1",
       "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MUJOCO_GL": "egl", "PYTHONUNBUFFERED": "1",
       "PYTHONWARNINGS": "ignore::UserWarning"}
if MOUNT_YAW is not None:
    env["RC_TOOL_MOUNT_YAW"] = MOUNT_YAW

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libglib2.0-0", "libgomp1")
    .pip_install("mujoco==4.0.1", "numpy==2.4.6", "pillow==13.0.0", "scipy==1.18.1", "pyyaml==6.0.4",
                 "opencv-python-headless==5.1.0.95")
    .env(env)
    .add_local_dir(str(ENGINE), "/engine", ignore=ENGINE_IGNORE)
    .add_local_dir(str(REPO / "rc"), "/repo/rc", ignore=IGNORE)
    .add_local_dir(str(REPO / "tools"), "/repo/tools", ignore=IGNORE)
    .add_local_dir(str(REPO / "configs"), "/repo/configs", ignore=IGNORE)
    .add_local_dir(str(REPO / "submission" / "teacher"), "/repo/submission/teacher", ignore=IGNORE)
    .add_local_file(str(ROOT / "tools" / "tune_teacher.py"), "/repo/tools_tune/tune_teacher.py")
)

app = modal.App("rc-tune-teacher", image=image)


@app.function(cpu=1.0, memory=2048, timeout=900, max_containers=240, scaledown_window=30, retries=1)
def episode(job: dict) -> dict:
    t0 = time.time()
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools", "/repo/submission/teacher", "/repo/tools_tune"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import tune_teacher
    r = tune_teacher.run_job(job)
    r["host"] = os.environ.get("MODAL_TASK_ID") or os.uname().nodename
    r["t_start"], r["t_end"] = t0, time.time()
    return r
