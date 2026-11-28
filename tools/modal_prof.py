"""tools/prof_perception.py on Modal: one container call per (task, seed), same image as tools/modal_eval.py.

    modal run tools/modal_prof.py --tasks bolt_and_nut_to_fixture,bolt_to_tray --seeds 7000-7011 --out prof.json
    modal run tools/modal_prof.py --pack configs/champion_gate/standins --profile wide --tasks all --seeds 3000-3007
    RC_PROF_ENV="RC_TRIPOD_CACHE=0,RC_CLASSICAL_CAMS_ONLY=0"   perception flags for an A/B arm (set in the container)
    RC_PROF_CFG="plan_step_s=0"                                 TeacherConfig overrides for an A/B arm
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
ENGINE = Path(os.environ.get("RC_ENGINE", str(STORE / "org" / "reality-check-practice-60b22ac" / "engine")))
WEIGHTS = Path(os.environ.get("RC_WEIGHTS_DIR", str(STORE / "weights" / "det_real_v3" / "det_real_v3")))
IGNORE = [".git", ".board", ".secrets", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4"]
image = (     # tools/modal_eval.py's CPU image
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.15.0", "torchvision==0.29.2", **({"index_url": "https://download.pytorch.org/whl/cpu"} if not os.environ.get("RC_MODAL_GPU") else {}))
    .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                 "scipy==1.18.1", "pyyaml==6.0.4", "ultralytics==8.4.216")
    .env({"RC_ENGINE": "/engine", "RC_WEIGHTS_DIR": "/weights", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "2",
          "MUJOCO_GL": "egl" if os.environ.get("RC_MODAL_GPU") else "osmesa", "PYOPENGL_PLATFORM": "egl" if os.environ.get("RC_MODAL_GPU") else "osmesa", "YOLO_OFFLINE": "1"})
    .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
    .add_local_dir(str(WEIGHTS), "/weights", ignore=IGNORE)
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)

app = modal.App("rc-perc-prof", image=image)
_READY: dict = {}


@app.function(cpu=2.0, memory=6144, timeout=1800, gpu=os.environ.get("RC_MODAL_GPU") or None, max_containers=int(os.environ.get("RC_MODAL_MAX", "40")))
def prof(job: tuple, envs: str, cfg: str = "") -> dict:
    task, seed, pack, profile = job
    os.chdir("/repo")
    for kv in filter(None, envs.split(",")):
        k, v = kv.split("=", 1)
        os.environ[k] = v
    sys.path.insert(0, "/repo/tools")
    import prof_perception as P
    key = (pack, profile, envs, cfg)
    if _READY.get("key") != key:
        P.setup(pack, profile, cfg)
        _READY["key"] = key
    return P.run(task, seed)


@app.local_entrypoint()
def main(tasks: str = "bolt_to_tray,bolt_and_nut_to_fixture", pack: str = "", seeds: str = "7000-7003",
         profile: str = "public", out: str = "", tasks2: str = "", pack2: str = "", seeds2: str = "",
         profile2: str = "public", joblist: str = ""):
    """A second job group (--tasks2/--pack2/--seeds2/--profile2) runs in the same app."""
    sys.path.insert(0, str(ROOT / "tools"))
    sys.path.insert(0, str(ROOT))
    from eval_fastener import parse_seeds
    from tools.fastener_pack import pack_ids
    envs = os.environ.get("RC_PROF_ENV", "")
    cfg = os.environ.get("RC_PROF_CFG", "")       # TeacherConfig overrides for this arm, e.g. plan_step_s=0
    jobs = []
    for item in filter(None, joblist.split(",")):      # explicit "task:seed[:pack[:profile]]" rows
        t, sd, *rest = item.split(":")
        jobs.append((t, int(sd), rest[0] if rest else "", rest[1] if len(rest) > 1 else "public"))
    for ts, pk, sd, pf in ((tasks, pack, seeds, profile), (tasks2, pack2, seeds2, profile2)):
        if not ts or joblist:
            continue
        tl = pack_ids(pk) if pk and ts == "all" else ts.split(",")
        jobs += [(t, s, pk, pf) for t in tl for s in parse_seeds(sd)]
    print(f"[modal-prof] {len(jobs)} episodes, env={envs or '-'}", flush=True)
    rows, t0 = [], time.time()
    for r in prof.map(jobs, kwargs={"envs": envs, "cfg": cfg}, order_outputs=False,
                      return_exceptions=True):
        if isinstance(r, Exception):
            print(f"[modal-prof] error {r!r}", flush=True)
            continue
        rows.append(r)
        a = r["stats"].get("act", {})
        print(f"{r['task']:34s} s{r['seed']} {r['points']:6.1f} {r['end_reason']} act sum {a.get('sum_s')} "
              f"max {a.get('max_ms')}", flush=True)
    path = Path(out or STORE / "runs" / "fastener" / f"modal_prof_{int(time.time())}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"rows": rows, "args": {"jobs": jobs, "env": envs, "cfg": cfg}}, default=str))
    print(f"wrote {path} ({len(rows)} rows, {time.time() - t0:.0f}s)")
