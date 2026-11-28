"""Generate the fastener teacher corpus (configs/fastener_corpus_v1.json) on Modal: one container per (task, seed).

Each call runs exactly what `tools/gen_fastener_corpus.py plan` lists for its batch, split to one episode
(`tools/teacher_fastener.py record --tasks T --seeds S --workers 1 ...`), keeping --state truth, --no-nudge,
--noise/--noise-prob and --pack. Tars land on a Modal volume at <volume>/<root>/episodes/<task>/<seed>.tar,
i.e. the same layout `rc.data.import_episodes --src` reads.

    modal run tools/modal_corpus.py --limit 8                 # smoke: the first 8 planned episodes
    modal run tools/modal_corpus.py                           # the whole recipe (1,128 attempts)
    modal run tools/modal_corpus.py --batches public__clean   # one batch id from corpus_plan.json

Existing tars are skipped, so a rerun resumes. Env: RC_PACK (a4979fc default, or f864e36) or RC_ENGINE (engine
folder baked into the image); the default root is teacher/fastener_corpus_v1_<pack>, RC_CORPUS_VOLUME (default ghost-store), RC_MODAL_MAX (up to 200; each launch takes 2/3 of what the 250-container workspace leaves free).
Spend: https://modal.com/settings/usage.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
STORE = Path(os.environ.get("RC_STORE", str(Path.home() / "rc_store")))
PACK = os.environ.get("RC_PACK", "a4979fc")      # contestant pack: a4979fc (safety box, judged now) or f864e36
ENGINE = Path(os.environ.get("RC_ENGINE", str(STORE / "org" / f"reality-check-practice-{PACK}" / "engine")))
VOLUME = os.environ.get("RC_CORPUS_VOLUME", "ghost-store")
IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "_plan", "**/.DS_Store", "**/*.mp4"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                 "scipy==1.18.1", "pyyaml==6.0.4")
    .env({"RC_ENGINE": "/engine", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "1", "MUJOCO_GL": "osmesa",
          "PYOPENGL_PLATFORM": "osmesa", "RC_MAX_WORKERS": "1"})
    .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)
WORKSPACE_LIMIT = 250        # Modal containers across ALL running apps in the workspace
HEADROOM = 6


def fit_containers(want: int) -> int:
    """Containers this launch may use without the workspace going over its limit: two thirds of what other running
    apps leave free (so a launch right after still fits), capped at `want`. Only evaluated on the launching machine; containers keep the default."""
    if not modal.is_local():
        return want
    import json as _json
    import subprocess as _sp
    try:
        import shutil as _sh
        cli = _sh.which("modal") or os.path.expanduser("~/.local/bin/modal")
        apps = _json.loads(_sp.run([cli, "app", "list", "--json"], capture_output=True, text=True,
                                   timeout=60).stdout)
        used = sum(int(a.get("tasks") or 0) for a in apps if a.get("state") != "stopped")
    except Exception:  # noqa: BLE001  (no CLI or no network: fall back to a conservative share)
        return min(want, 32)
    free = WORKSPACE_LIMIT - HEADROOM - used
    n = max(8, min(want, free * 2 // 3))    # leave a third of the free room for whoever launches next
    print(f"[modal] workspace containers in use {used}/{WORKSPACE_LIMIT}; this launch uses up to {n}", flush=True)
    return n


vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
app = modal.App("rc-fastener-corpus", image=image)


@app.function(cpu=1.0, memory=4096, timeout=1800, volumes={"/vol": vol},
              max_containers=fit_containers(int(os.environ.get("RC_MODAL_MAX", "200"))))
def record(job: dict) -> dict:
    out = Path("/vol") / job["root"] / "episodes"
    tar = out / job["task"] / f"{job['seed']}.tar"
    if tar.exists():
        return {**job, "status": "exists"}
    # in-process, exactly tools/teacher_fastener.py record for one (task, seed), so the engine's state stays readable
    os.chdir("/repo")
    for p in ("/repo", "/repo/tools"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import teacher_fastener as tf
    pack = f"/repo/{job['pack']}" if job["pack"] else None
    if pack:
        # Modal reuses containers across inputs and teacher_fastener caches its cell (registering the pack only when
        # it builds that cell), so a container that ran a public task first would KeyError on every stand-in task.
        from tools.fastener_pack import register_pack
        register_pack(pack)
    t0 = time.time()
    r = tf._job((job["task"], job["seed"], False, "record", str(out), job["noise_std"], job["noise_prob"], pack,
                 "truth", {}))
    vol.commit()
    cell = getattr(tf, "_CELL", None)
    stop = getattr(getattr(cell, "env", None), "protective_stop", None)
    return {**job, "status": "ok" if tar.exists() else "failed", "success": bool(r.get("success")),
            "points": round(float(r.get("score", 0.0)), 1), "steps": r.get("steps"),
            "protective_stop": dict(stop) if stop else None,
            "mb": round(tar.stat().st_size / 1e6, 1) if tar.exists() else 0.0, "s": round(time.time() - t0, 1),
            "err": r.get("error") or ""}


@app.local_entrypoint()
def main(root: str = "", limit: int = 0, batches: str = ""):
    root = root or f"teacher/fastener_corpus_v1_{PACK}"     # one corpus per engine pack, never mixed
    plan_dir = ROOT / "_plan" / root
    subprocess.run([sys.executable, str(ROOT / "tools" / "gen_fastener_corpus.py"), "plan", "--root", str(plan_dir)],
                   check=True, capture_output=True)
    plan = json.loads((plan_dir / "corpus_plan.json").read_text())
    want = set(batches.split(",")) if batches else None
    jobs = [{"batch": b["id"], "task": t, "seed": s, "noise_std": b["noise_std"], "noise_prob": b["noise_prob"],
             "pack": b["pack"], "root": root}
            for b in plan["batches"] if want is None or b["id"] in want for s in b["seeds"] for t in b["tasks"]]
    if limit:
        # a smoke spread over batches: round-robin one episode per batch until `limit`
        by = {}
        for j in jobs:
            by.setdefault(j["batch"], []).append(j)
        picked, i = [], 0
        while len(picked) < limit and any(i < len(v) for v in by.values()):
            picked += [v[i] for v in by.values() if i < len(v)][: limit - len(picked)]
            i += 1
        jobs = picked
    print(f"[modal-corpus] {len(jobs)} episodes -> volume {VOLUME}:/{root}/episodes", flush=True)
    t0, rows = time.time(), []
    for r in record.map(jobs, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            print(f"[modal-corpus] container error: {r!r}", flush=True)
            continue
        rows.append(r)
        print(f"[{len(rows)}/{len(jobs)}] {r['batch']:28s} {r['task']:28s} s{r['seed']} {r['status']:7s} "
              f"{r.get('mb', '')} MB {r.get('s', '')} s {r.get('points', '')} pts {r.get('steps', '')} st "
              f"{'PSTOP ' + str(r['protective_stop']) if r.get('protective_stop') else ''} {r.get('err', '')}", flush=True)
    ok = sum(r["status"] in ("ok", "exists") for r in rows)
    mb = sum(r.get("mb", 0) for r in rows)
    stops = [r for r in rows if r.get("protective_stop")]
    by = {}
    for r in stops:
        by[r["protective_stop"]["limit"]] = by.get(r["protective_stop"]["limit"], 0) + 1
    print(f"[modal-corpus] protective stops {len(stops)}/{len(rows)} {by} (pack {ENGINE.parent.name})")
    print(f"[modal-corpus] {ok}/{len(jobs)} tars present, {mb / 1000:.2f} GB new, {time.time() - t0:.0f} s")
    log = STORE / "runs" / "corpus" / f"modal_corpus_{int(time.time())}.json"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps(rows, indent=1))
    print("wrote", log)
