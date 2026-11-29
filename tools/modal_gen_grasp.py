"""learned_grasp data on Modal CPU containers: teacher rollouts on a noisy-truth source with K grasp trials at every
thin-washer / small-nut grasp hover (rc/grasp/capture.py). One npz shard per batch on a Modal Volume.

    export MODAL_PROFILE=naturefiaqueduct RC_ENGINE=/path/to/reality-check-practice/engine
    $M run tools/modal_gen_grasp.py --run lg_v1 --packs-root /path/to/configs/sweep --eps 8000 --seed0 9200000
    $M volume get rc-grasp-data lg_v1 ./lg_v1

Local smoke (no Modal): python tools/modal_gen_grasp.py local <packs_root> <out.npz> [n_eps]

Shard: crops [N,160,160,3] uint8, ctx [N,NCTX], cands [N,K,5], label [N,K], sub [N,K,6], err [N,4] + meta (json).
Train-like packs only (sweep stand-ins b2-b6 public, evalprof b2-b6 eval profile), seeds >= 9,200,000.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "/repo"
VOL = "/vol"
PUB_PACKS = ("b2_standins", "b3_standins", "b4_standins", "b5_standins", "b6_standins")
EVAL_PACKS = ("b2_evalprof", "b3_evalprof", "b4_evalprof", "b5_evalprof", "b6_evalprof")
SCOPE = ("washer_m12", "washer_m16", "washer_m20", "washer_m33", "nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30",
         "nut_m36")

P_STALE = float(os.environ.get("RC_LG_P_STALE", "0.30"))   # hover re-looks that leave the estimate stale
P_FAR = float(os.environ.get("RC_LG_P_FAR", "0.08"))       # ... that leave it mis-bound, 4-15 cm off

try:
    import modal
except ImportError:
    modal = None


def scope_tasks(pack_dir: Path) -> list[tuple[str, float]]:
    """(task, weight): tasks with an in-scope part; washer tasks x2, nut tasks x1.5 (the miss census: washer/flat
    238, nut/on_edge 103, nut/flat 95 of 1,373 camera grasp misses)."""
    out = []
    for p in sorted(pack_dir.glob("*.json")):
        doc = json.loads(p.read_text())
        kinds = {pt.get("part") for pt in doc.get("parts", [])} & set(SCOPE)
        if kinds:
            out.append((doc["task_id"], 2.0 if any(k.startswith("washer") for k in kinds) else 1.5))
    return out


def make_jobs(packs_root: Path, n_eps: int, seed0: int, pub_frac: float = 0.75) -> list[tuple]:
    import random
    rnd = random.Random(seed0)
    pub = [(f"{n}", "public", t, w) for n in PUB_PACKS for t, w in scope_tasks(packs_root / n)]
    ev = [(f"{n}", "eval", t, w) for n in EVAL_PACKS for t, w in scope_tasks(packs_root / n)]
    jobs = []
    for i in range(n_eps):
        L = pub if rnd.random() < pub_frac else ev
        pk, prof, task, _ = rnd.choices(L, weights=[x[3] for x in L])[0]
        jobs.append((pk, prof, task, seed0 + i, round(rnd.uniform(0.8, 2.2), 2), P_STALE, P_FAR))
    return jobs


# ------------------------------------------------------------------ worker (one process)
_W: dict = {}


def _init(repo: str, packs_root: str, k: int) -> None:
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    for p in (repo, f"{repo}/tools"):
        if p not in sys.path:
            sys.path.insert(0, p)
    from rc.sim.tabletop_env import TabletopCell
    _W["cell"] = TabletopCell(render=False)
    _W["packs_root"] = Path(packs_root)
    _W["k"] = k
    _W["registered"] = set()


def run_job(job: tuple) -> dict:
    import numpy as np
    from fastener_pack import register_pack
    from rc.grasp.capture import GraspCapture, rollout
    pk, prof, task, seed, ns = job[:5]
    ps = float(job[5]) if len(job) > 5 else 0.0
    pf = float(job[6]) if len(job) > 6 else 0.0
    pdir = _W["packs_root"] / pk
    if pk not in _W["registered"]:
        register_pack(str(pdir))
        _W["registered"].add(pk)
    if prof == "eval":
        from rc_engine.tasks import variation
        variation.load_eval_profile(pdir)
    recs: list = []
    cap = GraspCapture(_W["cell"], recs.append, np.random.default_rng(seed * 13 + 5), k=_W["k"], explore=0.25,
                       tag={"pack": pk, "profile": prof, "task": task, "seed": seed, "noise": ns, "p_stale": ps, "p_far": pf})
    try:
        r = rollout(_W["cell"], task, seed, cap, noise_scale=ns, profile=prof, p_stale=ps, p_far=pf)
    except Exception as exc:  # noqa: BLE001
        r = {"task": task, "seed": seed, "error": f"{type(exc).__name__}: {exc}", "events": 0, "trials": 0}
    r["cap_errors"] = cap.errors[:3]
    return {"summary": r, "recs": recs}


def pack_records(recs: list) -> dict:
    import numpy as np
    if not recs:
        return {}
    K = max(len(r["label"]) for r in recs)
    recs = [r for r in recs if len(r["label"]) == K]
    return {"crops": np.stack([r["crop"] for r in recs]), "ctx": np.stack([r["ctx"] for r in recs]),
            "cands": np.stack([r["cands"] for r in recs]).astype(np.float32),
            "label": np.stack([r["label"] for r in recs]), "sub": np.stack([r["sub"] for r in recs]),
            "err": np.stack([r["err"] for r in recs]),
            "meta": np.array([json.dumps(r["meta"]) for r in recs])}


def run_batch(jobs: list, repo: str, packs_root: str, k: int, workers: int) -> tuple[dict, list]:
    from multiprocessing import get_context
    recs, summ = [], []
    with get_context("spawn").Pool(workers, initializer=_init, initargs=(repo, packs_root, k)) as pool:
        for r in pool.imap_unordered(run_job, jobs, chunksize=1):
            recs += r["recs"]
            summ.append(r["summary"])
    return pack_records(recs), summ


# ------------------------------------------------------------------ modal
if modal is not None:
    ENGINE = Path(os.environ.get("RC_ENGINE", ""))
    PACKS = Path(os.environ.get("RC_GRASP_PACKS", "/home/deploy/team/wt-lossaudit/configs/sweep"))
    CPU = float(os.environ.get("RC_GEN_CPU", "16"))
    MEM = int(os.environ.get("RC_GEN_MEM_MB", "32768"))
    MAX = int(os.environ.get("RC_GEN_MAX", "64"))
    IGNORE = [".git", ".board", ".secrets", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store",
              "**/*.mp4", "**/*.pt", "**/*.ts", "**/*.onnx", "**/*.safetensors", "**/*.tar", "**/*.zip", "runs",
              "outputs", "data", "weights", "portal", "notes"]
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("libgl1", "libegl1", "libglvnd0", "libgles2", "libegl-mesa0", "libosmesa6", "libglib2.0-0",
                     "libgomp1")
        .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                     "scipy==1.18.1", "pyyaml==6.0.4")
        .env({"RC_ENGINE": "/engine", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "1", "MUJOCO_GL": "osmesa",
              "PYOPENGL_PLATFORM": "osmesa", "PYTHONDONTWRITEBYTECODE": "1"})
        .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
        .add_local_dir(str(PACKS), "/packs", ignore=["**/*_jobs.json"])
        .add_local_dir(str(ROOT), REPO, ignore=IGNORE)
    )
    app = modal.App(os.environ.get("RC_GEN_APP", "alex-lgrasp-gen"), image=image)
    _VOLUME = modal.Volume.from_name(os.environ.get("RC_GEN_VOLUME", "rc-grasp-data"), create_if_missing=True)

    @app.function(cpu=CPU, memory=MEM, timeout=3600, max_containers=MAX, volumes={VOL: _VOLUME})
    def gen_batch(batch: str, run: str, jobs: list, k: int, workers: int) -> dict:
        import numpy as np
        os.chdir(REPO)
        sys.path.insert(0, REPO)
        t0 = time.time()
        arrs, summ = run_batch(jobs, REPO, "/packs", k, workers)
        rd = Path(VOL) / run
        rd.mkdir(parents=True, exist_ok=True)
        if arrs:
            tmp = Path("/tmp") / f"{batch}.npz"
            np.savez(tmp, **arrs)
            import shutil
            shutil.copyfile(tmp, rd / f"{batch}.npz")
        (rd / f"{batch}.json").write_text(json.dumps(summ))
        _VOLUME.commit()
        n = int(arrs["label"].shape[0]) if arrs else 0
        return {"batch": batch, "events": n, "trials": int(arrs["label"].size) if arrs else 0,
                "pos": int(arrs["label"].sum()) if arrs else 0, "eps": len(jobs), "wall_s": round(time.time() - t0, 1),
                "errors": sum(1 for s in summ if s.get("error")), "err_samples": [s for s in summ if s.get("error")][:2],
                "cap_err": [s["cap_errors"] for s in summ if s.get("cap_errors")][:2]}

    @app.local_entrypoint()
    def main(run: str = "", eps: int = 400, seed0: int = 9200000, k: int = 24, batch: int = 96, workers: int = 16,
             out: str = ""):
        assert run and seed0 >= 9_000_000
        jobs = make_jobs(PACKS, eps, seed0)
        batches = [jobs[i:i + batch] for i in range(0, len(jobs), batch)]
        print(f"[gen] {len(jobs)} episodes in {len(batches)} batches, K={k}", flush=True)
        t0, rows = time.time(), []
        for r in gen_batch.map([f"b{i:05d}" for i in range(len(batches))], [run] * len(batches), batches,
                               [k] * len(batches), [workers] * len(batches), return_exceptions=True):
            if isinstance(r, Exception):
                print("[gen] batch failed:", repr(r)[:300], flush=True)
                continue
            rows.append(r)
            print(f"[gen] {r['batch']} eps {r['eps']} events {r['events']} trials {r['trials']} pos {r['pos']} "
                  f"wall {r['wall_s']} s errors {r['errors']} {r['err_samples'][:1]} {r['cap_err'][:1]} "
                  f"({len(rows)}/{len(batches)}, {time.time() - t0:.0f} s)", flush=True)
        res = {"run": run, "batches": len(rows), "events": sum(r["events"] for r in rows),
               "trials": sum(r["trials"] for r in rows), "pos": sum(r["pos"] for r in rows),
               "container_s": round(sum(r["wall_s"] for r in rows)), "wall_s": round(time.time() - t0)}
        print(json.dumps(res, indent=1))
        if out:
            Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "local":
        import numpy as np
        sys.path.insert(0, str(ROOT))
        jobs = make_jobs(Path(sys.argv[2]), int(sys.argv[4]) if len(sys.argv) > 4 else 2, 9200000)
        _init(str(ROOT), sys.argv[2], 6)
        recs = []
        for j in jobs:
            r = run_job(j)
            print(r["summary"])
            recs += r["recs"]
        arrs = pack_records(recs)
        np.savez(sys.argv[3], **arrs)
        print({k: v.shape for k, v in arrs.items()})
    else:
        print(__doc__)
