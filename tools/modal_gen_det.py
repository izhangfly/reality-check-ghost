"""Detector training data on Modal GPUs: `tools/gen_det_data.py --fast` in a 12-process pool per L40S container,
each scene batch written as ONE uncompressed tar shard (+ a small JSON index) on a Modal Volume.

Why: one engine process uses ~5% of an L40S. 8-12 processes in one container reach the plateau (measured on
L40S cpu=20, 384 scenes: --fast 297 img/s vs the original path 222 img/s; more processes or cpu=32 do not help,
the engine reset is the bottleneck), and one tar per batch instead of thousands of small files makes the cold read
of a batch ~100x faster (0.8 s vs 96 s for 872 files). `--fast` writes the same bytes as the original path
(`--mode verify` proves it on Modal: sha256 of every JPEG and label file, base vs fast, k=1 vs k=N).

    export MODAL_PROFILE=naturefiaqueduct            # or jellyfishbound; never the gate-only workspace
    export RC_ENGINE=/path/to/reality-check-practice/engine
    export RC_DET_CLASSES=/path/to/perception/classes.json
    M=/path/to/modal    # client >= 1.6
    $M run tools/modal_gen_det.py --run det_v5 --scenes 400 --pack configs/fastener_tasks_v3
    $M run tools/modal_gen_det.py --mode verify --run verify_1 --seeds 100001-100008 --pack configs/fastener_tasks_v3 \\
        --tasks bolt_to_tray,bolt_and_nut_to_fixture,cov2_stand_m16_tray,cov2_sort_three_bolts --ks 1,12
    $M run tools/modal_gen_det.py --mode coldread --run verify_1          # loose files vs tar, fresh containers

Shards land at <volume>:/<run>/shards/b00000.tar (+ /<run>/index/b00000.json: jobs, counts, errors, the sha256 of
every file, throughput and GPU use) and /<run>/meta/{classes.json, run.json}. Before train_det, unpack them to the
training box's local disk (NVMe), never train from the Volume mount:

    python tools/modal_gen_det.py extract /vol/det_v5 /tmp/det_v5 [--check]      # inside a container with the volume
    $M volume get rc-det-shards det_v5 ./shards && python tools/modal_gen_det.py extract ./shards/det_v5 /nvme/det_v5
    python tools/train_det.py --data /tmp/det_v5 ...                              # data.yaml points at /tmp/det_v5

Env knobs (read at launch): RC_GEN_GPU (L40S), RC_GEN_CPU (20), RC_GEN_MEM_MB (49152), RC_GEN_MAX (max GPU
containers, 8), RC_GEN_APP (app name, rc-gen-det), RC_GEN_VOLUME (rc-det-shards). One app per launch, `.map` over
batches inside it, so a 100k-image run is ONE app create (the per-workspace app-create limit is the bottleneck).
Cost: L40S cpu=20 48 GiB is about $3.3 per container-hour, so ~$0.31 per 100k images with --fast at the plateau.
Keep batches big (--batch 256 scenes = ~20 scenes per process): each process pays ~1-2 s of spawn + engine build.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "/repo"          # inside the container
VOL = "/vol"

try:
    import modal
except ImportError:     # `extract` runs anywhere, without modal installed
    modal = None


# ------------------------------------------------------------------ tar shards (no modal needed)
def _files(out: Path) -> list[Path]:
    return sorted(p for sub in ("images", "labels", "meta") if (out / sub).is_dir()
                  for p in (out / sub).rglob("*") if p.is_file())


def sha_manifest(root: Path) -> dict[str, str]:
    """relative path -> sha256 of every image and label file under root."""
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in _files(root)}


def write_tar(out: Path, tar_path: Path) -> int:
    """images/ + labels/ of out as one uncompressed, reproducible tar (sorted, mtime 0, root-owned). Returns bytes."""
    with tarfile.open(tar_path, "w", format=tarfile.PAX_FORMAT) as t:
        for p in _files(out):
            data = p.read_bytes()
            ti = tarfile.TarInfo(str(p.relative_to(out)))
            ti.size, ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = len(data), 0, 0o644, 0, 0, "", ""
            t.addfile(ti, io.BytesIO(data))
    return tar_path.stat().st_size


def extract_shards(src: str | Path, dest: str | Path, check: bool = False) -> dict:
    """Unpack every <src>/shards/*.tar into dest and write dest/data.yaml (path = dest) + classes.json, ready for
    tools/train_det.py --data dest. With check, every file's sha256 is compared with its shard's index."""
    src, dest = Path(src), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    t0, n, bad = time.time(), 0, []
    shards = sorted((src / "shards").glob("*.tar"))
    for tp in shards:
        with tarfile.open(tp) as t:
            t.extractall(dest, filter="data")
            n += sum(1 for m in t.getmembers() if m.isfile())
        if check:
            idx = json.loads((src / "index" / f"{tp.stem}.json").read_text())
            for rel, h in idx["sha256"].items():
                if hashlib.sha256((dest / rel).read_bytes()).hexdigest() != h:
                    bad.append(rel)
    spec = json.loads((src / "meta" / "classes.json").read_text())
    (dest / "classes.json").write_text(json.dumps(spec, indent=2))
    (dest / "data.yaml").write_text(
        f"path: {dest}\ntrain: images/train\nval: images/val\nkpt_shape: [6, 3]\nflip_idx: [0, 1, 2, 3, 4, 5]\n"
        + "names:\n" + "".join(f"  {i}: {nm}\n" for i, nm in enumerate(spec["names"])))
    for s in ("train", "val"):
        (dest / "images" / s).mkdir(parents=True, exist_ok=True)
        (dest / "labels" / s).mkdir(parents=True, exist_ok=True)
    res = {"shards": len(shards), "files": n, "seconds": round(time.time() - t0, 2), "dest": str(dest)}
    if check:
        res["sha_mismatch"] = len(bad)
        res["sha_mismatch_samples"] = bad[:5]
    return res


# ------------------------------------------------------------------ container side
def _paths() -> None:
    os.chdir(REPO)
    for p in (REPO, f"{REPO}/tools"):
        if p not in sys.path:
            sys.path.insert(0, p)


class _GpuSampler:
    """nvidia-smi utilisation / memory once a second while a block runs."""

    def __init__(self):
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
                                   check=False)
                u, m = (float(x) for x in o.stdout.strip().split("\n")[0].split(","))
                self.samples.append((u, m))
            except Exception:  # noqa: BLE001, S110  no GPU / no nvidia-smi: report nothing
                pass
            self._stop.wait(1.0)

    def __enter__(self):
        self._th.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._th.join(timeout=5)

    def stats(self) -> dict:
        u = [s[0] for s in self.samples]
        return {"gpu_util_mean": round(sum(u) / len(u), 1) if u else None, "gpu_util_max": max(u) if u else None,
                "gpu_mem_max_mb": max((s[1] for s in self.samples), default=None)}


def _generate(jobs: list, out: Path, classes: str, workers: int, fast: bool) -> dict:
    """Run gen_det_data scene()/scene_fast() over jobs in a spawn pool of `workers`; files land in out."""
    from multiprocessing import get_context

    import gen_det_data as gen
    shutil.rmtree(out, ignore_errors=True)
    gen.write_meta(out, classes)
    # job = (task, seed, close, rand, pack[, profile, profile_dir]); --mix jobs carry a profile and its folder
    jobs = [(j[0], j[1], str(out), j[2], j[3], f"{REPO}/{j[4]}" if j[4] else "",
             *((j[5], f"{REPO}/{j[6]}" if j[6] else "") if len(j) > 5 else ()), *j[7:]) for j in jobs]
    fn = gen.scene_fast if fast else gen.scene
    t0 = time.time()
    n, errs = 0, []
    with _GpuSampler() as gs, get_context("spawn").Pool(workers, initializer=gen._init, initargs=(classes,)) as pool:
        t_pool = time.time()
        for r in pool.imap(fn, jobs, chunksize=1):
            n += r["images"]
            if "error" in r:
                errs.append(r)
        wall = time.time() - t_pool
    return {"variant": "fast" if fast else "base", "workers": workers, "scenes": len(jobs), "images": n,
            "errors": len(errs), "error_samples": errs[:3], "wall_s": round(wall, 2),
            "wall_incl_spawn_s": round(time.time() - t0, 2), "img_per_s": round(n / max(wall, 1e-9), 2),
            **gs.stats(), "host": {"cpus": len(os.sched_getaffinity(0)), "node": os.uname().nodename}}


def _gen_batch(batch: str, run: str, jobs: list, workers: int, fast: bool = True) -> dict:
    _paths()
    out = Path("/tmp/det") / batch
    res = _generate(jobs, out, "/classes.json", workers, fast)
    shas = sha_manifest(out)
    tar_local = Path("/tmp") / f"{batch}.tar"
    res["tar_bytes"] = write_tar(out, tar_local)
    rd = Path(VOL) / run
    (rd / "shards").mkdir(parents=True, exist_ok=True)
    (rd / "index").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    shutil.copyfile(tar_local, rd / "shards" / f"{batch}.tar")
    idx = {"batch": batch, "jobs": jobs, **{k: v for k, v in res.items() if k != "host"}, "files": len(shas),
           "sha256": shas}
    (rd / "index" / f"{batch}.json").write_text(json.dumps(idx))
    res["vol_write_s"] = round(time.time() - t0, 2)
    t0 = time.time()
    _VOLUME.commit()
    res["vol_commit_s"] = round(time.time() - t0, 2)
    shutil.rmtree(out, ignore_errors=True)
    tar_local.unlink()
    res["batch"] = batch
    return res


def _verify(run: str, jobs: list, ks: list[int], loose: bool) -> dict:
    """base vs fast on the same jobs in THIS container at each k: sha256 of every file + throughput, and the tar
    round trip (fast output -> tar -> extract) against the loose files."""
    _paths()
    rows, mani = [], {}
    order = []
    for i, k in enumerate(ks):        # alternate which arm goes first so warm-up favours neither
        order += [(k, False), (k, True)] if i % 2 == 0 else [(k, True), (k, False)]
    for k, fast in order:
        out = Path("/tmp/v") / f"{'fast' if fast else 'base'}_k{k}"
        r = _generate(jobs, out, "/classes.json", k, fast)
        mani[(k, fast)] = sha_manifest(out)
        rows.append(r)
        print(json.dumps({x: y for x, y in r.items() if x != "error_samples"}), flush=True)
    ref = mani[(ks[0], False)]
    ident = {}
    for (k, fast), m in mani.items():
        ident[f"{'fast' if fast else 'base'}_k{k}"] = {
            "files": len(m), "same_names": set(m) == set(ref),
            "sha_mismatch": sum(m.get(x) != h for x, h in ref.items()) + len(set(m) - set(ref))}
    fast_dir = Path("/tmp/v") / f"fast_k{ks[-1]}"
    tar_p = Path("/tmp/v/fast.tar")
    tar_bytes = write_tar(fast_dir, tar_p)
    ex = Path("/tmp/v/extracted")
    with tarfile.open(tar_p) as t:
        t.extractall(ex, filter="data")
    m_ex = sha_manifest(ex)
    tar_check = {"tar_bytes": tar_bytes, "files": len(m_ex), "manifest_equal": m_ex == mani[(ks[-1], True)]}
    if loose:                         # keep one batch on the volume, loose and as a shard, for --mode coldread
        rd = Path(VOL) / run
        shutil.rmtree(rd, ignore_errors=True)
        (rd / "shards").mkdir(parents=True)
        (rd / "index").mkdir(parents=True)
        (rd / "meta").mkdir(parents=True)
        shutil.copytree(fast_dir / "images", rd / "loose" / "images")
        shutil.copytree(fast_dir / "labels", rd / "loose" / "labels")
        shutil.copyfile(tar_p, rd / "shards" / "b00000.tar")
        (rd / "index" / "b00000.json").write_text(json.dumps({"batch": "b00000", "sha256": m_ex}))
        shutil.copyfile("/classes.json", rd / "meta" / "classes.json")
        _VOLUME.commit()
    shutil.rmtree("/tmp/v", ignore_errors=True)
    return {"rows": rows, "identity": ident, "tar": tar_check}


def _coldread(run: str, how: str) -> dict:
    """Fresh container: copy one batch from the volume to local disk, as loose files or as tar + extract."""
    rd = Path(VOL) / run
    dest = Path("/tmp/cold")
    t0 = time.time()
    if how == "loose":
        n = 0
        for p in sorted((rd / "loose").rglob("*")):
            if p.is_file():
                q = dest / p.relative_to(rd / "loose")
                q.parent.mkdir(parents=True, exist_ok=True)
                q.write_bytes(p.read_bytes())
                n += 1
        res = {"files": n}
    else:
        res = extract_shards(rd, dest, check=False)
    res.update({"how": how, "seconds": round(time.time() - t0, 2), "bytes": sum(
        p.stat().st_size for p in dest.rglob("*") if p.is_file()), "node": os.uname().nodename})
    return res


# ------------------------------------------------------------------ modal app
if modal is not None:
    STORE = Path(os.environ.get("RC_STORE", str(Path.home() / "rc_store")))
    ENGINE = Path(os.environ.get("RC_ENGINE", str(STORE / "org" / "reality-check-practice" / "engine")))
    CLASSES = Path(os.environ.get("RC_DET_CLASSES",
                                  str(STORE / "weights" / "w3joe_perception" / "perception" / "classes.json")))
    GPU = os.environ.get("RC_GEN_GPU", "L40S") or None
    CPU = float(os.environ.get("RC_GEN_CPU", "20"))
    MEM = int(os.environ.get("RC_GEN_MEM_MB", "49152"))
    MAX = int(os.environ.get("RC_GEN_MAX", "8"))
    IGNORE = [".git", ".board", ".secrets", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store",
              "**/*.mp4", "**/*.pt", "**/*.onnx", "**/*.safetensors", "**/*.tar", "**/*.zip", "runs", "outputs",
              "data", "weights", "configs/champion_gate"]
    _NVIDIA_EGL_VENDOR = '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}'

    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("libgl1", "libegl1", "libglvnd0", "libgles2", "libegl-mesa0", "libosmesa6", "libglib2.0-0",
                     "libgomp1")
        # glvnd needs a vendor file to find the NVIDIA EGL driver the GPU runtime injects (infra/modal/images.py)
        .run_commands("mkdir -p /usr/share/glvnd/egl_vendor.d",
                      f"echo '{_NVIDIA_EGL_VENDOR}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json")
        .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                     "scipy==1.18.1", "pyyaml==6.0.4")
        .env({"RC_ENGINE": "/engine", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "1", "MUJOCO_GL": "egl",
              "PYOPENGL_PLATFORM": "egl", "NVIDIA_DRIVER_CAPABILITIES": "all", "PYTHONDONTWRITEBYTECODE": "1",
              "RC_FASTENER": f"{REPO}/submission/fastener_v2"})
        .add_local_file(str(CLASSES), "/classes.json")
        .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
        .add_local_dir(str(ROOT), REPO, ignore=IGNORE)
    )
    app = modal.App(os.environ.get("RC_GEN_APP", "rc-gen-det"), image=image)
    _VOLUME = modal.Volume.from_name(os.environ.get("RC_GEN_VOLUME", "rc-det-shards"), create_if_missing=True)

    @app.function(gpu=GPU, cpu=CPU, memory=MEM, timeout=3600, max_containers=MAX, volumes={VOL: _VOLUME})
    def gen_batch(batch: str, run: str, jobs: list, workers: int = 12, fast: bool = True) -> dict:
        return _gen_batch(batch, run, jobs, workers, fast)

    @app.function(gpu=GPU, cpu=CPU, memory=MEM, timeout=3600, volumes={VOL: _VOLUME})
    def verify(run: str, jobs: list, ks: list, loose: bool = True) -> dict:
        return _verify(run, jobs, ks, loose)

    @app.function(cpu=4.0, memory=8192, timeout=900, volumes={VOL: _VOLUME})
    def cold_loose(run: str) -> dict:
        return _coldread(run, "loose")

    @app.function(cpu=4.0, memory=8192, timeout=900, volumes={VOL: _VOLUME})
    def cold_tar(run: str) -> dict:
        return _coldread(run, "tar")

    @app.function(cpu=2.0, memory=2048, timeout=300, volumes={VOL: _VOLUME})
    def write_run_meta(run: str, meta: dict) -> None:
        rd = Path(VOL) / run / "meta"
        rd.mkdir(parents=True, exist_ok=True)
        shutil.copyfile("/classes.json", rd / "classes.json")
        (rd / "run.json").write_text(json.dumps(meta, indent=1))
        _VOLUME.commit()

    def _seeds(spec: str) -> list[int]:
        out = []
        for part in spec.split(","):
            a, _, b = part.partition("-")
            out += list(range(int(a), int(b or a) + 1))
        return out

    @app.local_entrypoint()
    def main(mode: str = "gen", run: str = "", scenes: int = 300, seed0: int = 100000, seeds: str = "",
             tasks: str = "", pack: str = "", close: int = 4, rand: int = 2, batch: int = 256, workers: int = 12,
             ks: str = "1,12", cpu: float = 0.0, base: bool = False, out: str = "", mix: str = ""):
        """mode gen: generate --scenes per task from --seed0 (or --seeds) in batches of --batch scenes.
        --mix smallparts (gen): ignore --tasks/--pack/--scenes; render --scenes TOTAL scenes (default 300 -> pass
        e.g. 6000) split over the train-like packs with flat washers and small nuts oversampled, half under the
        eval-cap profile (tools/det_mix.py), seeds from --seed0 (must be >= 7,000,000).
        --mix edge_nuts (gen): det_small_v2, ~5 frames per scene: on-edge M12-M24 nuts partly cut by the image border
        (tripod side edges, far side x 0.80-0.90, wrist top edge), seeds >= 7,200,000 (gen_det_data.scene_edge).
        --mix leaning (gen): det_small_v3, parts leaning on the fixture block / propped on edge against it or against
        parts (partly or fully hidden), visible-mask labels, per-frame visibility in meta/ (gen_det_data.scene_lean),
        seeds >= 7,400,000.
        mode verify: base vs fast at each k in --ks in one container (+ cpu override). mode coldread: --run."""
        assert run, "--run NAME is required (folder on the volume)"
        if mode == "coldread":
            a, b = cold_loose.spawn(run), cold_tar.spawn(run)
            res = {"loose": a.get(), "tar": b.get()}
            print(json.dumps(res, indent=1))
            return
        sys.path.insert(0, str(ROOT / "tools"))
        from gen_det_data import TASKS
        if mix:
            assert mix in ("smallparts", "edge_nuts", "leaning") and mode == "gen", "--mix smallparts|edge_nuts|leaning, mode gen only"
            import det_mix
            if mix == "leaning":        # det_small_v3: --scenes = total scenes (~5 frames each)
                rows = det_mix.plan_lean(scenes, seed0)
                jobs = det_mix.jobs_from_plan(rows, close, rand, "leaning")
            elif mix == "edge_nuts":      # --scenes = total scenes (~5 frames each); on-edge nuts cut by the frame border
                rows = det_mix.plan_edge(scenes, seed0)
                jobs = det_mix.jobs_from_plan(rows, close, rand, "edge_nuts")
            else:
                rows = det_mix.plan(scenes, seed0)
                jobs = det_mix.jobs_from_plan(rows, close, rand)
            task_list, pack = [r["task"] + "@" + r["profile"] + f"x{r['scenes']}" for r in rows], f"mix:{mix}"
            seed_list = [min(j[1] for j in jobs), max(j[1] for j in jobs)]
        else:
            task_list = [t for t in tasks.split(",") if t] or list(TASKS)
            if pack and not tasks:
                from fastener_pack import pack_ids
                task_list += pack_ids(ROOT / pack)
            seed_list = _seeds(seeds) if seeds else [seed0 + i for i in range(scenes)]
            jobs = [(t, s, close, rand, pack) for t in task_list for s in seed_list]
        t0 = time.time()
        if mode == "verify":
            fn = verify.with_options(cpu=cpu) if cpu else verify
            res = fn.remote(run, jobs, [int(k) for k in ks.split(",")], True)
            res["jobs"], res["tasks"], res["cpu"] = len(jobs), task_list, cpu or CPU
            print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
            for r in res["rows"]:
                print(f"{r['variant']:4s} k={r['workers']:<3d} {r['images']:6d} img {r['wall_s']:7.1f} s "
                      f"{r['img_per_s']:7.1f} img/s  gpu {r['gpu_util_mean']}%  errors {r['errors']}")
        else:
            batches = [jobs[i:i + batch] for i in range(0, len(jobs), batch)]
            write_run_meta.remote(run, {"tasks": task_list, "seeds": [seed_list[0], seed_list[-1]], "close": close,
                                        "rand": rand, "pack": pack, "batches": len(batches), "fast": not base,
                                        "workers": workers, "gpu": GPU, "cpu": CPU, "ts": time.time()})
            fn = gen_batch.with_options(cpu=cpu) if cpu else gen_batch
            rows = []
            for r in fn.map([f"b{i:05d}" for i in range(len(batches))], [run] * len(batches), batches,
                            [workers] * len(batches), [not base] * len(batches)):
                rows.append(r)
                print(f"[gen] {r['batch']} {r['images']} img {r['img_per_s']} img/s gpu {r['gpu_util_mean']}% "
                      f"errors {r['errors']} ({len(rows)}/{len(batches)})", flush=True)
            n = sum(r["images"] for r in rows)
            res = {"run": run, "batches": len(rows), "scenes": len(jobs), "images": n,
                   "errors": sum(r["errors"] for r in rows), "wall_s": round(time.time() - t0),
                   "container_s": round(sum(r["wall_incl_spawn_s"] for r in rows)),
                   "img_per_s_per_container": round(sum(r["img_per_s"] for r in rows) / max(1, len(rows)), 1),
                   "gpu_util_mean": round(sum(r["gpu_util_mean"] or 0 for r in rows) / max(1, len(rows)), 1)}
            print(json.dumps(res, indent=1))
        if out:
            Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "extract":
        print(json.dumps(extract_shards(sys.argv[2], sys.argv[3], check="--check" in sys.argv), indent=1))
    else:
        print(__doc__)
