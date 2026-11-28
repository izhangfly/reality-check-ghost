"""Generate YOLO-pose detector data from mid-episode teacher rollouts (perfect sim labels).

`gen_det_data.py` covers step-0 scenes and poses the arm over random parts, but the controller's failures happen later:
parts already in fixture seats, re-look/verify viewpoints, pushes and recovery. This recorder runs the privileged teacher
and writes labelled camera frames at phase changes and every N steps, using the same YOLO-pose schema.

    python tools/gen_det_episode_data.py --out $RC_STORE/det/real_v3_ep --tasks bolt_and_nut_to_fixture --seeds 100-111
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))

from eval_fastener import MAX_WORKERS, limit_threads, parse_seeds  # noqa: E402

CAMS = ("left", "right", "wrist")
INTERESTING = {"push", "relook", "centre", "insert", "release", "verify", "stall"}
_W: dict = {}


def _init(classes_path: str, pack: str) -> None:
    limit_threads()
    from rc.sim.tabletop_env import TabletopCell
    import gen_det_data as base

    if pack:
        from fastener_pack import register_pack
        register_pack(pack)
    _W["env"] = TabletopCell()
    spec = json.loads(Path(classes_path).read_text())
    base._W["name_to_id"] = spec["name_to_id"]
    base._W["fixture_kpts"] = spec["keypoints"]["fixture"]
    _W["base"] = base


class DetRecorder:
    def __init__(self, out: str, every: int, quality: int = 90):
        self.out = Path(out)
        self.every = every
        self.quality = quality
        self.count = 0

    def begin(self, cell, obs, task_id: str, seed: int) -> None:
        self.cell = cell
        self.task = task_id
        self.seed = seed
        self.step = 0
        self.last_phase = ""
        self._save(obs.images, 0, "reset")

    def add(self, dq, grip, res, phase: str, dq_clean=None) -> None:
        self.step += 1
        head = (phase or "").split(":", 1)[0]
        changed = phase != self.last_phase
        if self.step % self.every == 0 or (changed and head in INTERESTING):
            self._save(res.obs.images, self.step, head or "step")
        self.last_phase = phase

    def end(self, result: dict) -> None:
        self.success = bool(result.get("success"))

    def _save(self, images, step: int, tag: str) -> None:
        base = _W["base"]
        masks = self.cell.masks()
        split = "val" if self.seed % 10 == 0 else "train"
        safe_task = self.task.replace("cov_", "")
        for cam in CAMS:
            img = np.asarray(images[cam])
            h, w = img.shape[:2]
            rows = base._label_rows(self.cell, masks, cam, w, h, 40)
            stem = f"ep_{safe_task}_{self.seed}_{step:04d}_{tag}_{cam}".replace("/", "_")
            Image.fromarray(img).save(self.out / "images" / split / f"{stem}.jpg", quality=self.quality, subsampling=0)
            (self.out / "labels" / split / f"{stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
            self.count += 1


def episode(job) -> dict:
    task, seed, out, every, pack = job
    from rc.oracle.fastener_sim import run_episode

    rec = DetRecorder(out, every)
    try:
        r = run_episode(_W["env"], task, seed, nudge=True, recorder=rec, max_steps=900)
        return {"task": task, "seed": seed, "images": rec.count, "success": bool(r.get("success")),
                "steps": r.get("steps"), "error": r.get("error")}
    except Exception as exc:  # noqa: BLE001
        return {"task": task, "seed": seed, "images": rec.count, "error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="bolt_and_nut_to_fixture")
    ap.add_argument("--seeds", default="100-111")
    ap.add_argument("--every", type=int, default=8, help="save every N steps, plus interesting phase changes")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--pack", default="")
    ap.add_argument("--classes", default=os.path.expandvars("$RC_STORE/weights/w3joe_perception/perception/classes.json"))
    a = ap.parse_args()
    out = Path(a.out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    spec = json.loads(Path(a.classes).read_text())
    (out / "classes.json").write_text(json.dumps(spec, indent=2))
    (out / "data.yaml").write_text(
        f"path: {out}\ntrain: images/train\nval: images/val\nkpt_shape: [6, 3]\nflip_idx: [0, 1, 2, 3, 4, 5]\n"
        + "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(spec["names"])))
    jobs = [(t, s, str(out), a.every, a.pack) for t in a.tasks.split(",") for s in parse_seeds(a.seeds)]
    t0, n, errs, rows = time.time(), 0, [], []
    with get_context("spawn").Pool(min(a.workers, MAX_WORKERS), initializer=_init, initargs=(a.classes, a.pack)) as pool:
        for i, r in enumerate(pool.imap_unordered(episode, jobs, chunksize=1)):
            rows.append(r)
            n += r["images"]
            if r.get("error"):
                errs.append(r)
            print(f"[ep-gen] {i + 1}/{len(jobs)} episodes, {n} images, {time.time() - t0:.0f}s, errors {len(errs)}", flush=True)
    summary = {"episodes": len(jobs), "images": n, "errors": len(errs), "error_samples": errs[:5],
               "seconds": round(time.time() - t0), "rows": sorted(rows, key=lambda x: (x["task"], x["seed"]))}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}))


if __name__ == "__main__":
    main()
