"""Paint the teacher corpus with SAM 3 (GHOST views) on Modal, in two stages.

1. boxes (CPU, simulator): replay each episode from its seed and applied actions, and for the left and right camera at
   every step write three prompts: the target part's box (sim truth, jittered like a detector box), a box around the
   gripper (projected from the proprio end-effector position) and the destination seat's outline. The replay is checked
   against the recorded joint states.
2. paint (GPU): SAM 3's box-prompted tracker turns both boxes into silhouettes and rc.perception.paint.paint_one (the
   same function the policy must use) paints the frame. Writes a new tar with the painted left/right frames; the wrist
   stays raw. The layout is unchanged, so rc.data.import_episodes reads it directly.

At inference the same three prompts come from the detector (target box), the proprio (gripper box) and the estimated
fixture pose (destination outline), through the same SAM 3 call and the same paint function.

    modal run --detach tools/modal_paint.py --root teacher/fastener_corpus_v2_sub8 [--limit 2]
"""
from __future__ import annotations

import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1] if len(Path(__file__).resolve().parents) > 1 else Path("/repo")
ENGINE = Path(os.environ.get("RC_ENGINE", str(Path(os.environ.get("RC_STORE", "/Volumes/YES/rc")) / "org" / "reality-check-contestants" / "engine")))
IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "_plan", "**/.DS_Store", "**/*.mp4", "docs", "portal"]
CAMS = ("left", "right")                      # painted views; the wrist is passed through
GRIP_HALF = 0.09                              # half edge of the box around the end effector (m)

vol = modal.Volume.from_name("ghost-store", create_if_missing=True)
app = modal.App("ghost-paint")

sim_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                 "scipy==1.18.1", "pyyaml==6.0.4")
    .env({"RC_ENGINE": "/engine", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "1", "MUJOCO_GL": "osmesa",
          "PYOPENGL_PLATFORM": "osmesa"})
    .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)
gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .uv_pip_install("torch", "torchvision", "transformers==5.22.2", "numpy", "pillow",
                    "opencv-python-headless", "pyyaml", "scipy")
    .env({"PYTHONPATH": "/repo"})
    .add_local_dir(str(ROOT / "rc"), "/repo/rc", ignore=IGNORE)
)


def _read(tar: Path, name: str) -> bytes:
    with tarfile.open(tar) as tf:
        return tf.extractfile(name).read()


@app.function(image=sim_image, cpu=1.0, memory=4096, timeout=1800, volumes={"/vol": vol}, max_containers=120, retries=1)
def boxes(job: dict) -> dict:
    sys.path[:0] = ["/repo", "/repo/tools"]
    import numpy as np

    vol.reload()
    rel = f"{job['task']}/{job['seed']}"
    tar = Path("/vol") / job["root"] / "episodes" / f"{rel}.tar"
    out = Path("/vol") / job["root"] / "boxes" / f"{rel}.json"
    if out.exists():
        return {**job, "status": "exists"}
    with tarfile.open(tar) as tf:
        load = lambda n: np.load(io.BytesIO(tf.extractfile(n).read()))  # noqa: E731
        state, action = load("state.npy"), load("action.npy")
        phases = json.loads(tf.extractfile("phases.json").read())

    global _CELL
    from rc.common.types import JointDelta
    from rc.sim.tabletop_env import TabletopCell
    from tools.fastener_pack import register_pack
    if "_CELL" not in globals():
        register_pack(Path("/repo/configs/fastener_tasks_v3"))
        _CELL = TabletopCell(render=False)
    cell = _CELL
    cell.reset(job["task"], job["seed"])
    env = cell.env
    goals = dict(reversed(cell.goals()))      # part -> its first goal seat
    base = np.asarray(env.data.xpos[env.model.body("base_link").id], float)
    names = [p.split(":", 1)[1] if ":" in p else "" for p in phases]
    names = [n if n in env.part_body else "" for n in names]
    upcoming, ahead = [""] * len(names), ""
    for t in range(len(names) - 1, -1, -1):   # a phase without a part (start, redetect) aims at the next one named
        ahead = names[t] or ahead
        upcoming[t] = ahead
    last, rows, drift = "", [], 0.0
    rng = np.random.default_rng(job["seed"])

    def bbox(mask, jitter=3):
        ys, xs = np.nonzero(mask)
        if len(xs) < 4:
            return None
        j = rng.integers(-jitter, jitter + 1, 4)
        return [int(max(0, xs.min() + j[0])), int(max(0, ys.min() + j[1])),
                int(min(639, xs.max() + j[2])), int(min(359, ys.max() + j[3]))]

    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * GRIP_HALF
    for t in range(len(action)):
        q = np.asarray(cell.observe().proprio.joint_pos)
        drift = max(drift, float(np.abs(q - state[t, :6]).max()))
        name = upcoming[t] or last
        last = name
        seat = goals.get(name, "")
        masks = cell.masks()
        ee = base + state[t, 13:16]
        row = {"target": name, "seat": seat}
        for cam in CAMS:
            uv, ok = cell.project(cam, ee + corners)
            grip = None
            if ok.all():
                lo, hi = uv.min(0), uv.max(0)
                grip = [float(max(0, lo[0])), float(max(0, lo[1])), float(min(639, hi[0])), float(min(359, hi[1]))]
                grip = grip if grip[2] - grip[0] > 4 and grip[3] - grip[1] > 4 else None
            poly = None
            if seat in env.seats:
                puv, pok = cell.project(cam, cell._seat_outline(env.seats[seat]))
                poly = np.round(puv).astype(int).tolist() if pok.all() else None
            elif seat in env.part_body:
                b = bbox(masks[cam][seat], 0)
                poly = [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]] if b else None
            row[cam] = {"target": bbox(masks[cam][name]) if name else None, "grip": grip, "dest": poly}
        rows.append(row)
        cell.step(JointDelta([float(v) for v in action[t, :6]], float(action[t, 6])))
    if drift > 0.01:
        return {**job, "status": "drift", "drift": round(drift, 4)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"drift": drift, "frames": rows}))
    vol.commit()
    return {**job, "status": "ok", "drift": round(drift, 5), "frames": len(rows),
            "with_target": sum(any(r[c]["target"] for c in CAMS) for r in rows)}


@app.cls(image=gpu_image, gpu="L40S", cpu=8, memory=32768, timeout=3600, volumes={"/vol": vol}, max_containers=int(os.environ.get("RC_PAINT_GPUS", "5")),
         scaledown_window=60, retries=1)  # noqa: E501
class Painter:
    @modal.enter()
    def load(self):
        import torch
        from transformers import Sam3TrackerModel, Sam3TrackerProcessor
        self.torch = torch
        self.proc = Sam3TrackerProcessor.from_pretrained("/vol/weights/sam3")
        self.model = Sam3TrackerModel.from_pretrained("/vol/weights/sam3", dtype=torch.float16).to("cuda").eval()

    @modal.method()
    def paint(self, job: dict) -> dict:
        from concurrent.futures import ThreadPoolExecutor

        import cv2
        import numpy as np
        from PIL import Image

        from rc.common.types import Grounding
        from rc.perception.config import merge_cfg
        from rc.perception.paint import paint_one

        torch = self.torch
        vol.reload()
        rel = f"{job['task']}/{job['seed']}"
        src = Path("/vol") / job["root"] / "episodes" / f"{rel}.tar"
        dst = Path("/vol") / f"{job['root']}_painted" / "episodes" / f"{rel}.tar"
        if dst.exists():
            return {**job, "status": "exists"}
        rows = json.loads((Path("/vol") / job["root"] / "boxes" / f"{rel}.json").read_text())["frames"]
        t0, cfg = time.time(), merge_cfg(None)
        with tarfile.open(src) as tf:
            members = {m.name: tf.extractfile(m).read() for m in tf.getmembers() if m.isfile()}
        keys = [(t, c) for t in range(len(rows)) for c in CAMS]
        pool = ThreadPoolExecutor(8)
        decode = lambda k: np.asarray(Image.open(io.BytesIO(members[f"images/{k[1]}/{k[0]:04d}.jpg"])).convert("RGB"))  # noqa: E731
        found = 0
        for i in range(0, len(keys), job.get("batch", 16)):
            batch = keys[i:i + job.get("batch", 16)]
            imgs = list(pool.map(decode, batch))
            prompts = [[rows[t][c]["target"] or [0, 0, 8, 8], rows[t][c]["grip"] or [0, 0, 8, 8]] for t, c in batch]
            inp = self.proc(images=imgs, input_boxes=prompts, return_tensors="pt")
            with torch.inference_mode():
                o = self.model(pixel_values=inp["pixel_values"].to("cuda", torch.float16),
                               input_boxes=inp["input_boxes"].to("cuda", torch.float16), multimask_output=False)
            masks = self.proc.post_process_masks(o.pred_masks.float().cpu(), inp["original_sizes"])

            def finish(item):
                (t, c), img, m = item
                p = rows[t][c]
                m = np.asarray(m, bool)[:, 0]
                empty = np.zeros(img.shape[:2], bool)
                dest = np.zeros(img.shape[:2], np.uint8)
                if p["dest"]:
                    cv2.fillPoly(dest, [np.asarray(p["dest"], np.int32)], 1)
                tgt = m[0] if p["target"] else empty
                g = Grounding(target={c: tgt}, destination={c: dest.astype(bool)},
                              robot={c: m[1] if p["grip"] else empty}, source="sam3_box")
                buf = io.BytesIO()
                Image.fromarray(paint_one(img, g, c, cfg)).save(buf, format="JPEG", quality=88)
                return f"images/{c}/{t:04d}.jpg", buf.getvalue(), bool(tgt.any())

            for name, data, hit in pool.map(finish, zip(batch, imgs, masks)):
                members[name] = data
                found += hit
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path("/tmp") / f"{job['seed']}.tar"
        with tarfile.open(tmp, "w") as tf:
            for name, data in members.items():
                ti = tarfile.TarInfo(name)
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
        import shutil
        shutil.copyfile(tmp, dst)
        tmp.unlink()
        vol.commit()
        s = time.time() - t0
        return {**job, "status": "ok", "images": len(keys), "target_masks": found, "s": round(s, 1),
                "img_per_s": round(len(keys) / s, 1)}


@app.local_entrypoint()
def main(root: str = "teacher/fastener_corpus_v2_sub8", limit: int = 0):
    prefix = f"{root.strip('/')}/episodes/"
    rels = sorted((e.path.split("episodes/", 1)[1] for e in vol.listdir(prefix, recursive=True) if e.path.endswith(".tar")),
                  key=lambda r: (int(Path(r).stem) % 997, r))
    if limit:
        rels = rels[:limit]
    jobs = [{"root": root.strip("/"), "task": r.split("/")[0], "seed": int(Path(r).stem)} for r in rels]
    print(f"[paint] {len(jobs)} episodes under {root}", flush=True)
    ready, bad, t0 = [], [], time.time()

    for r in boxes.map(jobs, order_outputs=False, return_exceptions=True):      # stage 1: all prompts (CPU)
        if isinstance(r, Exception) or r["status"] not in ("ok", "exists"):
            bad.append(str(r)[:300])
            print(f"[paint] boxes failed: {str(r)[:300]}", flush=True)
            continue
        ready.append({"root": r["root"], "task": r["task"], "seed": r["seed"]})
        if len(ready) % 100 == 0 or limit:
            print(f"[paint] boxes {len(ready)}/{len(jobs)} drift={r.get('drift', '')} target_frames={r.get('with_target', '')}/{r.get('frames', '')}", flush=True)
    print(f"[paint] prompts ready for {len(ready)} episodes in {time.time() - t0:.0f} s; painting", flush=True)
    n = 0
    for r in Painter().paint.map(ready, order_outputs=False, return_exceptions=True):   # stage 2: SAM 3 (GPU)
        if isinstance(r, Exception):
            bad.append(str(r)[:300])
            print(f"[paint] paint failed: {str(r)[:300]}", flush=True)
            continue
        n += 1
        if n % 25 == 0 or limit:
            print(f"[paint] painted {n}/{len(ready)}: {r}", flush=True)
    print(f"[paint] done: {n}/{len(jobs)} painted, {len(bad)} failed, {time.time() - t0:.0f} s -> {root}_painted/episodes", flush=True)
