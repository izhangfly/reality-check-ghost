"""KitNet v1 data from Alex's label sets pose_ne3 / pose_ne1 (docs/DATA_ALEX.md): metric-rectified wrist crops.

Every wrist frame of a shard (labels.jsonl: K, OpenCV T_cam_world, instances with kit, 3D pose, in-hand / decoy /
clutter flags) gives one rectified crop per visible table or seated part and one "no part centred" crop, exactly as
tools/kitnet_gen.py does on the event engine (same rc/perception/kitnet.rectify, same STORE size). The wrist in these
sets is the unclocked 8eda78f mount: on the metric grid that is only an in-plane rotation, which training randomises.

Runs where the sets live (Modal volume fastseat-data, workspace hello-64176), one container per shard:
    modal run tools/kitnet_alex.py --sets pose_ne3,pose_ne1 --out kitnet_v1
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def frame_crops(row: dict, img: np.ndarray, rng: random.Random, KN) -> list[tuple[dict, bytes]]:
    import cv2
    cam = row["camera"]
    project, cpos = KN.pinhole(cam["K"], cam["T_cam_world_opencv"])
    h, w = img.shape[:2]
    seats = []
    for ins in row["instances"]:
        if ins.get("class") == "fixture" and ins.get("kpts_world"):
            seats = [np.asarray(p[:2], float) for p in ins["kpts_world"][:6]]
    truth = []
    for ins in row["instances"]:
        k = ins.get("class")
        if k not in KN.KITS or ins.get("in_hand") or ins.get("pos") is None:
            continue
        pos = np.asarray(ins["pos"], float)
        if pos[2] < -0.05:
            continue
        R = KN.quat_wxyz_to_mat(ins["quat"])
        seated = pos[2] > 0.03 and any(np.linalg.norm(pos[:2] - s) < 0.03 for s in seats)
        truth.append((ins, k, pos, R, KN.BLOCK_TOP_Z if seated else 0.0, seated))
    out = []
    centres = [KN.plane_centre(cpos, p, z)[:2] for _, _, p, _, z, _ in truth]
    for i, (ins, k, pos, R, zpl, seated) in enumerate(truth):
        if int(ins.get("visible_px") or 0) < 20:
            continue
        bv, ba = ins.get("bbox_visible"), ins.get("bbox_amodal")
        area = lambda b: max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) if b else 0.0  # noqa: E731
        vis = min(1.0, area(bv) / area(ba)) if area(ba) > 0 else 0.0     # visible / amodal box (occlusion proxy)
        u, v, d = project(pos[None])
        if not (d[0] > 0.03 and 16 <= u[0] < w - 16 and 16 <= v[0] < h - 16):
            continue
        if not (0.05 < cpos[2] - zpl < 0.60):
            continue
        crop, sc, okf = KN.rectify(img, project, cpos, pos, zpl, size=KN.STORE)
        if okf < 0.45:
            continue
        near = min([float(np.linalg.norm(centres[i] - c)) for j, c in enumerate(centres) if j != i] + [1.0])
        ok, jb = cv2.imencode(".jpg", crop[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 94])
        out.append(({"kit": k, "pose": KN.pose_label(KN.SHAPE[k], R), "seated": bool(seated), "none": False,
                     "sc": [round(float(x), 5) for x in sc], "cam_h": round(float(cpos[2] - zpl), 4),
                     "near_m": round(near, 4), "touch": near < 0.045, "decoy": bool(ins.get("is_decoy")),
                     "clutter": bool(ins.get("is_clutter")), "valid": round(okf, 3), "vis": round(vis, 3),
                     "visible_px": int(ins.get("visible_px") or 0)}, jb.tobytes()))
    if 0.05 < cpos[2] < 0.60:
        for _ in range(20):
            pt = np.array([rng.uniform(0.35, 0.95), rng.uniform(-0.55, 0.40), 0.0])
            u, v, d = project(pt[None])
            if not (d[0] > 0.03 and 40 <= u[0] < w - 40 and 40 <= v[0] < h - 40):
                continue
            if min([float(np.linalg.norm(pt[:2] - c)) for c in centres] + [1.0]) < 0.030:
                continue
            crop, sc, okf = KN.rectify(img, project, cpos, pt, 0.0, size=KN.STORE)
            ok, jb = cv2.imencode(".jpg", crop[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 94])
            out.append(({"kit": "none", "pose": "", "seated": False, "none": True,
                         "sc": [round(float(x), 5) for x in sc], "cam_h": round(float(cpos[2]), 4), "near_m": None,
                         "touch": False, "decoy": False, "clutter": False, "valid": round(okf, 3)}, jb.tobytes()))
            break
    return out


def shard(src_dir: Path, out_dir: Path, tag: str) -> int:
    import cv2
    sys.path.insert(0, "/kn")
    import kitnet as KN  # noqa: E402  (rc/perception/kitnet.py mounted at /kn)
    rows = [json.loads(line) for line in open(src_dir / "labels.jsonl")]
    rng = random.Random(hash(src_dir.name) & 0xFFFF)
    meta, bufs = [], []
    for r in rows:
        if not str(r.get("view", "")).startswith("wrist") or r.get("goal_scene"):
            continue
        img = cv2.imread(str(src_dir / r["image"]))
        if img is None:
            continue
        for m, b in frame_crops(r, img[:, :, ::-1], rng, KN):
            m.update({"src": tag, "split": r.get("split", "train"), "frame": r["frame_id"], "task": r.get("task"),
                      "seed": r.get("seed"), "profile": r.get("profile")})
            meta.append(m)
            bufs.append(b)
    if meta:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez(out_dir / f"{src_dir.name}.npz", jpeg=np.frombuffer(b"".join(bufs), np.uint8),
                 offsets=np.cumsum([0] + [len(b) for b in bufs]).astype(np.int64))
        with open(out_dir / f"{src_dir.name}.jsonl", "w") as f:
            for m in meta:
                f.write(json.dumps(m) + "\n")
    return len(meta)


try:
    import modal
except ImportError:
    modal = None

if modal is not None:
    image = (modal.Image.debian_slim(python_version="3.12").apt_install("libglib2.0-0")
             .pip_install("numpy==2.5.5", "opencv-python-headless==5.1.0.95")
             .add_local_file(str(ROOT / "rc" / "perception" / "kitnet.py"), "/kn/kitnet.py"))
    vol = modal.Volume.from_name(os.environ.get("KN_SRC_VOLUME", "fastseat-data"))
    app = modal.App(os.environ.get("KN_APP", "alex-kitnet-alex"), image=image)

    @app.function(cpu=1.0, memory=2048, timeout=1800, max_containers=120, volumes={"/data": vol})
    def one(args: tuple) -> dict:
        set_name, sh, out = args
        n = shard(Path("/data/datasets") / set_name / "shards" / sh, Path("/data") / out / set_name.replace("pose_", ""),
                  set_name.replace("pose_", ""))
        vol.commit()
        return {"set": set_name, "shard": sh, "crops": n}

    @app.function(cpu=1.0, memory=1024, timeout=600, volumes={"/data": vol})
    def list_shards(set_name: str) -> list:
        return sorted(p.name for p in (Path("/data/datasets") / set_name / "shards").iterdir() if p.is_dir())

    @app.local_entrypoint()
    def main(sets: str = "pose_ne3,pose_ne1", out: str = "kitnet_v1", limit: int = 0):
        jobs = []
        for s in sets.split(","):
            shs = list_shards.remote(s)
            jobs += [(s, sh, out) for sh in (shs[:limit] if limit else shs)]
        print(f"[kitnet-alex] {len(jobs)} shards", flush=True)
        n = 0
        for r in one.map(jobs, order_outputs=False, return_exceptions=True):
            if isinstance(r, Exception):
                print("[kitnet-alex] error", repr(r)[:300], flush=True)
                continue
            n += r["crops"]
            print(f"[kitnet-alex] {r['set']} {r['shard']} {r['crops']} (total {n})", flush=True)
        print(json.dumps({"crops": n, "shards": len(jobs)}))
