"""Convert Alex's perception label shards (fastseat datagen, `labels.jsonl`) to the organiser YOLO-pose schema
used by tools/train_det.py / tools/gen_det_data.py (14 classes, 6 keypoints, `perception/classes.json`).

Input: one or more label roots. A root is any folder with `labels.jsonl` + `images/` (one shard, e.g.
`pose_ne3/shards/00042`), or a dataset folder with `shards/*/labels.jsonl` (all shards are used). Download them
from the PRIVATE `alex-data-*` releases (docs/DATA_ALEX.md).

Our rows already carry per-instance 3D poses (MuJoCo body `pos` + `quat` wxyz), world keypoints (`kpts_world`) and
the rendered camera (K, OpenCV world->camera 4x4), so the organiser keypoints are re-projected EXACTLY:
  bolt    0 shank_axis_centre = (under_head + tip) / 2     (= body (-0.5*head_height, 0, 0))
          1 head_top_centre   = 2*head - under_head        (our `head` is the head mid-height)
          2 tip_centre        = tip
  nut     0 centre, 1 centre + 0.5*AF*body_x, 2 centre + 0.5*AF*body_y    (AF = 2*|flat - centre|)
  washer  0 centre, 1 centre + 0.5*OD*body_x, 2 centre + 0.5*OD*body_y    (OD = 2*|rim - centre|)
  fixture 0..5 = seat:bore_m16, bore_m24, bore_m30, hex_m24, hex_m30, hex_m36 (same points as ours, by name)
Pixel convention is the same as rc/sim/tabletop_env.py project() (principal point W/2, H/2; v down).
Boxes = our `bbox_visible` (from the segmentation render, same as the team generator's mask boxes).

Visibility differs slightly from tools/gen_det_data.py (no masks are stored): 0 = behind the camera or outside the
image; 2 = inside the instance's visible box AND (for points we label too) our own depth-tested flag says visible;
1 otherwise. Instances with fewer than --min-px visible pixels are dropped (team default 40).

    python tools/alex_labels_to_yolo.py --src $RC_STORE/alex/pose_ne3 --out $RC_STORE/det/alex_ne3 \
        [--classes $RC_STORE/weights/w3joe_perception/perception/classes.json] [--copy] [--views left,right,wrist]
    python tools/train_det.py --data $RC_STORE/det/alex_ne3 --epochs 5 --out $RC_STORE/weights/det_alex_ne3

`--schema ours` keeps our native 14-keypoint labels instead (kpt_shape [14, 3], same class ids), for heads that
want the extra keypoints (bolt head_flat, nut flat/corner, washer rim, block/tray corners).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np

NAMES = ["bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30",
         "nut_m36", "washer_m12", "washer_m16", "washer_m20", "washer_m33", "fixture"]
SEATS = ["bore_m16", "bore_m24", "bore_m30", "hex_m24", "hex_m30", "hex_m36"]
K_ORG = 6


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = w * w + x * x + y * y + z * z
    s = 2.0 / n if n > 0 else 0.0
    return np.array([[1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
                     [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
                     [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)]])


def project(cam: dict, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World (N,3) -> pixels (N,2), in-front flag. OpenCV camera: x right, y down, z forward."""
    T = np.asarray(cam["T_cam_world_opencv"], float)
    K = np.asarray(cam["K"], float)
    pc = pts @ T[:3, :3].T + T[:3, 3]
    z = pc[:, 2]
    uv = (pc @ K.T)[:, :2] / np.maximum(z, 1e-9)[:, None]
    return uv, z > 1e-3


def org_world_kpts(ins: dict) -> np.ndarray | None:
    kind = ins.get("kind") or ins["class"].split("_")[0]
    kw = np.asarray(ins.get("kpts_world") or [], float)
    if kind == "fixture":
        sid = list(ins.get("seat_ids") or SEATS)
        if len(kw) < len(sid) or not all(s in sid for s in SEATS):
            return None
        return np.array([kw[sid.index(s)] for s in SEATS])
    if len(kw) < 3:
        return None
    if kind == "bolt":  # ours: head (mid-height), under_head, tip, centre, head_flat
        head, under, tip = kw[0], kw[1], kw[2]
        return np.array([(under + tip) / 2, 2 * head - under, tip])
    R = quat_to_mat(ins["quat"])
    c = np.asarray(ins["pos"], float)
    if kind == "nut":  # ours: centre, top, flat, corner
        r = float(np.linalg.norm(kw[2] - kw[0]))
    elif kind == "washer":  # ours: centre, top, rim, rim90
        r = float(np.linalg.norm(kw[2] - kw[0]))
    else:
        return None
    return np.array([c, c + R[:, 0] * r, c + R[:, 1] * r])


def our_vis_near(ins: dict, uv: np.ndarray, tol: float = 2.0) -> list[int | None]:
    """Our own depth-tested visibility flag for the same pixel (when one of our keypoints is within tol px)."""
    ours = ins.get("keypoints") or []
    out = []
    for p in uv:
        best, bd = None, tol
        for k in ours:
            d = float(np.hypot(k[0] - p[0], k[1] - p[1]))
            if d <= bd:
                best, bd = int(k[2]), d
        out.append(best)
    return out


def line_org(ins: dict, cam: dict, cid: int) -> str | None:
    W, H = cam["width"], cam["height"]
    box = ins.get("bbox_visible")
    kw = org_world_kpts(ins)
    if box is None or kw is None:
        return None
    x0, y0, x1, y1 = max(box[0], 0.0), max(box[1], 0.0), min(box[2], W), min(box[3], H)
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    uv, front = project(cam, kw)
    near = our_vis_near(ins, uv)
    vals = [str(cid), f"{(x0 + x1) / 2 / W:.6f}", f"{(y0 + y1) / 2 / H:.6f}", f"{(x1 - x0) / W:.6f}",
            f"{(y1 - y0) / H:.6f}"]
    for (u, v), f, nv in zip(uv, front, near):
        if not f or not (0 <= u < W and 0 <= v < H):
            vals += ["0", "0", "0"]
            continue
        inside = x0 - 2 <= u <= x1 + 2 and y0 - 2 <= v <= y1 + 2
        vis = 2 if inside and nv in (None, 2) else 1
        vals += [f"{u / W:.6f}", f"{v / H:.6f}", str(vis)]
    vals += ["0", "0", "0"] * (K_ORG - len(kw))
    return " ".join(vals)


def line_ours(ins: dict, cam: dict, cid: int, kmax: int = 14) -> str | None:
    W, H = cam["width"], cam["height"]
    box = ins.get("bbox_visible") or ins.get("bbox_amodal")
    if box is None:
        return None
    x0, y0, x1, y1 = max(box[0], 0.0), max(box[1], 0.0), min(box[2], W), min(box[3], H)
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    vals = [str(cid), f"{(x0 + x1) / 2 / W:.6f}", f"{(y0 + y1) / 2 / H:.6f}", f"{(x1 - x0) / W:.6f}",
            f"{(y1 - y0) / H:.6f}"]
    kps = ins.get("keypoints") or []
    for k in range(kmax):
        if k < len(kps) and kps[k][2] > 0:
            vals += [f"{min(max(kps[k][0] / W, 0), 1):.6f}", f"{min(max(kps[k][1] / H, 0), 1):.6f}", str(int(kps[k][2]))]
        else:
            vals += ["0", "0", "0"]
    return " ".join(vals)


def roots(src: list[str]) -> list[Path]:
    out = []
    for s in src:
        p = Path(s)
        if (p / "labels.jsonl").exists() and (p / "images").exists():
            out.append(p)
        else:
            out += sorted(q.parent for q in p.glob("shards/*/labels.jsonl"))
            out += sorted(q.parent for q in p.glob("*/labels.jsonl") if (q.parent / "images").exists())
    seen, uniq = set(), []
    for r in out:
        if r.resolve() not in seen:
            seen.add(r.resolve())
            uniq.append(r)
    return uniq


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", nargs="+", required=True, help="label roots (shard dirs or dataset dirs)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--schema", choices=["organiser", "ours"], default="organiser")
    ap.add_argument("--classes", default="", help="organiser classes.json to copy into the output (recommended)")
    ap.add_argument("--views", default="", help="comma list of views to keep (left,right,wrist,...); default all")
    ap.add_argument("--skip-goal", action="store_true", help="drop goal-scene renders (view goalv3_*)")
    ap.add_argument("--plain-only", action="store_true",
                    help="drop frames rendered with randomised FLUX textures (row textures.applied)")
    ap.add_argument("--min-px", type=int, default=40, help="min visible pixels per instance")
    ap.add_argument("--copy", action="store_true", help="copy images instead of symlinking")
    ap.add_argument("--max-images", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.out)
    for s in ("train", "val"):
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)
    views = set(v for v in a.views.split(",") if v)
    rs = roots(a.src)
    if not rs:
        raise SystemExit(f"no label roots under {a.src}")
    n_img = n_ins = 0
    per_class: dict[str, int] = {}
    for r in rs:
        with open(r / "labels.jsonl") as f:
            for ln in f:
                row = json.loads(ln)
                if views and row.get("view") not in views:
                    continue
                if a.skip_goal and row.get("goal_scene"):
                    continue
                if a.plain_only and (row.get("textures") or {}).get("applied"):
                    continue
                img = r / row["image"]
                if not img.exists():
                    continue
                split = "val" if row.get("split") == "val" else "train"
                lines = []
                for ins in row.get("instances", []):
                    cls = ins.get("class")
                    if cls not in NAMES or (ins.get("visible_px") or 0) < a.min_px:
                        continue
                    cid = NAMES.index(cls)
                    ln_ = line_org(ins, row["camera"], cid) if a.schema == "organiser" else line_ours(ins, row["camera"], cid)
                    if ln_:
                        lines.append(ln_)
                        per_class[cls] = per_class.get(cls, 0) + 1
                fid = f"{r.name}_{row['frame_id']}" if len(rs) > 1 else row["frame_id"]
                dst = out / "images" / split / f"{fid}.jpg"
                if not dst.exists():
                    if a.copy:
                        shutil.copy2(img, dst)
                    else:
                        os.symlink(img.resolve(), dst)
                (out / "labels" / split / f"{fid}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                n_img += 1
                n_ins += len(lines)
                if a.max_images and n_img >= a.max_images:
                    break
        if a.max_images and n_img >= a.max_images:
            break
    k = K_ORG if a.schema == "organiser" else 14
    flip = f"flip_idx: [{', '.join(str(i) for i in range(k))}]\n"
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nkpt_shape: [{k}, 3]\n"
                                   + flip + "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    if a.classes:
        shutil.copy2(a.classes, out / "classes.json")
    elif a.schema == "ours":
        src_cls = rs[0] / "classes.json"
        if src_cls.exists():
            shutil.copy2(src_cls, out / "classes.json")
    else:
        (out / "classes.json").write_text(json.dumps({
            "names": NAMES, "name_to_id": {n: i for i, n in enumerate(NAMES)},
            "id_to_name": {str(i): n for i, n in enumerate(NAMES)}, "kpt_shape": [K_ORG, 3],
            "flip_idx": list(range(K_ORG)),
            "keypoints": {"bolt": ["shank_axis_centre", "head_top_centre", "tip_centre", None, None, None],
                          "nut": ["centre", "local_x", "local_y", None, None, None],
                          "washer": ["centre", "local_x", "local_y", None, None, None], "fixture": SEATS},
            "note": "built by tools/alex_labels_to_yolo.py; prefer --classes <organiser classes.json>"}, indent=2))
    info = {"roots": len(rs), "images": n_img, "instances": n_ins, "per_class": per_class, "schema": a.schema}
    (out / "convert_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
