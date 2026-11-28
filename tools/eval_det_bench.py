"""Frozen detector benchmark det_bench_v1: per-class / per-state / per-view tables and the hard-state pass bar.

The benchmark is read-only (never train on it): shards under <volume>:/team-det/data/det_bench_v1/shards/*.tar
(images|labels|meta/val/<stem>.*; tools/gen_det_hardpose.py::bench, tools/gen_det_states.py --bench). Frames without a meta
file still count in the class / view tables (state "?").

Per model (weights <volume>:/team-det/weights/<name>/perception/detector.pt):
  * ultralytics val at the model's OWN imgsz (its checkpoint train args; the sweep's evaluate used 640 for all);
  * predictions as the runtime detector makes them (vlm_local/classical/detector.py: conf 0.20, iou 0.55, the
    model's own imgsz), matched per true object (>= 150 mask px) to the best-IoU detection (IoU >= 0.5);
  * recall, class accuracy of found objects, size-confusion matrices per kind, kp0 pixel error (counted whenever
    the label marks kp0 in frame, vis >= 1, not only vis 2), r_ratio = predicted / true |kp1 - kp0| (the size cue);
  * leaning-read-as-standing: a found leaning bolt whose predicted head/tip keypoints lie closer to the projection
    of the same bolt standing upright on its head (meta kp_standing) than to its true pose;
  * the pass bar (B4) and per-class regressions against a baseline model (default det_real_v3).

    RC_DET_VOLUME=alex-det MODAL_PROFILE=jellyfishbound modal run tools/eval_det_bench.py \
        --models det_real_v3,det_alex_v2 --out bench.json
    python tools/eval_det_bench.py report bench.json [--baseline det_real_v3]
"""
from __future__ import annotations

import json
import math
import os
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

NAMES = ["bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30",
         "nut_m36", "washer_m12", "washer_m16", "washer_m20", "washer_m33", "fixture"]
MIN_PX = 150
CONF, IOU_NMS, IOU_MATCH = 0.20, 0.55, 0.5
BAR = {   # metric: (op, threshold, atlas / B4 reference)
    "edge_step0_miss": ("<=", 0.07, "atlas 14-17%"),
    "edge_size_confusion": ("<=", 0.10, "17-24% (M30)"),
    "standing_m30_corner_miss": ("<=", 0.05, "10/12"),
    "leaning_read_as_standing": ("<=", 0.25, "78% (pipeline pose class)"),
    "nut_m30_as_m36": ("<=", 0.03, "7.7%"),
    "washer_m20_acc": (">=", 0.85, "0.64"),
}


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def gt_objects(lab_text: str, meta: dict | None, w: int, h: int) -> list[dict]:
    """True objects of one frame from the label rows, with the meta attributes (state, step0, corner...) attached."""
    import numpy as np
    out = []
    mobjs = (meta or {}).get("objects", [])
    row_states = (meta or {}).get("rows")        # tools/gen_det_states.py frames: "cls:state" per label row
    ri = -1
    for ln in lab_text.splitlines():
        v = ln.split()
        if len(v) < 5:
            continue
        ri += 1
        c = int(v[0])
        cx, cy, bw, bh = map(float, v[1:5])
        box = ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
        kp = np.array(list(map(float, v[5:])), float).reshape(-1, 3) * np.array([w, h, 1.0]) if len(v) > 5 \
            else np.zeros((6, 3))
        m = next((o for o in mobjs if o["cls"] == NAMES[c] and abs(o["box"][0] - box[0]) < 1.5
                  and abs(o["box"][1] - box[1]) < 1.5), None)
        px = m["px"] if m else bw * w * bh * h * 0.6
        st = m["state"] if m else "?"
        if m is None and row_states and ri < len(row_states):
            st = "b1:" + row_states[ri].split(":", 1)[-1]
        out.append({"cid": c, "cls": NAMES[c], "box": box, "kp": kp, "px": px,
                    "state": st, "corner": bool(m and m.get("corner_region")),
                    "set": m.get("set") if m else None, "trunc": bool(m and m.get("trunc")),
                    "kp_standing": m.get("kp_standing") if m else None})
    return out


def score_frame(stem: str, gts: list[dict], res, meta: dict | None) -> list[dict]:
    import numpy as np
    bx = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
    cl = res.boxes.cls.cpu().numpy().astype(int) if res.boxes is not None else np.zeros(0, int)
    kp = res.keypoints.xy.cpu().numpy() if res.keypoints is not None else np.zeros((0, 6, 2))
    view = (meta or {}).get("view") or ("wrist" if "_wrist" in stem else "left" if "_left" in stem
                                        else "right" if "_right" in stem else "?")
    step0 = bool((meta or {}).get("step0", True))
    deg = stem.endswith(("_d", "_a"))
    rows = []
    for g in gts:
        if g["px"] < MIN_PX:
            continue
        rec = {"cls": g["cls"], "state": g["state"], "view": view, "step0": step0, "corner": g["corner"],
               "set": g["set"] is not None, "trunc": g["trunc"], "deg": deg,
               "profile": (meta or {}).get("profile", "?"), "recipe": (meta or {}).get("recipe", "?"),
               "wrist_h": (meta or {}).get("wrist_h")}
        ious = [_iou(g["box"], tuple(b)) for b in bx]
        j = int(np.argmax(ious)) if ious else -1
        if j < 0 or ious[j] < IOU_MATCH:
            rec["found"] = 0
            rows.append(rec)
            continue
        rec["found"] = 1
        rec["pred"] = NAMES[cl[j]] if cl[j] < len(NAMES) else str(cl[j])
        k = g["kp"]
        if g["cls"] != "fixture" and k[0, 2] >= 1:
            rec["k0"] = float(np.hypot(*(kp[j, 0] - k[0, :2])))
        if g["cls"] != "fixture" and k[0, 2] >= 1 and k[1, 2] >= 1:
            rt = float(np.hypot(*(k[1, :2] - k[0, :2])))
            rp = float(np.hypot(*(kp[j, 1] - kp[j, 0])))
            if rt > 2:
                rec["r_ratio"] = rp / rt
        if g["state"] == "leaning" and g["kp_standing"] and k[1, 2] >= 1 and k[2, 2] >= 1:
            alt = np.asarray(g["kp_standing"], float)
            d_true = float(np.hypot(*(kp[j, 1] - k[1, :2])) + np.hypot(*(kp[j, 2] - k[2, :2])))
            d_alt = float(np.hypot(*(kp[j, 1] - alt[1])) + np.hypot(*(kp[j, 2] - alt[2])))
            rec["read_standing"] = int(d_alt < d_true)
        rows.append(rec)
    return rows


def _rate(xs, f) -> tuple[float, int]:
    xs = list(xs)
    return (sum(f(x) for x in xs) / len(xs), len(xs)) if xs else (float("nan"), 0)


def pass_bar(rows: list[dict]) -> dict:
    edge = [r for r in rows if r["state"].startswith("on_edge")]
    out = {
        "edge_step0_miss": _rate((r for r in edge if r["step0"] and r["view"] in ("left", "right")),
                                 lambda r: not r["found"]),
        "edge_size_confusion": _rate((r for r in edge if r["found"]), lambda r: r["pred"] != r["cls"]),
        "standing_m30_corner_miss": _rate((r for r in rows if r["state"] == "standing" and r["cls"] == "bolt_m30x100"
                                           and r["corner"] and r["step0"] and r["view"] in ("left", "right")),
                                          lambda r: not r["found"]),
        "leaning_read_as_standing": _rate((r for r in rows if "read_standing" in r), lambda r: r["read_standing"]),
        "nut_m30_as_m36": _rate((r for r in rows if r["cls"] == "nut_m30" and r["found"]),
                                lambda r: r["pred"] == "nut_m36"),
        "washer_m20_acc": _rate((r for r in rows if r["cls"] == "washer_m20" and r["found"]),
                                lambda r: r["pred"] == "washer_m20"),
    }
    return {k: {"value": v, "n": n} for k, (v, n) in out.items()}


def class_ok(rows: list[dict]) -> dict:
    """Per class: found-and-correct rate (recall x class accuracy), the regression metric."""
    g = defaultdict(list)
    for r in rows:
        g[r["cls"]].append(r)
    return {c: _rate(xs, lambda r: r["found"] and r.get("pred") == r["cls"]) for c, xs in g.items()}


def _med(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else float("nan")


def report(res: dict, baseline: str = "det_real_v3") -> str:
    lines = []
    base_ok = class_ok(res[baseline]["rows"]) if baseline in res else {}
    for m, r in res.items():
        rows = r["rows"]
        v = r.get("val", {})
        lines.append(f"\n## {m} (imgsz {r.get('imgsz')}): box mAP50-95 {v.get('metrics/mAP50-95(B)', float('nan')):.3f}"
                     f" pose mAP50-95 {v.get('metrics/mAP50-95(P)', float('nan')):.3f}  objects {len(rows)}"
                     f" frames {r.get('frames')}")
        lines.append("pass bar:")
        pb = pass_bar(rows)
        allok = True
        for k, (op, thr, ref) in BAR.items():
            val, n = pb[k]["value"], pb[k]["n"]
            ok = (val <= thr if op == "<=" else val >= thr) if n else False
            allok &= ok
            lines.append(f"  {k:28s} {val:6.3f} (n={n:4d})  bar {op} {thr:.2f}  [{ref}]  {'PASS' if ok else 'FAIL'}")
        co = class_ok(rows)
        reg = []
        if base_ok and m != baseline:
            for c, (val, n) in sorted(co.items()):
                b = base_ok.get(c, (float("nan"), 0))[0]
                if n and val < b - 0.02:
                    reg.append(f"{c} {b:.3f}->{val:.3f}")
            allok &= not reg
            lines.append(f"  class regressions > 0.02 vs {baseline}: {', '.join(reg) or 'none'}")
        lines.append(f"  OVERALL {'PASS' if allok else 'FAIL'}")
        lines.append(f"{'class':14s} {'state':16s} {'view':6s} {'n':>5s} {'recall':>7s} {'cls_ok':>7s} {'k0_med':>7s}"
                     f" {'r_ratio':>7s}")
        g = defaultdict(list)
        for x in rows:
            g[(x["cls"], x["state"], "wrist" if x["view"] == "wrist" else "side")].append(x)
        for k, xs in sorted(g.items()):
            f = [x for x in xs if x["found"]]
            lines.append(f"{k[0]:14s} {k[1]:16s} {k[2]:6s} {len(xs):5d} {len(f) / len(xs):7.3f} "
                         f"{sum(x['pred'] == x['cls'] for x in f) / max(len(f), 1):7.3f} "
                         f"{_med([x['k0'] for x in f if 'k0' in x]):7.1f} "
                         f"{_med([x['r_ratio'] for x in f if 'r_ratio' in x]):7.2f}")
        for kind in ("bolt", "nut", "washer"):
            conf = Counter((x["cls"], x["pred"]) for x in rows if x["found"] and x["cls"].startswith(kind))
            cls = [c for c in NAMES if c.startswith(kind)]
            lines.append(f"  size confusion {kind} (rows true, cols pred; other = another kind)")
            lines.append("    " + "".join(f"{c.split('_', 1)[1][:7]:>8s}" for c in cls) + "   other")
            for t in cls:
                tot = sum(v for (a, _), v in conf.items() if a == t)
                if tot:
                    oth = sum(v for (a, b), v in conf.items() if a == t and not b.startswith(kind))
                    lines.append(f"    " + "".join(f"{conf[(t, c)] / tot:8.2f}" for c in cls)
                                 + f"{oth / tot:8.2f}  {t} n={tot}")
        by = defaultdict(list)
        for x in rows:
            by[("deg" if x["deg"] else "clean", x["profile"])].append(x)
        lines.append("  slices (recall / cls acc): " + "; ".join(
            f"{a}/{b} {_rate(xs, lambda r: r['found'])[0]:.3f}/"
            f"{_rate([x for x in xs if x['found']], lambda r: r['pred'] == r['cls'])[0]:.3f} n={len(xs)}"
            for (a, b), xs in sorted(by.items())))
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------- Modal

try:
    import modal
except ImportError:
    modal = None

if modal is not None:
    VOL = modal.Volume.from_name(os.environ.get("RC_DET_VOLUME", "alex-det"), create_if_missing=True)
    BASE = "/vol/team-det"
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("libgl1", "libglib2.0-0", "libgomp1")
        .pip_install("torch==2.15.0", "torchvision==0.29.2")
        .pip_install("numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0", "pyyaml==6.0.4",
                     "ultralytics==8.4.216", "pandas")
        .env({"YOLO_OFFLINE": "1"})
        .add_local_file(__file__, "/root/eval_det_bench.py")
    )
    app = modal.App(os.environ.get("RC_APP_NAME", "alex-det-bench-eval"))

    @app.function(image=image, gpu=[g for g in os.environ.get("RC_MODAL_GPU", "L40S,A10G,L4,A100").split(",") if g != "cpu"] or None, cpu=8.0, memory=32768, timeout=3600,
                  volumes={"/vol": VOL})
    def eval_remote(bench: str, models: list[str]) -> dict:
        import json as _json
        import numpy as np
        from ultralytics import YOLO
        sys.path.insert(0, "/root")
        from eval_det_bench import gt_objects, score_frame
        import torch
        DEVICE = 0 if torch.cuda.is_available() else "cpu"
        data = Path("/tmp/bench")
        for sh in sorted(Path(f"{BASE}/data/{bench}/shards").glob("*.tar")):
            with tarfile.open(sh) as t:
                t.extractall(data, filter="data")
        b1 = {}                                       # gen_det_states.py per-frame state lines
        for sl in sorted(Path(f"{BASE}/data/{bench}/states").glob("*.jsonl")):
            for ln in sl.read_text().splitlines():
                if ln.strip():
                    x = _json.loads(ln)
                    b1[x["stem"]] = {"view": x.get("cam"), "step0": x.get("k", 0) == 0, "profile": x.get("profile"),
                                     "recipe": "b1:" + str(x.get("family") or x.get("mode")), "rows": x.get("rows")}
        imgs = sorted((data / "images" / "val").glob("*.jpg"))
        (data / "data.yaml").write_text(f"path: {data}\ntrain: images/val\nval: images/val\nkpt_shape: [6, 3]\n"
                                        "flip_idx: [0, 1, 2, 3, 4, 5]\nnames:\n"
                                        + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
        out = {}
        for mname in models:
            w = f"{BASE}/weights/{mname}/perception/detector.pt"
            model = YOLO(w, task="pose")
            imgsz = int((model.overrides or {}).get("imgsz") or 640)
            val = model.val(data=str(data / "data.yaml"), split="val", batch=32, imgsz=imgsz, device=DEVICE, plots=False,
                            verbose=False)
            rows = []
            for i in range(0, len(imgs), 32):
                batch = imgs[i:i + 32]
                res = model.predict([str(p) for p in batch], device=DEVICE, verbose=False, conf=CONF, iou=IOU_NMS)
                for p, r in zip(batch, res):
                    h, wd = r.orig_shape
                    mp = data / "meta" / "val" / (p.stem + ".json")
                    meta = _json.loads(mp.read_text()) if mp.exists() else b1.get(p.stem)
                    gts = gt_objects((data / "labels" / "val" / (p.stem + ".txt")).read_text(), meta, wd, h)
                    rows += score_frame(p.stem, gts, r, meta)
            out[mname] = {"imgsz": imgsz, "frames": len(imgs),
                          "val": {k: float(v) for k, v in val.results_dict.items()}, "rows": rows}
            print(f"[bench] {mname}: {len(rows)} objects, imgsz {imgsz}", flush=True)
        return out

    @app.local_entrypoint()
    def main(models: str = "det_real_v3", bench: str = "det_bench_v1", out: str = "", baseline: str = "det_real_v3"):
        res = eval_remote.remote(bench, models.split(","))
        if out:
            Path(out).write_text(json.dumps(res))
        print(report(res, baseline))


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] == "report":
    bl = sys.argv[sys.argv.index("--baseline") + 1] if "--baseline" in sys.argv else "det_real_v3"
    print(report(json.loads(Path(sys.argv[2]).read_text()), bl))
