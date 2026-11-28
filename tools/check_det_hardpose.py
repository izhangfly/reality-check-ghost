"""Validate a gen_det_hardpose dataset (shards or an extracted folder): label/meta/image counts and consistency, class and
state counts, view and recipe mix, keypoint sanity, the adjacent-size confusion pairs present per frame, and overlays.

    python tools/check_det_states.py DIR_OR_TAR [...] --overlays OUT_DIR --n-overlays 24 [--json OUT.json]

Checks (FAIL lines and a non-zero exit when one breaks):
  * every image has a label file and a meta file; label rows parse (class 0-13, box in [0, 1], 6 keypoints x 3);
  * each part object in the meta (>= 40 mask px) has exactly one label row of its class whose box matches;
  * a keypoint labelled visible (2) lies inside its box (+4 px);
  * the frame mix: share of on-edge nuts / standing / leaning bolts / side-by-side sets / corner region;
  * confusion pairs: per frame, the adjacent-size pairs both visible (nut_m30+nut_m36, washer_m16+washer_m20, ...).
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

NAMES = ["bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30",
         "nut_m36", "washer_m12", "washer_m16", "washer_m20", "washer_m33", "fixture"]
PAIRS = [("nut_m12", "nut_m16"), ("nut_m16", "nut_m20"), ("nut_m20", "nut_m24"), ("nut_m24", "nut_m30"),
         ("nut_m30", "nut_m36"), ("washer_m12", "washer_m16"), ("washer_m16", "washer_m20"),
         ("washer_m20", "washer_m33"), ("bolt_m16x50", "bolt_m24x70"), ("bolt_m24x70", "bolt_m30x100")]


def frames(paths: list[str]):
    """(stem, split, jpeg bytes, label text, meta dict) for every frame in the shards / folders."""
    for p in paths:
        p = Path(p)
        tars = [p] if p.suffix == ".tar" else sorted(p.rglob("*.tar"))
        for t in tars:
            with tarfile.open(t) as tf:
                mem = {m.name: m for m in tf.getmembers()}
                for name in sorted(mem):
                    if not name.startswith("images/"):
                        continue
                    _, split, fn = name.split("/")
                    stem = fn[:-4]
                    lab = mem.get(f"labels/{split}/{stem}.txt")
                    met = mem.get(f"meta/{split}/{stem}.json")
                    yield (stem, split, tf.extractfile(mem[name]).read(),
                           tf.extractfile(lab).read().decode() if lab else None,
                           json.loads(tf.extractfile(met).read()) if met else None)
        if p.is_dir() and not tars:
            for img in sorted(p.glob("images/*/*.jpg")):
                split, stem = img.parent.name, img.stem
                lab = p / "labels" / split / f"{stem}.txt"
                met = p / "meta" / split / f"{stem}.json"
                yield (stem, split, img.read_bytes(), lab.read_text() if lab.exists() else None,
                       json.loads(met.read_text()) if met.exists() else None)


def parse_rows(text: str) -> list[tuple[int, list[float], list[list[float]]]]:
    rows = []
    for ln in text.splitlines():
        v = ln.split()
        if not v:
            continue
        if len(v) != 5 + 18:
            raise ValueError(f"row has {len(v)} fields")
        c = int(v[0])
        box = list(map(float, v[1:5]))
        kp = [list(map(float, v[5 + 3 * i:8 + 3 * i])) for i in range(6)]
        rows.append((c, box, kp))
    return rows


def overlay(jpg: bytes, rows, meta, out: Path) -> None:
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    for c, (cx, cy, bw, bh), kp in rows:
        x0, y0, x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h), int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        col = (0, 200, 0) if c < 3 else (0, 140, 255) if c < 9 else (255, 120, 0) if c < 13 else (200, 0, 200)
        cv2.rectangle(img, (x0, y0), (x1, y1), col, 1)
        cv2.putText(img, NAMES[c].replace("bolt_", "b").replace("washer_", "w").replace("nut_", "n"),
                    (x0, max(y0 - 2, 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.33, col, 1)
        for i, (u, v, vis) in enumerate(kp):
            if vis > 0:
                cv2.circle(img, (int(u * w), int(v * h)), 2, ((0, 0, 255), (255, 255, 0), (0, 255, 255),
                                                                (255, 255, 255), (128, 255, 128), (255, 0, 255))[i],
                           -1 if vis == 2 else 1)
    if meta:
        states = Counter(o["state"] for o in meta.get("objects", []))
        txt = f"{meta.get('recipe')} {meta.get('view')} h={meta.get('wrist_h')} {meta.get('profile')} " + \
              " ".join(f"{k}:{v}" for k, v in states.items())
        cv2.putText(img, txt, (4, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        for o in meta.get("objects", []):
            if "kp_standing" in o:
                for (u, v) in o["kp_standing"]:
                    cv2.drawMarker(img, (int(u * w / meta["img_hw"][1] * meta["img_hw"][1] / w), int(v)),
                                   (0, 0, 255), cv2.MARKER_TILTED_CROSS, 6, 1)
    cv2.imwrite(str(out), img)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--overlays", default="")
    ap.add_argument("--n-overlays", type=int, default=24)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    fails = Counter()
    cls_n, state_n, view_n, recipe_n, split_n, room_n, prof_n = (Counter() for _ in range(7))
    pair_frames = Counter()
    frames_with_pair = 0
    mix = Counter()
    n = 0
    samples: list = []
    rng = random.Random(0)
    examples = defaultdict(list)
    for stem, split, jpg, lab, meta in frames(a.paths):
        n += 1
        split_n[split] += 1
        if lab is None or meta is None:
            fails["missing label/meta"] += 1
            continue
        try:
            rows = parse_rows(lab)
        except ValueError as exc:
            fails["bad row"] += 1
            examples["bad row"].append(f"{stem}: {exc}")
            continue
        h, w = meta["img_hw"]
        for c, (cx, cy, bw, bh), kp in rows:
            if not (0 <= c <= 13) or not all(0 <= x <= 1.0001 for x in (cx, cy, bw, bh)):
                fails["row range"] += 1
            cls_n[NAMES[c]] += 1
            x0, y0, x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h
            for u, v, vis in kp:
                if vis == 2 and not (x0 - 4 <= u * w <= x1 + 4 and y0 - 4 <= v * h <= y1 + 4):
                    fails["visible kp outside box"] += 1
                    examples["visible kp outside box"].append(stem)
        view_n[meta["view"] + ("@" + str(meta["wrist_h"]) if meta.get("wrist_h") else "")] += 1
        recipe_n[meta["recipe"]] += 1
        room_n[meta.get("room", "")] += 1
        prof_n[meta["profile"]] += 1
        present = set()
        for o in meta["objects"]:
            state_n[f"{o['cls'].split('_')[0]}/{o['state']}"] += 1
            present.add(o["cls"])
            cid = NAMES.index(o["cls"])
            bx = o["box"]
            match = [r for r in rows if r[0] == cid and abs((r[1][0] - r[1][2] / 2) * w - bx[0]) < 1.5
                     and abs((r[1][1] - r[1][3] / 2) * h - bx[1]) < 1.5]
            if len(match) != 1:
                fails["meta object without its label row"] += 1
                examples["meta object without its label row"].append(f"{stem}:{o['name']}")
            mix["on_edge nut"] += o["state"].startswith("on_edge")
            mix["on_edge_corner nut"] += o["state"] == "on_edge_corner"
            mix["standing bolt"] += o["state"] == "standing"
            mix["leaning bolt"] += o["state"] == "leaning"
            mix["standing bolt in corner region"] += o["state"] == "standing" and o["corner_region"]
            mix["truncated"] += o["trunc"]
            mix["in side-by-side set"] += o.get("set") is not None
            mix["standing that fell"] += bool(o.get("fell"))
        fp = [f"{x}+{y}" for x, y in PAIRS if x in present and y in present]
        for p in fp:
            pair_frames[p] += 1
        frames_with_pair += bool(fp)
        if a.overlays and (len(samples) < a.n_overlays or rng.random() < a.n_overlays / max(n, 1)):
            item = (stem, jpg, rows, meta)
            if len(samples) < a.n_overlays:
                samples.append(item)
            else:
                samples[rng.randrange(a.n_overlays)] = item
    if a.overlays:
        out = Path(a.overlays)
        out.mkdir(parents=True, exist_ok=True)
        for stem, jpg, rows, meta in samples:
            overlay(jpg, rows, meta, out / f"{stem}.jpg")
    rep = {"frames": n, "splits": dict(split_n), "fails": dict(fails), "fail_examples": {k: v[:5] for k, v in examples.items()},
           "label_instances": dict(cls_n), "object_states": dict(state_n), "views": dict(view_n),
           "recipes": dict(recipe_n), "rooms": dict(room_n), "profiles": dict(prof_n), "mix_objects": dict(mix),
           "frames_with_adjacent_pair": frames_with_pair, "pair_frames": dict(pair_frames)}
    print(json.dumps(rep, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1))
    for k, v in fails.items():
        print(f"FAIL {k}: {v}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
