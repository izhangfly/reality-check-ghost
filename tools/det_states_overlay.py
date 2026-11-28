"""Check det_states_v1-style shards by eye: boxes + reprojected keypoints from the label files over the images.

Reads tar shards (images/<split>/*.jpg + labels/<split>/*.txt) and their state lines (states/<shard>.jsonl), draws
N random frames per measured state (the state of any row in the frame) as 4x4 montages, and runs the label checks:
every frame has a state line, rows == tags, visible parts without a row (unlabelled) == 0, keypoints inside the frame
when vis > 0, vis == 0 keypoints zeroed.

    modal volume get alex-det /team-det/data/det_states_v1/shards/pl_0003.tar /tmp/x/   (a few shards + states/)
    python tools/det_states_overlay.py --shards /tmp/x/shards --states /tmp/x/states --out /tmp/x/overlay --per-state 300
"""
from __future__ import annotations

import argparse
import io
import json
import random
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

KCOL = [(255, 0, 0), (0, 255, 0), (0, 128, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]


def draw(img: Image.Image, label: str, tags: list[str]) -> Image.Image:
    d = ImageDraw.Draw(img)
    w, h = img.size
    for i, ln in enumerate(l for l in label.splitlines() if l.strip()):
        v = ln.split()
        cx, cy, bw, bh = (float(x) for x in v[1:5])
        d.rectangle([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], outline=(255, 80, 0))
        k = np.array(list(map(float, v[5:]))).reshape(-1, 3)
        for j, (u, vv, vis) in enumerate(k):
            if vis > 0:
                r = 3 if vis == 2 else 2
                d.ellipse([u * w - r, vv * h - r, u * w + r, vv * h + r], outline=KCOL[j], fill=KCOL[j] if vis == 2 else None)
        tag = tags[i] if i < len(tags) else "?"
        d.text(((cx - bw / 2) * w + 2, (cy - bh / 2) * h + 1), tag.replace("washer_", "w").replace("nut_", "n")
               .replace("bolt_", "b"), fill=(255, 255, 255))
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True)
    ap.add_argument("--states", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-state", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {}
    for p in sorted(Path(a.states).glob("*.jsonl")):
        for ln in p.read_text().splitlines():
            if ln.strip():
                x = json.loads(ln)
                meta[x["stem"]] = x
    frames = {}
    checks = Counter()
    for sh in sorted(Path(a.shards).glob("*.tar")):
        with tarfile.open(sh) as t:
            mem = {m.name: m for m in t.getmembers()}
            for nm, m in mem.items():
                if not nm.startswith("images/"):
                    continue
                stem, split = Path(nm).stem, Path(nm).parent.name
                lab = t.extractfile(mem[f"labels/{split}/{stem}.txt"]).read().decode()
                frames[stem] = (sh, nm, lab)
                x = meta.get(stem)
                checks["frames"] += 1
                if x is None:
                    checks["no_state_line"] += 1
                    continue
                rows = [l for l in lab.splitlines() if l.strip()]
                checks["rows"] += len(rows)
                checks["rows_ne_tags"] += len(rows) != len(x["rows"])
                checks["unlabelled_visible"] += int(x.get("unlabelled", 0))
                for ln in rows:
                    k = np.array(list(map(float, ln.split()[5:]))).reshape(-1, 3)
                    vis = k[:, 2] > 0
                    checks["kpt_out_of_frame_but_vis"] += int(((k[vis, :2] < 0) | (k[vis, :2] > 1)).any())
                    checks["kpt_vis0_not_zeroed"] += int((k[~vis, :2] != 0).any())
    by_state = defaultdict(list)
    for stem, x in meta.items():
        if stem in frames:
            for s in {r.split(":", 1)[1] for r in x["rows"]} - {"fixture"}:
                by_state[s].append(stem)
    rng = random.Random(a.seed)
    index = {}
    opened: dict = {}
    for s, stems in sorted(by_state.items()):
        pick = rng.sample(stems, min(a.per_state, len(stems)))
        index[s] = {"frames": len(stems), "drawn": len(pick), "montages": []}
        for m0 in range(0, len(pick), 16):
            tiles = []
            for stem in pick[m0:m0 + 16]:
                sh, nm, lab = frames[stem]
                t = opened.get(sh) or opened.setdefault(sh, tarfile.open(sh))
                img = Image.open(io.BytesIO(t.extractfile(nm).read())).convert("RGB")
                tiles.append(draw(img, lab, meta[stem]["rows"]).resize((480, 270)))
            grid = Image.new("RGB", (4 * 480, 4 * 270))
            for i, tl in enumerate(tiles):
                grid.paste(tl, ((i % 4) * 480, (i // 4) * 270))
            path = out / f"{s}_{m0 // 16:02d}.jpg"
            grid.save(path, quality=85)
            index[s]["montages"].append(str(path))
    (out / "index.json").write_text(json.dumps({"checks": checks, "states": index}, indent=1))
    print(json.dumps({"checks": checks, "states": {k: {kk: vv for kk, vv in v.items() if kk != "montages"}
                                                    for k, v in index.items()}}, indent=1))


if __name__ == "__main__":
    main()
