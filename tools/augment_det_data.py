"""Photometric copies of a detector dataset for robustness to camera noise (detector v4).

Tejas's stress sweep (#20, camera path, det_real_v2) showed image noise and blur dropping bolt_and_nut to 0/4. This
writes degraded copies of a random sample of training (and validation) images from the folders a data.yaml lists:
Gaussian sensor noise, Gaussian or motion blur, JPEG recompression, exposure/gamma/contrast and a slight colour
cast, one to three effects per image. Geometry is untouched, so each YOLO-pose label file is copied as is.

    python tools/augment_det_data.py --data $RC_STORE/det/real_v3 --out $RC_STORE/det/real_v4_aug --n-train 6000 --n-val 600
Then a data.yaml listing the original folders plus the new one trains detector v4 (tools/train_det.py or the portal's
Modal queue, docs/MODAL_TRAINING.md).
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import numpy as np


def degrade(img: np.ndarray, rng: random.Random) -> tuple[np.ndarray, list[str]]:
    import cv2
    out = img.astype(np.float32)
    effects = rng.sample(["noise", "blur", "motion", "jpeg", "exposure", "cast"], k=rng.choice([1, 2, 2, 3]))
    if "blur" in effects and "motion" in effects:
        effects.remove("motion")
    for e in effects:
        if e == "noise":
            out = out + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(4, 18), out.shape)
        elif e == "blur":
            k = rng.choice([3, 5, 7])
            out = cv2.GaussianBlur(out, (k, k), rng.uniform(0.8, 2.5))
        elif e == "motion":
            k = rng.choice([5, 7, 9, 11])
            ker = np.zeros((k, k), np.float32)
            ker[k // 2, :] = 1.0 / k
            M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1.0)
            ker = cv2.warpAffine(ker, M, (k, k))
            ker /= max(float(ker.sum()), 1e-6)
            out = cv2.filter2D(out, -1, ker)
        elif e == "exposure":
            gain, bias, gamma = rng.uniform(0.6, 1.4), rng.uniform(-25, 25), rng.uniform(0.7, 1.4)
            out = np.clip(out * gain + bias, 0, 255)
            out = 255.0 * (out / 255.0) ** gamma
        elif e == "cast":
            out = out * np.array([rng.uniform(0.9, 1.1) for _ in range(3)], np.float32)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if "jpeg" in effects:
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(15, 55)])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out, effects


def main() -> None:
    import cv2
    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset folder with data.yaml (folders relative to its path)")
    ap.add_argument("--out", required=True, help="new dataset folder (images/{train,val}, labels/{train,val})")
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--n-val", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = yaml.safe_load((Path(a.data) / "data.yaml").read_text())
    root = Path(cfg["path"])
    out = Path(a.out)
    rng = random.Random(a.seed)
    counts = {}
    for split, n in (("train", a.n_train), ("val", a.n_val)):
        dirs = cfg[split] if isinstance(cfg[split], list) else [cfg[split]]
        imgs = [p for d in dirs for p in sorted((root / d).glob("*.jpg"))]
        pick = rng.sample(imgs, min(n, len(imgs)))
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(pick):
            lab = Path(str(p).replace("/images/", "/labels/")).with_suffix(".txt")
            if not lab.is_file():
                continue
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                continue
            aug, eff = degrade(img, rng)
            stem = f"aug_{p.parent.parent.parent.name}_{p.stem}"
            cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), aug, [cv2.IMWRITE_JPEG_QUALITY, 92])
            shutil.copy2(lab, out / "labels" / split / f"{stem}.txt")
            counts[split] = counts.get(split, 0) + 1
            if (i + 1) % 1000 == 0:
                print(f"[aug] {split} {i + 1}/{len(pick)}", flush=True)
    print({"out": str(out), **counts})


if __name__ == "__main__":
    main()
