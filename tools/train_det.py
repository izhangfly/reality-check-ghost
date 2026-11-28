"""Fine-tune the fastener YOLO-pose detector on a dataset from tools/gen_det_data.py.

Starts from an existing detector (default: the organiser's public yolo11s-pose, same 14-class / 6-keypoint schema),
so a few epochs adapt it to a new engine version (new cameras, grey parts). Writes a weights folder laid out like
`/weights` (`perception/detector.pt` + `perception/classes.json`) that the policy loads via RC_WEIGHTS_DIR.

    python tools/train_det.py --data $RC_STORE/det/fast_v1 --epochs 5 --out $RC_STORE/weights/det_fast_v1
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset folder with data.yaml and classes.json")
    ap.add_argument("--init", default=os.path.expandvars("$RC_STORE/weights/w3joe_perception/perception/detector.pt"))
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr0", type=float, default=0.0005)
    ap.add_argument("--out", required=True, help="weights folder to write (perception/detector.pt inside)")
    a = ap.parse_args()
    os.environ.setdefault("YOLO_OFFLINE", "1")
    from ultralytics import YOLO

    data = Path(a.data)
    runs = Path(a.out) / "train_runs"
    t0 = time.time()
    model = YOLO(a.init)
    model.train(data=str(data / "data.yaml"), epochs=a.epochs, batch=a.batch, imgsz=a.imgsz, device=a.device,
                workers=a.workers, optimizer="AdamW", lr0=a.lr0, cos_lr=True, warmup_epochs=0.5, mosaic=0.5,
                fliplr=0.0, hsv_h=0.02, hsv_s=0.5, hsv_v=0.4, degrees=0.0, translate=0.05, scale=0.25,
                project=str(runs), name="ft", exist_ok=True, plots=False, verbose=False, amp=False, patience=50)
    best = runs / "ft" / "weights" / "best.pt"
    if not best.exists():
        best = runs / "ft" / "weights" / "last.pt"
    dst = Path(a.out) / "perception"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dst / "detector.pt")
    shutil.copy2(data / "classes.json", dst / "classes.json")
    metrics = {}
    res_csv = runs / "ft" / "results.csv"
    if res_csv.exists():
        lines = [l.split(",") for l in res_csv.read_text().strip().split("\n")]
        hdr = [h.strip() for h in lines[0]]
        metrics = {h: v.strip() for h, v in zip(hdr, lines[-1])}
    info = {"data": str(data), "init": a.init, "epochs": a.epochs, "seconds": round(time.time() - t0),
            "weights": str(dst / "detector.pt"), "last_metrics": metrics}
    (Path(a.out) / "train_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
