"""Train the fastener YOLO-pose detector on a Modal GPU (the cloud twin of tools/train_det.py).

The dataset folders named in DATA/data.yaml (from tools/gen_det_data.py) are packed into one uncompressed tar under
$RC_STORE/tmp, uploaded with the starting weights to the Modal volume `rc-det`, trained on one GPU with the same
augmentation and learning rate as tools/train_det.py (plus AMP and a bigger batch), and the result is downloaded into
a weights folder laid out like /weights (perception/detector.pt + perception/classes.json).

Setup once: `uv pip install modal` (in .venv) and `modal token new` (browser login to the team's Modal workspace).
    .venv/bin/modal run rc/train/modal_det.py --data $RC_STORE/det/real_v1 \\
        --init $RC_STORE/weights/det_fast_v12/perception/detector.pt --out $RC_STORE/weights/det_real_v2 --epochs 12
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tarfile
import time
import uuid
from pathlib import Path

import modal

app = modal.App("rc-det-train")
vol = modal.Volume.from_name("rc-det", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .uv_pip_install("ultralytics==8.4.216", "opencv-python-headless", "pyyaml")
    .env({"YOLO_OFFLINE": "1"})
)
GPU = os.environ.get("RC_MODAL_GPU", "H100")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _artifact_part(value: str, limit: int = 56) -> str:
    part = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-.")[:limit]
    return part or "artifact"


@app.function(image=image, gpu=GPU, volumes={"/vol": vol}, timeout=4 * 3600, cpu=8, memory=32768)
def train(tar_name: str, init_name: str, out_name: str, epochs: int, batch: int, imgsz: int, lr0: float) -> dict:
    import shutil

    import yaml
    from ultralytics import YOLO

    t0 = time.time()
    work = Path("/tmp/data")
    work.mkdir(parents=True, exist_ok=True)
    with tarfile.open(f"/vol/datasets/{tar_name}") as t:
        t.extractall(work)
    cfg = yaml.safe_load((work / "data.yaml").read_text())
    cfg["path"] = str(work)
    (work / "data_modal.yaml").write_text(yaml.safe_dump(cfg))
    init_pt = Path("/tmp/init.pt")                       # ultralytics wants a *.pt suffix to train from it
    shutil.copy2(f"/vol/init/{init_name}", init_pt)
    model = YOLO(str(init_pt))
    model.train(data=str(work / "data_modal.yaml"), epochs=epochs, batch=batch, imgsz=imgsz, device=0, workers=8,
                optimizer="AdamW", lr0=lr0, cos_lr=True, warmup_epochs=0.5, mosaic=0.5, fliplr=0.0, hsv_h=0.02,
                hsv_s=0.5, hsv_v=0.4, degrees=0.0, translate=0.05, scale=0.25, project="/tmp/runs", name="ft",
                exist_ok=True, plots=False, verbose=False, amp=True, patience=50)
    run = Path("/tmp/runs/ft")
    best = run / "weights" / "best.pt"
    if not best.exists():
        best = run / "weights" / "last.pt"
    out = Path("/vol/out") / out_name
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, out / "detector.pt")
    if (run / "results.csv").exists():
        shutil.copy2(run / "results.csv", out / "results.csv")
    vol.commit()
    lines = [ln.split(",") for ln in (run / "results.csv").read_text().strip().split("\n")] if (run / "results.csv").exists() else []
    metrics = {h.strip(): v.strip() for h, v in zip(lines[0], lines[-1])} if lines else {}
    return {"seconds": round(time.time() - t0), "gpu": GPU, "epochs": epochs, "batch": batch, "last_metrics": metrics}


def _pack(data: Path, tar_path: Path) -> list[str]:
    """Tar data.yaml, classes.json and every dataset folder data.yaml points at (relative to its `path`)."""
    import yaml
    cfg = yaml.safe_load((data / "data.yaml").read_text())
    root = Path(cfg["path"])
    folders = sorted({str(Path(p).parts[0]) for key in ("train", "val") for p in
                      (cfg[key] if isinstance(cfg[key], list) else [cfg[key]])})
    with tarfile.open(tar_path, "w") as t:
        t.add(data / "data.yaml", arcname="data.yaml")
        t.add(data / "classes.json", arcname="classes.json")
        for f in folders:
            t.add(root / f, arcname=f)
    return folders


@app.local_entrypoint()
def main(data: str, init: str, out: str, epochs: int = 12, batch: int = 64, imgsz: int = 640, lr0: float = 0.0005,
         remote_run_key: str = "", tar_name: str = ""):
    """tar_name: a dataset tar already on the volume (datasets/<tar_name>): skip packing and uploading it."""
    data_p, out_p = Path(data), Path(out)
    store = Path(os.environ.get("RC_STORE", "/Volumes/YES/rc"))
    (store / "tmp").mkdir(parents=True, exist_ok=True)
    run_key = _artifact_part(remote_run_key or
                             f"manual-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}", 72)
    data_part = _artifact_part(data_p.name, 40)
    local_tar_name = f"{data_part}.{run_key}.tar"
    tar_path = store / "tmp" / local_tar_name
    t0 = time.time()
    if tar_name:
        folders, tar_path = ["(already on the volume)"], None
    else:
        folders = _pack(data_p, tar_path)
        tar_name = f"{data_part}.sha256-{_sha256(tar_path)[:16]}.tar"
    print(f"packed {folders} -> {tar_path} ({tar_path.stat().st_size / 1e6:.0f} MB if tar_path else 0) in "
          f"{time.time() - t0:.0f}s; run_key {run_key}", flush=True) if tar_path else print(f"dataset {tar_name}", flush=True)
    init_path = Path(init)
    init_name = (f"{_artifact_part(init_path.parent.parent.name + '_' + init_path.name, 48)}"
                 f".sha256-{_sha256(init_path)[:16]}")
    try:
        have = {}
        for d in ("datasets", "init"):
            try:
                have.update({f"/{e.path.lstrip('/')}": e.size for e in vol.listdir(d)})
            except Exception:  # noqa: BLE001  first run: the folder doesn't exist yet
                pass
        todo = ([(str(tar_path), f"/datasets/{tar_name}")] if tar_path else []) + [(init, f"/init/{init_name}")]
        todo = [(src, dst) for src, dst in todo if have.get(dst) != Path(src).stat().st_size]   # same object already there
        if todo:
            with vol.batch_upload(force=True) as b:
                for src, dst in todo:
                    b.put_file(src, dst)
    finally:
        if tar_path:
            tar_path.unlink(missing_ok=True)
    print(f"uploaded {[d for _s, d in todo] or 'nothing (already on the volume)'} in {time.time() - t0:.0f}s; "
          f"training on {GPU}", flush=True)
    out_key = f"{_artifact_part(out_p.name, 48)}__{run_key}"
    info = train.remote(tar_name, init_name, out_key, epochs, batch, imgsz, lr0)
    dst = out_p / "perception"
    dst.mkdir(parents=True, exist_ok=True)
    for remote, local in ((f"out/{out_key}/detector.pt", dst / "detector.pt"),
                          (f"out/{out_key}/results.csv", out_p / "results.csv")):
        try:
            with open(local, "wb") as fh:
                for chunk in vol.read_file(remote):
                    fh.write(chunk)
        except Exception as exc:  # noqa: BLE001
            print(f"could not fetch {remote}: {exc}")
    (dst / "classes.json").write_bytes((data_p / "classes.json").read_bytes())
    info.update({"data": str(data_p), "init": init, "weights": str(dst / "detector.pt"),
                 "modal_run_key": run_key, "modal_volume_dataset": f"datasets/{tar_name}",
                 "modal_volume_init": f"init/{init_name}", "modal_volume_out": f"out/{out_key}"})
    (out_p / "train_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=1))
