"""Run one portal training job on Modal (the command the portal worker runs for `train` jobs).

Anyone on the team queues a job on the portal; a worker with a Modal token claims it and runs this script with the
job's spec file. Only known trainers with checked parameters run (no free shell commands from the queue).

Specs (JSON, the `spec` of `queue-job --kind train`):
  detector   {"trainer": "detector", "data": "real_v2", "init": "det_real_v1", "out": "det_real_v3",
              "epochs": 10, "batch": 64, "imgsz": 640, "lr0": 0.0005, "gpu": "H100"}
             data = a dataset folder $RC_STORE/det/<data> (data.yaml + classes.json, from tools/gen_det_data.py)
             on the worker machine; init / out = weights folders under $RC_STORE/weights (out must be new).
  policy     {"trainer": "policy", "backbone": "smolvla"|"pi05", exactly one of "dataset_hf" /
             "dataset_volume_path", plus rc.train.train.TrainSpec fields and optional profile/name/gpu/push_to}
             (validated by rc.train.policy_spec; volume datasets need no HF secret, push_to requires rc-hf)

Writes the job result (weights path, training metrics) to --result, which the worker posts to the portal.

    python tools/modal_job.py SPEC.json --result RESULT.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rc.train.policy_spec import validate_policy_spec  # noqa: E402

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
GPUS = ("H100", "A100", "A100-80GB", "L40S", "L4", "A10G")
MODAL = str(Path(sys.executable).parent / "modal")     # the modal CLI next to the Python running this
LOCK_NAME = ".modal-job.json"


def fail(msg: str, result: Path | None) -> None:
    print(f"[modal_job] ERROR: {msg}", flush=True)
    if result:
        result.write_text(json.dumps({"error": msg}))
    sys.exit(2)


def _name(spec: dict, key: str, result: Path | None, default: str | None = None) -> str:
    v = str(spec.get(key, default) or "")
    if not NAME.match(v):
        fail(f"'{key}' must be a plain name (letters, digits, _ . -), got {v!r}", result)
    return v


def _num(spec: dict, key: str, default, lo, hi, cast, result: Path | None):
    try:
        v = cast(spec.get(key, default))
    except (TypeError, ValueError):
        fail(f"'{key}' must be a number", result)
    if not lo <= v <= hi:
        fail(f"'{key}' must be in [{lo}, {hi}], got {v}", result)
    return v


def _run_key(doc: dict) -> str:
    jid = doc.get("id") if isinstance(doc, dict) else None
    prefix = f"job{jid}" if isinstance(jid, int) else "manual"
    return f"{prefix}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"


def detector(spec: dict, store: Path, result: Path | None, run_key: str, job_id: int | None) -> dict:
    data = store / "det" / _name(spec, "data", result)
    init_name = _name(spec, "init", result, "det_real_v1")
    init = store / "weights" / init_name / "perception" / "detector.pt"
    out = store / "weights" / _name(spec, "out", result)
    epochs = _num(spec, "epochs", 10, 1, 60, int, result)
    batch = _num(spec, "batch", 64, 4, 256, int, result)
    imgsz = _num(spec, "imgsz", 640, 320, 1280, int, result)
    lr0 = _num(spec, "lr0", 0.0005, 1e-6, 0.05, float, result)
    gpu = str(spec.get("gpu", "H100"))
    if gpu not in GPUS:
        fail(f"'gpu' must be one of {GPUS}", result)
    if not (data / "data.yaml").is_file() or not (data / "classes.json").is_file():
        fail(f"dataset {data} has no data.yaml/classes.json on this worker (make it with tools/gen_det_data.py)", result)
    if not init.is_file():
        fail(f"init weights {init} not found on this worker", result)
    try:
        out.mkdir(parents=True)                 # atomic local claim: a second worker loses here even before Modal starts
    except FileExistsError:
        fail(f"output {out} already exists: pick a new 'out' name", result)
    marker = out / LOCK_NAME
    marker.write_text(json.dumps({"job_id": job_id, "run_key": run_key, "pid": os.getpid(),
                                  "claimed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=2))
    cmd = [MODAL, "run", str(ROOT / "rc" / "train" / "modal_det.py"), "--data", str(data), "--init", str(init),
           "--out", str(out), "--epochs", str(epochs), "--batch", str(batch), "--imgsz", str(imgsz), "--lr0", str(lr0),
           "--remote-run-key", run_key]
    print(f"[modal_job] job_id={job_id or '-'} run_key={run_key} output_claim={out}", flush=True)
    print("[modal_job] " + " ".join(cmd), flush=True)
    rc = subprocess.call(cmd, cwd=ROOT, env=dict(os.environ, RC_MODAL_GPU=gpu, PYTHONUNBUFFERED="1"))
    info = out / "train_info.json"
    if rc != 0 or not info.is_file():
        fail(f"modal run exited {rc}; see the log above (output claim left in {out})", result)
    marker.unlink(missing_ok=True)
    res = json.loads(info.read_text())
    res.update({"trainer": "detector", "weights_dir": str(out), "gpu": gpu, "modal_run_key": run_key})
    if job_id is not None:
        res["job_id"] = job_id
    return res


def policy(spec: dict, spec_file: Path, result: Path | None, run_key: str, job_id: int | None) -> dict:
    payload = dict(spec)
    payload["_run_key"] = run_key
    try:
        clean = validate_policy_spec(payload)
    except ValueError as exc:
        fail(str(exc), result)
    tmp = spec_file.with_name("policy_spec.json")
    tmp.write_text(json.dumps(clean, indent=1))
    cmd = [MODAL, "run", "--detach", str(ROOT / "rc" / "train" / "modal_app.py"), "--spec-file", str(tmp)]   # outlives a dropped link
    print(f"[modal_job] job_id={job_id or '-'} run_key={run_key}", flush=True)
    print("[modal_job] " + " ".join(cmd), flush=True)
    rc = subprocess.call(cmd, cwd=ROOT, env=dict(os.environ, PYTHONUNBUFFERED="1"))
    if rc != 0:
        fail(f"modal run exited {rc} (check the dataset path; push_to/private HF data also need the rc-hf secret)", result)
    out = {"trainer": "policy", "exit": rc, "spec": clean, "modal_run_key": run_key}
    if job_id is not None:
        out["job_id"] = job_id
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("spec_file")
    ap.add_argument("--result", default="")
    a = ap.parse_args()
    result = Path(a.result) if a.result else None
    doc = json.loads(Path(a.spec_file).read_text())
    spec = doc.get("spec", doc) if isinstance(doc, dict) else {}
    if not isinstance(spec, dict):
        fail("spec must be a JSON object", result)
    store = Path(os.environ.get("RC_STORE", "/Volumes/YES/rc"))
    trainer = spec.get("trainer")
    run_key = _run_key(doc if isinstance(doc, dict) else {})
    job_id = doc.get("id") if isinstance(doc, dict) and isinstance(doc.get("id"), int) else None
    if trainer == "detector":
        res = detector(spec, store, result, run_key, job_id)
    elif trainer == "policy":
        res = policy(spec, Path(a.spec_file), result, run_key, job_id)
    else:
        fail("spec 'trainer' must be 'detector' or 'policy' (see tools/modal_job.py and docs/MODAL_TRAINING.md)", result)
    if result:
        result.write_text(json.dumps(res, default=str))
    print(json.dumps(res, indent=1, default=str), flush=True)


if __name__ == "__main__":
    main()
