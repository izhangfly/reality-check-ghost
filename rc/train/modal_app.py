"""Modal app: run rc.train.train on a cloud GPU (H100 by default).

Untested until a Modal token exists (sponsor credits arrive at kick-off). Setup on the GPU-holding laptop:
    pip install modal && modal token new
    modal secret create rc-hf HF_TOKEN=<write token>            # pushes checkpoints/datasets
    modal secret create rc-portal RC_PORTAL_URL=https://robo.ianzhyy.com RC_PORTAL_TOKEN=<member token>
Run one job:
    modal run rc/train/modal_app.py --spec-json '{"backbone":"smolvla","dataset_hf":"<user>/ghost-r1","steps":4000}'
Or let the portal queue drive it (rc.portal_client.cli worker --kinds train --cmd-template "modal run rc/train/modal_app.py --spec-file {spec_file}").

Datasets come either from the HF Hub (`dataset_hf`) or from the shared Modal volume (`dataset_volume_path`).
Checkpoints land on the volume and, with `push_to`, in a public HF model repo ready for the judged dashboard.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git", "libgl1", "libglib2.0-0")
    .uv_pip_install("lerobot[smolvla,pi]==0.7.0", "transformers==5.22.2", "mujoco==4.0.1", "httpx", "pyyaml",
                    "huggingface_hub")
    .env({"HF_HOME": "/store/hf", "HF_LEROBOT_HOME": "/store/lerobot", "TORCH_HOME": "/store/torch",
          "PYTHONPATH": "/repo"})
    .add_local_dir(str(ROOT / "rc"), "/repo/rc")
)

app = modal.App("ghost-train", image=image)
store = modal.Volume.from_name("ghost-store", create_if_missing=True)
SECRETS = [modal.Secret.from_name("rc-hf", required_keys=["HF_TOKEN"])]
try:
    SECRETS.append(modal.Secret.from_name("rc-portal"))
except Exception:
    pass


def _run_key(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-.")[:72] or "run"


@app.function(gpu="H100", timeout=6 * 3600, volumes={"/store": store}, secrets=SECRETS, memory=65536)
def train_remote(spec: dict) -> dict:
    import os

    run_key = _run_key(str(spec.get("_run_key") or "manual"))
    cache_root = str(spec.get("cache_root") or f"/tmp/ghost-cache-{run_key}")
    os.environ["HF_HOME"] = f"{cache_root}/hf"
    os.environ["HF_LEROBOT_HOME"] = f"{cache_root}/lerobot"
    os.environ["TORCH_HOME"] = f"{cache_root}/torch"

    from huggingface_hub import snapshot_download

    from rc.train.train import TrainSpec, run

    if spec.get("dataset_hf"):
        root = snapshot_download(spec["dataset_hf"], repo_type="dataset",
                                 local_dir=f"/tmp/ghost-datasets/{spec['dataset_hf'].replace('/', '__')}__{run_key}")
    else:
        root = spec["dataset_volume_path"]
    out = spec.get("output_dir") or f"/store/runs/{spec.get('name', spec.get('backbone', 'run'))}__{run_key}"
    if spec.get("output_dir"):
        print("[modal_app] explicit output_dir must be unique across parallel jobs", flush=True)
    ts = TrainSpec(**{k: v for k, v in spec.items() if k in TrainSpec.__dataclass_fields__})
    ts.dataset_root = root
    ts.output_dir = out
    ts.device = "cuda"
    res = run(ts, portal=bool(os.environ.get("RC_PORTAL_TOKEN")))
    res["modal_run_key"] = run_key
    store.commit()
    if spec.get("push_to") and res.get("checkpoint"):
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(spec["push_to"], repo_type="model", private=False, exist_ok=True)
        info = api.upload_folder(folder_path=res["checkpoint"], repo_id=spec["push_to"], repo_type="model",
                                 path_in_repo="policy", commit_message=f"GHOST {ts.backbone} {ts.views} step {ts.steps}")
        res["hf_commit"] = getattr(info, "oid", None)
        res["hf_repo"] = spec["push_to"]
    return res


@app.local_entrypoint()
def main(spec_json: str = "", spec_file: str = ""):
    spec = json.loads(Path(spec_file).read_text()) if spec_file else json.loads(spec_json or "{}")
    if "_run_key" not in spec:
        spec["_run_key"] = f"manual-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"
    print(json.dumps(train_remote.remote(spec), indent=2))
