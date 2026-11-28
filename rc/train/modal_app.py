"""Modal app: run rc.train.train on a cloud GPU (H100 by default).

Setup once on the machine running the Modal worker:
    pip install modal && modal token new
    modal secret create rc-portal RC_PORTAL_URL=https://robo.ianzhyy.com RC_PORTAL_TOKEN=<member token>  # optional
    modal secret create rc-hf HF_TOKEN=<write token>  # optional; required in practice for push_to/private HF datasets
Run one volume-only job (raw fastener-camera datasets need `views:"auto"` because they have left/right/wrist but no overhead):
    modal run rc/train/modal_app.py --spec-json '{"backbone":"smolvla","dataset_volume_path":"datasets/fastener_v1","views":"auto","steps":4000}'
Or let the portal queue drive it through tools/modal_job.py. Specs are validated locally and again in the container by
rc.train.policy_spec before any training starts.

Datasets come either from the HF Hub (`dataset_hf`, a repo containing the LeRobot dataset root) or from the shared
Modal volume (`dataset_volume_path`, relative to ghost-store or absolute under /store). Checkpoints always land on
the volume and, with `push_to`, in a public HF model repo ready for the judged dashboard.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path

import shutil

import subprocess

from dataclasses import asdict

import modal

from rc.train.policy_spec import validate_policy_spec

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/repo")   # /root/<file>.py inside the container

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git", "libgl1", "libglib2.0-0")
    .uv_pip_install("lerobot[smolvla,pi,peft,training]==0.7.0", "transformers==5.22.2", "mujoco==4.0.1", "httpx", "pyyaml",
                    "huggingface_hub")
    .env({"HF_HOME": "/store/hf", "HF_LEROBOT_HOME": "/store/lerobot", "TORCH_HOME": "/store/torch",
          "PYTHONPATH": "/repo"})
    .add_local_dir(str(ROOT / "rc"), "/repo/rc")
)

app = modal.App("ghost-train", image=image)
store = modal.Volume.from_name("ghost-store", create_if_missing=True)


def _run_key(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-.")[:72] or "run"


def _with_run_key(raw: dict) -> dict:
    spec = dict(raw)
    if not spec.get("_run_key"):
        spec["_run_key"] = f"manual-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"
    return spec


def deployed_secret_names() -> set[str]:
    """Named Modal secrets visible to the launching workspace; empty when local lookup is unavailable."""
    try:
        return {getattr(secret, "name", "") for secret in modal.Secret.objects.list()}
    except Exception:
        return set()


def invocation_options(spec: dict, available_secrets: set[str] | None = None) -> dict:
    """Dynamic per-run Modal options.

    Volume-only runs need neither rc-hf nor rc-portal, so they can train before either optional
    secret exists. Public HF datasets do not strictly need a token; dataset_hf mounts rc-hf only when
    that secret is present. push_to uses required_keys so a missing token fails before consuming GPU time.
    """
    if available_secrets is None:
        available_secrets = deployed_secret_names()
    options = {}
    gpu = spec.get("gpu", "H100")
    n = spec.get("num_gpus", 1)
    if n > 1:
        options.update(gpu=f"{gpu}:{n}", cpu=min(12 * n, 64), memory=min(65536 * n, 262144))
    elif gpu != "H100":
        options["gpu"] = gpu
    secrets = []
    if "rc-portal" in available_secrets:
        secrets.append(modal.Secret.from_name("rc-portal"))
    init_from_hf = bool(spec.get("init_from")) and not str(spec["init_from"]).startswith("/store/")
    if spec.get("push_to"):
        secrets.append(modal.Secret.from_name("rc-hf", required_keys=["HF_TOKEN"]))
    elif (spec.get("dataset_hf") or init_from_hf) and "rc-hf" in available_secrets:
        secrets.append(modal.Secret.from_name("rc-hf"))
    if secrets:
        options["secrets"] = secrets
    return options


@app.function(gpu="H100", timeout=12 * 3600, volumes={"/store": store}, memory=98304, cpu=16)
def train_remote(spec: dict) -> dict:
    import os

    spec = validate_policy_spec(_with_run_key(spec))
    run_key = _run_key(spec["_run_key"])
    cache_root = spec.get("cache_root") or f"/tmp/ghost-cache-{run_key}"
    os.environ["HF_HOME"] = f"{cache_root}/hf"
    os.environ["HF_LEROBOT_HOME"] = f"{cache_root}/lerobot"
    os.environ["TORCH_HOME"] = f"{cache_root}/torch"

    from huggingface_hub import snapshot_download

    from rc.train.train import TrainSpec, run

    if spec.get("push_to") and not os.environ.get("HF_TOKEN"):
        raise RuntimeError("push_to requires the rc-hf Modal secret with HF_TOKEN")
    if spec.get("dataset_hf"):
        root = snapshot_download(spec["dataset_hf"], repo_type="dataset",
                                 local_dir=f"/tmp/ghost-datasets/{spec['dataset_hf'].replace('/', '__')}__{run_key}")
    else:
        root = spec["dataset_volume_path"]
    if not (Path(root) / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"dataset at {root} is not a LeRobot v3 dataset (missing meta/info.json)")
    out = spec["output_dir"]
    if Path(out).exists() and any(Path(out).iterdir()):
        raise FileExistsError(f"output_dir {out} already exists and is not empty; choose a new name/output_dir")
    if not spec.get("dataset_hf"):
        local = f"/tmp/ghost-datasets/{run_key}"      # video decode from local disk, not the network volume
        t_copy = time.time()
        shutil.copytree(root, local)
        print(f"[train] dataset copied to local disk in {time.time() - t_copy:.0f} s", flush=True)
        root = local
    ts = TrainSpec(**{k: v for k, v in spec.items() if k in TrainSpec.__dataclass_fields__})
    ts.dataset_root = str(root)
    ts.output_dir = out
    ts.device = "cuda"
    n = spec.get("num_gpus", 1)
    if n > 1:
        spec_path = Path("/tmp/ddp_spec.json")
        spec_path.write_text(json.dumps(asdict(ts)))
        subprocess.run(["accelerate", "launch", "--multi_gpu", f"--num_processes={n}", "--num_machines=1",
                        "--mixed_precision=no", "--dynamo_backend=no", "/repo/rc/train/ddp_entry.py", str(spec_path)],
                       check=True, cwd="/repo")
        res = json.loads((Path(out) / "ghost_train_result.json").read_text())
        res.pop("spec", None)
    else:
        res = run(ts, portal=bool(os.environ.get("RC_PORTAL_TOKEN")))
    res.update({"dataset_root": str(root), "gpu": spec.get("gpu", "H100"), "name": spec["name"],
                "modal_run_key": run_key, "num_gpus": n})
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
    raw = json.loads(Path(spec_file).read_text()) if spec_file else json.loads(spec_json or "{}")
    spec = validate_policy_spec(_with_run_key(raw))
    options = invocation_options(spec)
    fn = train_remote.with_options(**options) if options else train_remote
    print(json.dumps(fn.remote(spec), indent=2))
