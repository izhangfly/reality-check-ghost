"""Modal app: train a SMALL ACT on washer-on-bolt teacher demos on 8x H100 (one node, accelerate DDP).

Setup once (never put the token in git or on the board):
    pip install modal && modal token set --token-id ... --token-secret ...
Upload the LeRobot v3 dataset (rc.data.import_episodes output) to the shared volume, then launch:
    modal volume put ghost-store $RC_STORE/lerobot/wob_r0 /lerobot/wob_r0
    modal run --detach rc/train/modal_act.py --dataset lerobot/wob_r0 --name act-wob-r0 --steps 4000
    modal run rc/train/modal_act.py --spec-json '{"dataset_volume_path":"lerobot/wob_r0","name":"act-wob-r1",
        "init_from":"/store/runs/act-wob-r0/checkpoints/last/pretrained_model","steps":2000}'      # RSI retrain

Spec keys: dataset_volume_path (required, on ghost-store), name, steps, batch_size (PER GPU), chunk_size,
n_action_steps, lr, init_from (/store path), image_keys, views (default auto), seed, save_freq, num_workers,
val_frac (default 0.1), episodes, act ({ACTConfig overrides}), num_gpus (default 8), state_noise, augment.
Result: checkpoint at /store/runs/<name>/checkpoints/last/pretrained_model, ghost_train_result.json next to it
with val_loss / val_l1 on the held-out episodes. Fetch: modal volume get ghost-store runs/<name>/checkpoints/last .
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/repo")   # in the container the file is /root/modal_act.py
NUM_GPUS = 8
DEFAULTS = {"backbone": "act", "views": "auto", "steps": 4000, "batch_size": 32, "chunk_size": 16,
            "n_action_steps": 8, "num_workers": 6, "save_freq": 1000, "val_frac": 0.1, "num_gpus": NUM_GPUS}
EXTRA_KEYS = {"dataset_volume_path", "name", "num_gpus", "val_frac", "episodes", "act"}
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git", "libgl1", "libglib2.0-0")
    .uv_pip_install("lerobot[dataset]==0.7.0", "transformers==5.22.2", "mujoco==4.0.1", "accelerate", "httpx",
                    "pyyaml", "huggingface_hub")
    # bake the ACT vision backbone: 8 ranks fetching it at start is a race one of them can lose (connection reset)
    .run_commands("TORCH_HOME=/opt/torch python -c "
                  "\"import torchvision; torchvision.models.resnet18(weights='IMAGENET1K_V1')\"")
    .env({"PYTHONPATH": "/repo", "RC_STORE": "/tmp/rc", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(str(ROOT / "rc"), "/repo/rc", ignore=["**/__pycache__", "**/*.pyc"])
)

app = modal.App("ghost-act", image=image)
store = modal.Volume.from_name("ghost-store", create_if_missing=True)


def validate_act_spec(raw: dict) -> dict:
    """Canonical spec, or ValueError. Paths must live on the ghost-store volume (mounted at /store)."""
    from rc.train.train import TrainSpec

    unknown = sorted(set(raw) - set(TrainSpec.__dataclass_fields__) - EXTRA_KEYS)
    if unknown:
        raise ValueError(f"unknown keys {unknown}")
    spec = {**DEFAULTS, **raw}
    if spec["backbone"] != "act":
        raise ValueError("modal_act trains ACT only; use rc/train/modal_app.py for smolvla/pi05")

    def vol(value: str, key: str) -> str:
        p = str(value).strip()
        p = p if p.startswith("/store/") else "/store/" + p.lstrip("/")
        if ".." in Path(p).parts or p == "/store/":
            raise ValueError(f"{key} must be a path on the ghost-store volume, got {value!r}")
        return p

    if not spec.get("dataset_volume_path"):
        raise ValueError("dataset_volume_path is required (LeRobot v3 root on ghost-store)")
    spec["dataset_volume_path"] = vol(spec["dataset_volume_path"], "dataset_volume_path")
    spec["name"] = spec.get("name") or "act-wob"
    if not NAME.match(spec["name"]):
        raise ValueError(f"name must be a plain name, got {spec['name']!r}")
    spec["output_dir"] = vol(spec.get("output_dir") or f"runs/{spec['name']}", "output_dir")
    if spec.get("init_from"):
        spec["init_from"] = vol(spec["init_from"], "init_from")
    if not 1 <= int(spec["num_gpus"]) <= NUM_GPUS:
        raise ValueError(f"num_gpus must be 1..{NUM_GPUS}")
    if not 0.0 <= float(spec["val_frac"]) < 1.0:
        raise ValueError("val_frac must be in [0, 1)")
    spec.setdefault("dataset_repo_id", f"local/{Path(spec['dataset_volume_path']).name}")
    spec["device"] = "cuda"
    probe = {k: v for k, v in spec.items() if k in TrainSpec.__dataclass_fields__}
    TrainSpec(**{**probe, "dataset_root": spec["dataset_volume_path"]}).validate()
    return spec


@app.function(gpu=f"H100:{NUM_GPUS}", timeout=3 * 3600, volumes={"/store": store}, memory=196608, cpu=64)
def train_act(spec: dict) -> dict:
    import shutil
    import subprocess
    import time

    spec = validate_act_spec(spec)
    src = Path(spec["dataset_volume_path"])
    if not (src / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"{src} is not a LeRobot v3 dataset (missing meta/info.json)")
    out = Path(spec["output_dir"])
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already exists; choose a new name")
    local = Path("/tmp/ds") / src.name                       # decode video from local disk, not the network volume
    t0 = time.time()
    shutil.copytree(src, local)
    print(f"[act] dataset copied in {time.time() - t0:.0f} s", flush=True)
    # rc.train setup_env points TORCH_HOME at $RC_STORE/torch, so the baked backbone has to be there
    shutil.copytree("/opt/torch", Path(os.environ["RC_STORE"]) / "torch", dirs_exist_ok=True)
    n = int(spec["num_gpus"])
    entry = {k: v for k, v in spec.items() if k not in ("dataset_volume_path", "name", "num_gpus")}
    entry["dataset_root"] = str(local)
    spec_path = Path("/tmp/act_spec.json")
    spec_path.write_text(json.dumps(entry))
    cmd = (["accelerate", "launch", "--multi_gpu", f"--num_processes={n}", "--num_machines=1",
            "--mixed_precision=no", "--dynamo_backend=no"] if n > 1 else ["python"])
    t0 = time.time()
    subprocess.run([*cmd, "/repo/rc/train/act_ddp_entry.py", str(spec_path)], check=True, cwd="/repo")
    res = json.loads((out / "ghost_train_result.json").read_text())
    res.pop("spec", None)
    res.update({"name": spec["name"], "num_gpus": n, "gpu": f"H100:{n}", "train_wall_s": round(time.time() - t0, 1),
                "effective_batch": n * int(spec["batch_size"]), "dataset": str(src)})
    if res.get("val_episodes") and res.get("checkpoint"):
        from rc.train.act_val import val_loss
        try:
            res.update(val_loss(res["checkpoint"], str(local), res["val_episodes"], spec["dataset_repo_id"]))
        except Exception as exc:  # noqa: BLE001  the checkpoint is still good; report why validation failed
            res["val_error"] = repr(exc)
    (out / "ghost_train_result.json").write_text(json.dumps({"spec": spec, **res}, indent=2))
    store.commit()
    return res


@app.local_entrypoint()
def main(dataset: str = "", name: str = "", steps: int = 0, init_from: str = "", num_gpus: int = 0,
         spec_json: str = "", spec_file: str = ""):
    raw = json.loads(Path(spec_file).read_text()) if spec_file else json.loads(spec_json or "{}")
    for key, value in (("dataset_volume_path", dataset), ("name", name), ("steps", steps),
                       ("init_from", init_from), ("num_gpus", num_gpus)):
        if value:
            raw[key] = value
    spec = validate_act_spec(raw)
    print(f"[act] launching {spec['name']} on H100:{spec['num_gpus']}: {json.dumps(spec)}", flush=True)
    print(json.dumps(train_act.remote(spec), indent=2))
