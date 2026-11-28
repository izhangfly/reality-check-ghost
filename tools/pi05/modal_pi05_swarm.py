"""Modal swarm launcher: one pi05 model, data-parallel across N H100s.

Additive alternative to rc/train/modal_app.py (which is single-GPU); does not
modify Alex's files. lerobot 0.7.0's train loop is accelerate/torchrun-native:
per-rank batch sharding, no grad accumulation, so wall-clock scales ~linearly
with GPU count at fixed global batch.

Run (on a machine with Modal access, e.g. Ian's Mac worker):

    modal run tools/pi05/modal_pi05_swarm.py \
        --spec-json '{"name":"pi05_mixed_v1","dataset_volume_path":"datasets/pi05_corpus_v1",
                      "gpus":4,"batch_per_gpu":32,"steps":20000,"chunk_size":50,"lr":1e-5}'

Staging first: modal volume put ghost-store <merged_corpus_dir> datasets/pi05_corpus_v1
Checkpoints land in /store/checkpoints/<name>/.
"""
import json
import subprocess
import sys

import modal

app = modal.App("ghost-pi05-swarm")
store = modal.Volume.from_name("ghost-store", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("lerobot[pi,training]==0.7.0", "torch", "accelerate", "opencv-python-headless")
    .env({"HF_HOME": "/store/hf", "HF_LEROBOT_HOME": "/store/lerobot",
          "TORCH_HOME": "/store/torch", "HF_HUB_OFFLINE": "0"})
)


@app.function(timeout=12 * 3600, volumes={"/store": store}, memory=131072)
def train_swarm(spec: dict) -> dict:
    gpus = int(spec.get("gpus", 4))
    batch_per = int(spec.get("batch_per_gpu", 32))
    root = "/store/" + spec["dataset_volume_path"].lstrip("/")
    out = f"/store/checkpoints/{spec['name']}"
    cmd = [
        "torchrun", f"--nproc_per_node={gpus}", "--master_port=29511",
        "-m", "lerobot.scripts.lerobot_train",
        "--policy.type=pi05",
        f"--dataset.root={root}",
        f"--dataset.repo_id=ghost/{spec['name']}",
        f"--output_dir={out}",
        f"--steps={int(spec.get('steps', 20000))}",
        f"--batch_size={batch_per}",
        f"--policy.chunk_size={int(spec.get('chunk_size', 50))}",
        f"--policy.n_action_steps={int(spec.get('chunk_size', 50))}",
        f"--policy.optimizer_lr={float(spec.get('lr', 1e-5))}",
        "--policy.scheduler_warmup_steps=500",
        "--save_freq=2500", "--log_freq=50", "--seed=1000",
    ]
    if spec.get("pretrained"):
        cmd.append(f"--policy.pretrained_path={spec['pretrained']}")
    print("swarm launch:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    tail = proc.stdout[-3000:]
    print(tail, flush=True)
    if proc.returncode != 0:
        print(proc.stderr[-3000:], file=sys.stderr, flush=True)
        raise RuntimeError(f"training exited {proc.returncode}")
    store.commit()
    return {"name": spec["name"], "out": out, "gpus": gpus,
            "effective_batch": gpus * batch_per}


@app.local_entrypoint()
def main(spec_json: str) -> None:
    spec = json.loads(spec_json)
    if "dataset_volume_path" not in spec or "name" not in spec:
        raise SystemExit("spec needs name + dataset_volume_path")
    gpu_map = {1: "H100", 2: "H100:2", 4: "H100:4", 8: "H100:8"}
    gpus = int(spec.get("gpus", 4))
    if gpus not in gpu_map:
        raise SystemExit(f"gpus must be one of {sorted(gpu_map)}")
    fn = train_swarm.with_options(gpu=gpu_map[gpus])
    print(json.dumps(fn.remote(spec)))
