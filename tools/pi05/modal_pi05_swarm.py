"""Modal swarm launcher: one pi05 model, data-parallel across 16 H100s.

Additive alternative to rc/train/modal_app.py (single-GPU); does not modify
Alex's files. lerobot 0.7.0's train loop is accelerate/torchrun-native:
per-rank batch sharding, no grad accumulation, wall-clock scales ~linearly
with GPU count at fixed per-rank batch.

Topology (per Modal docs, modal.com/docs/guide/multi-node-training):
  16 GPUs = 2 nodes x 8 H100 via @modal.clustered(size=2, rdma=True),
  torchrun --nnodes 2 --nproc-per-node 8, master = cluster.container_ips()[0].
  Fallback: spec gpus=8 runs a plain single-node 8xH100 function, so a
  rendezvous/cluster failure can never cost the night.

Run (on a machine with Modal access, e.g. Ian's Mac worker):

    modal run tools/pi05/modal_pi05_swarm.py \
        --spec-json '{"name":"pi05_mixed_v1","dataset_volume_path":"datasets/pi05_corpus_v1",
                      "gpus":16,"batch_per_gpu":32,"steps":20000,"chunk_size":50,"lr":1e-5}'

dataset_volume_path must point at the MERGED dataset root (the dir holding
meta/info.json, validated: quantile stats present + videos decode), not a
shard parent. Merge shards first with tools/pi05/merge_shards.py.
Staging first: modal volume put ghost-store <merged_corpus_dir> datasets/pi05_corpus_v1
Checkpoints land in /store/checkpoints/<name>/.
"""
import json
import subprocess
import sys

import modal

app = modal.App("ghost-pi05-swarm")
store = modal.Volume.from_name("ghost-store", create_if_missing=True)

cuda_version = "12.4.0"
image = (
    modal.Image.from_registry(f"nvidia/cuda:{cuda_version}-devel-ubuntu22.04", add_python="3.12")
    .apt_install("libibverbs1")
    .pip_install("lerobot[pi,training]==0.7.0", "torch", "accelerate", "opencv-python-headless")
    .env({"HF_HOME": "/store/hf", "HF_LEROBOT_HOME": "/store/lerobot",
          "TORCH_HOME": "/store/torch"})
)


def _lerobot_args(spec: dict) -> list[str]:
    root = "/store/" + spec["dataset_volume_path"].lstrip("/")
    out = f"/store/checkpoints/{spec['name']}"
    chunk = int(spec.get("chunk_size", 50))
    # RSI: init_from = a previous round's checkpoint dir; lerobot checkpoints
    # keep the loadable policy under <ckpt>/pretrained_model
    pretrained = spec.get("pretrained", "lerobot/pi05_base")
    if spec.get("init_from"):
        init = spec["init_from"].rstrip("/")
        pretrained = init if init.endswith("pretrained_model") else init + "/pretrained_model"
        if not pretrained.startswith("/store"):
            pretrained = "/store/" + pretrained.lstrip("/")
    args = [
        "--policy.type=pi05",
        "--policy.push_to_hub=false",
        f"--policy.pretrained_path={pretrained}",
        "--policy.dtype=bfloat16",
        # offline PaliGemma tokenizer staged on ghost-store (vla-pi05 prep)
        f"--policy.text_tokenizer_name={spec.get('tokenizer', '/store/hf/paligemma-tokenizer')}",
        f"--policy.freeze_vision_encoder={'true' if spec.get('freeze_vision_encoder', True) else 'false'}",
        f"--dataset.root={root}",
        f"--dataset.repo_id=ghost/{spec['name']}",
        f"--output_dir={out}",
        f"--steps={int(spec.get('steps', 5000))}",
        f"--batch_size={int(spec.get('batch_per_gpu', 32))}",
        f"--policy.chunk_size={chunk}",
        f"--policy.n_action_steps={chunk}",
        f"--policy.optimizer_lr={float(spec.get('lr', 2.5e-5))}",
        "--policy.scheduler_decay_lr=2.5e-6",
        f"--policy.scheduler_decay_steps={int(spec.get('steps', 5000))}",
        "--policy.scheduler_warmup_steps=500",
        f"--save_freq={int(spec.get('save_freq', 500))}", "--log_freq=50", "--seed=1000",
    ]
    return args


def _run_torchrun(extra: list[str], spec: dict) -> None:
    cmd = ["torchrun", *extra, "-m", "lerobot.scripts.lerobot_train", *_lerobot_args(spec)]
    print("swarm launch:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    print(proc.stdout[-3000:], flush=True)
    if proc.returncode != 0:
        print(proc.stderr[-3000:], file=sys.stderr, flush=True)
        raise RuntimeError(f"training exited {proc.returncode}")


@app.function(gpu="H100:8", image=image, timeout=12 * 3600,
              volumes={"/store": store}, memory=131072)
@modal.clustered(size=2, rdma=True)
def train_16(spec: dict) -> dict:
    cluster = modal.Cluster.from_context()
    extra = [
        "--nnodes=2", "--nproc-per-node=8",
        f"--node-rank={cluster.container_rank()}",
        f"--master-addr={cluster.container_ips()[0]}",
        "--master-port=29511",
    ]
    _run_torchrun(extra, spec)
    if cluster.container_rank() == 0:
        store.commit()
    return {"name": spec["name"], "out": f"/store/checkpoints/{spec['name']}",
            "gpus": 16, "effective_batch": 16 * int(spec.get("batch_per_gpu", 32))}


@app.function(gpu="H200:8", image=image, timeout=12 * 3600,
              volumes={"/store": store}, memory=131072)
@modal.clustered(size=2, rdma=True)
def train_16_h200(spec: dict) -> dict:
    cluster = modal.Cluster.from_context()
    extra = [
        "--nnodes=2", "--nproc-per-node=8",
        f"--node-rank={cluster.container_rank()}",
        f"--master-addr={cluster.container_ips()[0]}",
        "--master-port=29511",
    ]
    _run_torchrun(extra, spec)
    if cluster.container_rank() == 0:
        store.commit()
    return {"name": spec["name"], "out": f"/store/checkpoints/{spec['name']}",
            "gpus": 16, "gpu_type": "H200", "effective_batch": 16 * int(spec.get("batch_per_gpu", 32))}


@app.function(gpu="H100:8", image=image, timeout=12 * 3600,
              volumes={"/store": store}, memory=131072)
def train_8(spec: dict) -> dict:
    _run_torchrun(["--nnodes=1", "--nproc-per-node=8", "--master-port=29511"], spec)
    store.commit()
    return {"name": spec["name"], "out": f"/store/checkpoints/{spec['name']}",
            "gpus": 8, "effective_batch": 8 * int(spec.get("batch_per_gpu", 32))}


@app.local_entrypoint()
def main(spec_json: str) -> None:
    spec = json.loads(spec_json)
    if "dataset_volume_path" not in spec or "name" not in spec:
        raise SystemExit("spec needs name + dataset_volume_path")
    gpus = int(spec.get("gpus", 16))
    if gpus == 16 and spec.get("gpu_type") == "H200":
        fn = train_16_h200
    else:
        fn = {16: train_16, 8: train_8}.get(gpus)
    if fn is None:
        raise SystemExit("gpus must be 16 (2x8 clustered) or 8 (single node)")
    print(json.dumps(fn.remote(spec)))


if __name__ == "__main__":
    # Portal worker entry: `python -m tools.pi05.modal_pi05_swarm '<spec_json>'`
    # re-executes this file under the Modal CLI so @app wiring resolves.
    import subprocess
    import sys

    spec_json = sys.argv[1]
    raise SystemExit(subprocess.call(["modal", "run", "--detach", __file__,
                                      "--spec-json", spec_json]))
