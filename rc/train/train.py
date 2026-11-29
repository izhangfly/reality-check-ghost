"""Programmatic LeRobot 0.7.0 training for GHOST.

One entry point for every backbone (act | smolvla | pi05). It selects which camera views feed the
policy (painted "ghost" views + raw wrist, or all raw views) by setting `policy.input_features`
explicitly, so one dataset can hold both and each run picks one. Runs locally (MPS/CUDA/CPU) or
inside the Modal app (rc/train/modal_app.py), and reports to the team portal when configured.

    python -m rc.train.train --backbone act --dataset <root> --views ghost --steps 2000 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from rc.common.paths import runs_dir, setup_env

RAW_VIEWS = ("observation.images.overhead", "observation.images.left", "observation.images.right",
             "observation.images.wrist")
GHOST_VIEWS = ("observation.images.overhead_ghost", "observation.images.left_ghost",
               "observation.images.right_ghost", "observation.images.wrist")

PRETRAINED = {"smolvla": "lerobot/smolvla_base", "pi05": "lerobot/pi05_base"}


@dataclass
class TrainSpec:
    backbone: str = "act"                  # act | smolvla | pi05
    dataset_root: str = ""                 # local LeRobot v3 dataset directory
    dataset_repo_id: str = "local/ghost"
    views: str = "ghost"                   # ghost | raw
    steps: int = 2000
    batch_size: int = 8
    lr: float | None = None
    chunk_size: int = 30                   # actions predicted per call (we execute 1..16 of them)
    n_action_steps: int = 16
    init_from: str | None = None           # checkpoint dir / hub id to fine-tune from (default: backbone's base)
    output_dir: str = ""
    device: str = "auto"
    num_workers: int = 2
    save_freq: int = 1000
    seed: int = 1000
    use_peft: bool = False                 # LoRA for pi05 when memory is tight
    augment: bool = False                  # LeRobot image augmentation: brightness/contrast/saturation/hue/
                                           # sharpness jitter + small affine (+-5 deg, +-5 % shift), 3 per sample
    view_dropout: float = 0.0              # blank one random camera view in this fraction of samples (rc.train.augment)
    state_noise: float = 0.0               # Gaussian noise on the 20-d proprio, x rc.train.augment.STATE_SIGMA
    image_keys: list[str] | None = None    # override views: exact dataset image keys (e.g. the official set's)
    state_key: str = "observation.state"
    action_key: str = "action"
    tags: dict = field(default_factory=dict)
    # VLA memory/speed knobs (smolvla/pi05 only; None = keep the pretrained config's value)
    dtype: str | None = None               # float32 | bfloat16 (pi05: bf16 to fit full fine-tuning on one H100)
    gradient_checkpointing: bool | None = None
    freeze_vision_encoder: bool | None = None
    train_expert_only: bool | None = None
    lr_warmup_steps: int | None = None     # pi05 scheduler: warmup / cosine decay length (defaults 1k / 30k)
    lr_decay_steps: int | None = None
    tokenizer_path: str | None = None      # local PaliGemma tokenizer dir (the hub repo is gated); see rc/train/modal_prep.py

    def validate(self) -> "TrainSpec":
        """Fail before a long-running job when the spec cannot describe a valid training run."""
        if self.backbone not in ("act", "smolvla", "pi05"):
            raise ValueError(f"backbone must be one of act/smolvla/pi05, got {self.backbone!r}")
        if not self.dataset_root:
            raise ValueError("dataset_root is required")
        if self.views not in ("ghost", "raw", "auto"):
            raise ValueError(f"views must be ghost/raw/auto, got {self.views!r}")
        for name in ("steps", "batch_size", "chunk_size", "n_action_steps", "save_freq"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"{name} must be a positive integer, got {v!r}")
        if isinstance(self.num_workers, bool) or not isinstance(self.num_workers, int) or self.num_workers < 0:
            raise ValueError(f"num_workers must be a non-negative integer, got {self.num_workers!r}")
        if self.n_action_steps > self.chunk_size:
            raise ValueError(f"n_action_steps ({self.n_action_steps}) must be <= chunk_size ({self.chunk_size})")
        if self.lr is not None and (not isinstance(self.lr, (int, float)) or isinstance(self.lr, bool) or self.lr <= 0):
            raise ValueError(f"lr must be positive, got {self.lr!r}")
        if not 0.0 <= float(self.view_dropout) <= 1.0:
            raise ValueError(f"view_dropout must be in [0, 1], got {self.view_dropout!r}")
        if float(self.state_noise) < 0.0:
            raise ValueError(f"state_noise must be non-negative, got {self.state_noise!r}")
        if self.image_keys is not None:
            if not isinstance(self.image_keys, (list, tuple)) or not self.image_keys:
                raise ValueError("image_keys must be a non-empty list when set")
            bad = [k for k in self.image_keys if not isinstance(k, str) or not k.startswith("observation.images.")]
            if bad:
                raise ValueError(f"image_keys must be observation.images.* feature names, got {bad!r}")
        if not self.state_key or not self.action_key:
            raise ValueError("state_key and action_key must be non-empty")
        if not isinstance(self.tags, dict):
            raise ValueError("tags must be a JSON object/dict")
        if self.dtype not in (None, "float32", "bfloat16"):
            raise ValueError(f"dtype must be float32/bfloat16, got {self.dtype!r}")
        return self


def _device(pref: str) -> str:
    if pref != "auto":
        return pref
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def select_features(ds_features: dict, views: str, image_keys: list[str] | None = None,
                    state_key: str = "observation.state", action_key: str = "action") -> tuple[dict, dict]:
    """Return (input_features, output_features) as PolicyFeature dicts for the chosen view set.

    `image_keys` overrides the view preset, so a dataset with different camera names (e.g. the official
    tele-op set: observation.images.top) trains without code changes. `views="auto"` takes every image key."""
    from lerobot.utils.feature_utils import dataset_to_policy_features

    all_pf = dataset_to_policy_features(ds_features)
    if image_keys:
        wanted = tuple(image_keys)
    elif views == "auto":
        wanted = tuple(k for k in all_pf if k.startswith("observation.images."))
    else:
        wanted = GHOST_VIEWS if views == "ghost" else RAW_VIEWS
    missing = [k for k in (*wanted, state_key, action_key) if k not in all_pf and k not in ds_features]
    if missing:
        raise KeyError(f"dataset lacks {missing}; available: {sorted(all_pf)}")
    inputs = {k: all_pf[k] for k in wanted}
    inputs[state_key] = all_pf[state_key]
    outputs = {action_key: all_pf[action_key]}
    return inputs, outputs


def build_config(spec: TrainSpec):
    spec.validate()
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata(spec.dataset_repo_id, root=spec.dataset_root)
    inputs, outputs = select_features(meta.features, spec.views, spec.image_keys, spec.state_key, spec.action_key)
    device = _device(spec.device)

    if spec.backbone == "act":
        from lerobot.policies.act.configuration_act import ACTConfig
        policy = ACTConfig(chunk_size=spec.chunk_size, n_action_steps=spec.n_action_steps, device=device,
                           input_features=inputs, output_features=outputs, push_to_hub=False)
        if spec.lr:
            policy.optimizer_lr = spec.lr
        if spec.init_from:
            policy.pretrained_path = Path(spec.init_from)
    elif spec.backbone in ("smolvla", "pi05"):
        # Importing the concrete config module registers its "type" in LeRobot's choice registry;
        # without this, from_pretrained() fails in a fresh process before any other policy import.
        if spec.backbone == "smolvla":
            from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig  # noqa: F401
        else:
            from lerobot.policies.pi05.configuration_pi05 import PI05Config  # noqa: F401
        from lerobot.configs.policies import PreTrainedConfig
        src = spec.init_from or PRETRAINED[spec.backbone]
        policy = PreTrainedConfig.from_pretrained(src)
        policy.pretrained_path = Path(src) if Path(src).exists() else src
        policy.device = device
        policy.input_features = inputs
        policy.output_features = outputs
        policy.chunk_size = spec.chunk_size
        policy.n_action_steps = min(spec.n_action_steps, spec.chunk_size)
        policy.push_to_hub = False
        if spec.use_peft:
            policy.use_peft = True
        if spec.lr:
            policy.optimizer_lr = spec.lr
        for name in ("gradient_checkpointing", "freeze_vision_encoder", "train_expert_only"):
            if getattr(spec, name) is not None and hasattr(policy, name):
                setattr(policy, name, getattr(spec, name))
        if spec.dtype is not None and hasattr(policy, "dtype"):
            import torch
            policy.dtype = getattr(torch, spec.dtype)       # pi05 compares against torch dtypes, not strings
        if spec.lr_warmup_steps is not None and hasattr(policy, "scheduler_warmup_steps"):
            policy.scheduler_warmup_steps = spec.lr_warmup_steps
        if spec.lr_decay_steps is not None and hasattr(policy, "scheduler_decay_steps"):
            policy.scheduler_decay_steps = spec.lr_decay_steps
    else:
        raise ValueError(f"unknown backbone {spec.backbone}")

    out = Path(spec.output_dir) if spec.output_dir else runs_dir(f"{spec.backbone}_{spec.views}_{time.strftime('%Y%m%d_%H%M%S')}")
    if out.exists() and not any(out.iterdir()):
        out.rmdir()                       # LeRobot refuses an existing output dir
    dcfg = DatasetConfig(repo_id=spec.dataset_repo_id, root=spec.dataset_root)
    if spec.augment:                      # sim-to-real: appearance + small camera-pose jitter at train time only
        dcfg.image_transforms.enable = True
        dcfg.image_transforms.max_num_transforms = 3
        dcfg.image_transforms.random_order = True
    cfg = TrainPipelineConfig(
        dataset=dcfg,
        policy=policy,
        output_dir=out,
        steps=spec.steps,
        batch_size=spec.batch_size,
        num_workers=spec.num_workers,
        save_freq=min(spec.save_freq, spec.steps),
        log_freq=max(10, spec.steps // 50),
        seed=spec.seed,
    )
    return cfg


def last_checkpoint(output_dir: Path) -> Path | None:
    ck = Path(output_dir) / "checkpoints" / "last" / "pretrained_model"
    if ck.exists():
        return ck
    cands = sorted((Path(output_dir) / "checkpoints").glob("*/pretrained_model"))
    return cands[-1] if cands else None


PALIGEMMA_HUB_ID = "google/paligemma-3b-pt-224"


def redirect_tokenizer(local_dir: str) -> None:
    """Load the gated hub tokenizer id from a local folder instead. Saved processors keep the hub id, which
    tools/build_pi05_weights.py rewrites to /weights/tokenizer for the judged snapshot."""
    from transformers import AutoTokenizer

    if getattr(AutoTokenizer, "_rc_redirect", None) == local_dir:
        return
    orig = AutoTokenizer.from_pretrained.__func__

    def from_pretrained(cls, name, *args, **kwargs):
        if str(name) == PALIGEMMA_HUB_ID:
            name = local_dir
        return orig(cls, name, *args, **kwargs)

    AutoTokenizer.from_pretrained = classmethod(from_pretrained)
    AutoTokenizer._rc_redirect = local_dir


def run(spec: TrainSpec, portal: bool = True) -> dict:
    setup_env()
    if spec.tokenizer_path:
        if not (Path(spec.tokenizer_path) / "tokenizer_config.json").is_file():
            raise FileNotFoundError(f"tokenizer_path {spec.tokenizer_path} has no tokenizer_config.json")
        redirect_tokenizer(spec.tokenizer_path)
    from lerobot.scripts.lerobot_train import train

    cfg = build_config(spec)
    if spec.view_dropout > 0 or spec.state_noise > 0:
        from rc.train.augment import install
        install(spec.view_dropout, [k for k, f in cfg.policy.input_features.items() if "image" in k],
                state_noise=spec.state_noise, state_key=spec.state_key)
    client = None
    run_id = None
    if portal:
        try:
            from rc.portal_client.client import PortalClient
            client = PortalClient.from_env()
            run_id = client.create_run(backbone=spec.backbone, params=asdict(spec), status="running").get("id")
        except Exception as exc:  # portal is optional; never block training on it
            print(f"[train] portal unavailable: {exc}")
    t0 = time.time()
    status, err = "done", None
    try:
        train(cfg)
    except Exception as exc:
        status, err = "failed", repr(exc)
        raise
    finally:
        ck = last_checkpoint(cfg.output_dir)
        result = {"output_dir": str(cfg.output_dir), "checkpoint": str(ck) if ck else None,
                  "wall_s": round(time.time() - t0, 1), "status": status, "error": err}
        (Path(cfg.output_dir) / "ghost_train_result.json").write_text(json.dumps({"spec": asdict(spec), **result}, indent=2))
        if client and run_id:
            try:
                client.update_run(run_id, status=status, checkpoint_uri=result["checkpoint"],
                                  metrics={"wall_s": result["wall_s"]}, logs_tail=err or "")
            except Exception as exc:
                print(f"[train] portal update failed: {exc}")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="act", choices=["act", "smolvla", "pi05"])
    ap.add_argument("--dataset", required=True, help="local LeRobot dataset root")
    ap.add_argument("--repo-id", default="local/ghost")
    ap.add_argument("--views", default="ghost", choices=["ghost", "raw", "auto"])
    ap.add_argument("--image-keys", default="", help="comma list of exact image feature keys (overrides --views)")
    ap.add_argument("--profile", default="", help="preset from rc.train.profiles (mac-smoke, mac-act, cloud-pi05, ...)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--chunk-size", type=int, default=30)
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--peft", action="store_true")
    ap.add_argument("--augment", action="store_true", help="image augmentation (colour jitter + small affine)")
    ap.add_argument("--view-dropout", type=float, default=0.0, help="blank one random camera in this fraction of samples")
    ap.add_argument("--state-noise", type=float, default=0.0, help="proprio noise scale (1.0 = encoder-level, see rc.train.augment)")
    ap.add_argument("--seed", type=int, default=1000, help="training seed (data order, init); change it for replicates")
    ap.add_argument("--no-portal", action="store_true")
    a = ap.parse_args()
    if a.profile:                         # preset values fill in only what the command line left at default
        from rc.train.profiles import get as get_profile
        prof = get_profile(a.profile)
        for attr, key in (("backbone", "backbone"), ("steps", "steps"), ("batch_size", "batch_size"),
                          ("chunk_size", "chunk_size"), ("peft", "use_peft"), ("num_workers", "num_workers")):
            if key in prof and getattr(a, attr) == ap.get_default(attr):
                setattr(a, attr, prof[key])
    spec = TrainSpec(backbone=a.backbone, dataset_root=a.dataset, dataset_repo_id=a.repo_id, views=a.views,
                     steps=a.steps, batch_size=a.batch_size, chunk_size=a.chunk_size, init_from=a.init_from,
                     output_dir=a.out, device=a.device, use_peft=a.peft, augment=a.augment, view_dropout=a.view_dropout,
                     state_noise=a.state_noise, seed=a.seed, num_workers=a.num_workers,
                     image_keys=[k for k in a.image_keys.split(",") if k] or None)
    print(json.dumps(run(spec, portal=not a.no_portal), indent=2))


if __name__ == "__main__":
    main()
