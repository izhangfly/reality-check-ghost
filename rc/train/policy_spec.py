"""Validation and normalisation for Modal policy-training specs.

The portal queue is not a shell: a policy spec must say exactly which validated LeRobot dataset to use,
which VLA backbone to train, and where the checkpoint goes. Validation happens before a worker starts a
paid Modal job, and again inside the Modal container before training.
"""
from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Any

from rc.train.profiles import get as get_profile
from rc.train.train import TrainSpec

POLICY_BACKBONES = ("smolvla", "pi05")
GPUS = ("H100", "A100", "A100-80GB", "L40S", "L4", "A10G")
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
HF_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,94}/[A-Za-z0-9][A-Za-z0-9._-]{0,94}$")

TRAIN_KEYS = set(TrainSpec.__dataclass_fields__)
MODAL_KEYS = {"num_gpus", "trainer", "profile", "dataset_hf", "dataset_volume_path", "push_to", "name", "gpu",
              "_run_key", "cache_root", "template"}
ALLOWED_KEYS = TRAIN_KEYS | MODAL_KEYS
INT_FIELDS = {"steps", "batch_size", "chunk_size", "n_action_steps", "num_workers", "save_freq", "seed",
              "lr_warmup_steps", "lr_decay_steps", "num_gpus"}
FLOAT_FIELDS = {"lr", "view_dropout", "state_noise"}
BOOL_FIELDS = {"use_peft", "augment", "gradient_checkpointing", "freeze_vision_encoder", "train_expert_only"}
STR_FIELDS = {"backbone", "dataset_repo_id", "views", "init_from", "output_dir", "device", "dtype", "tokenizer_path",
              "state_key", "action_key", "dataset_hf", "dataset_volume_path", "push_to", "name", "gpu", "profile",
              "_run_key", "cache_root", "template"}


def _fail(msg: str) -> None:
    raise ValueError(f"invalid policy training spec: {msg}")


def _repo_id(value: Any, key: str) -> str:
    if not isinstance(value, str) or not HF_REPO.match(value):
        _fail(f"{key} must be a Hugging Face repo id 'owner/name', got {value!r}")
    return value


def _plain_name(value: Any, key: str) -> str:
    if not isinstance(value, str) or not NAME.match(value):
        _fail(f"{key} must be a plain name (letters, digits, _ . -), got {value!r}")
    return value


def _volume_path(value: Any, key: str) -> str:
    """Normalise a path on the Modal volume mounted at /store; reject host/container-local paths."""
    if not isinstance(value, str) or not value.strip():
        _fail(f"{key} must be a path on the ghost-store Modal volume")
    raw = value.strip()
    p = PurePosixPath(raw)
    if p.is_absolute():
        if p == PurePosixPath("/store") or not str(p).startswith("/store/"):
            _fail(f"{key} must be relative to the Modal volume or absolute under /store, got {raw!r}")
        rel = PurePosixPath(*p.parts[2:])
    else:
        rel = p
    if not rel.parts or any(part in ("", ".", "..") for part in rel.parts):
        _fail(f"{key} must not contain empty, '.' or '..' components, got {raw!r}")
    return "/store/" + rel.as_posix()


def _cache_path(value: Any, key: str) -> str:
    """Normalise a container cache path; cache_root is ephemeral /tmp or persistent /store, never host-local."""
    if not isinstance(value, str) or not value.strip():
        _fail(f"{key} must be an absolute /tmp or /store container path")
    raw = value.strip()
    p = PurePosixPath(raw)
    if not p.is_absolute() or not (str(p).startswith("/tmp/") or str(p).startswith("/store/")):
        _fail(f"{key} must be under /tmp or /store in the Modal container, got {raw!r}")
    if any(part in ("", ".", "..") for part in p.parts):
        _fail(f"{key} must not contain empty, '.' or '..' components, got {raw!r}")
    return p.as_posix()


# TrainSpec fields whose default is None ("keep the pretrained config's value"): a validated spec carries them as None
OPTIONAL = {"lr", "lr_warmup_steps", "lr_decay_steps", "gradient_checkpointing", "freeze_vision_encoder",
            "train_expert_only", "dtype", "tokenizer_path"}


def _types(spec: dict) -> None:
    original, spec = spec, {k: v for k, v in spec.items() if not (k in OPTIONAL and v is None)}
    for key in INT_FIELDS & spec.keys():
        v = spec[key]
        if isinstance(v, bool) or not isinstance(v, int):
            _fail(f"{key} must be an integer, got {v!r}")
    for key in FLOAT_FIELDS & spec.keys():
        v = spec[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            _fail(f"{key} must be a number, got {v!r}")
    for key in BOOL_FIELDS & spec.keys():
        if not isinstance(spec[key], bool):
            _fail(f"{key} must be true/false, got {spec[key]!r}")
    for key in STR_FIELDS & spec.keys():
        if spec[key] is not None and not isinstance(spec[key], str):
            _fail(f"{key} must be a string, got {spec[key]!r}")
    if "tags" in original and not isinstance(original["tags"], dict):
        _fail("tags must be a JSON object")


def validate_policy_spec(raw: dict) -> dict:
    """Return a canonical spec for rc/train/modal_app.py, or raise ValueError with the exact problem.

    Required: backbone smolvla|pi05 and exactly one dataset source (`dataset_hf` or `dataset_volume_path`).
    Volume-relative paths are canonicalised to `/store/...`; output_dir always stays on the persistent volume.
    `profile` expands rc.train.profiles only for fields the caller did not set explicitly.
    """
    if not isinstance(raw, dict):
        _fail("spec must be a JSON object")
    unknown = sorted(set(raw) - ALLOWED_KEYS)
    if unknown:
        _fail(f"unknown keys {unknown}; allowed keys are {sorted(ALLOWED_KEYS)}")
    spec = dict(raw)
    if spec.get("trainer", "policy") != "policy":
        _fail(f"trainer must be 'policy', got {spec.get('trainer')!r}")
    _types(spec)

    profile = spec.get("profile")
    if profile:
        try:
            values = get_profile(profile)
        except KeyError as exc:
            _fail(str(exc))
        for key, value in values.items():
            spec.setdefault(key, value)

    backbone = spec.get("backbone")
    if backbone not in POLICY_BACKBONES:
        _fail(f"backbone must be one of {POLICY_BACKBONES} for Modal policy training, got {backbone!r}")

    dataset_hf = spec.get("dataset_hf") or ""
    dataset_volume = spec.get("dataset_volume_path") or ""
    if bool(dataset_hf) == bool(dataset_volume):
        _fail("set exactly one dataset source: dataset_hf or dataset_volume_path")
    if dataset_hf:
        spec["dataset_hf"] = _repo_id(dataset_hf, "dataset_hf")
    else:
        spec["dataset_volume_path"] = _volume_path(dataset_volume, "dataset_volume_path")
    if spec.get("dataset_root"):
        _fail("dataset_root is chosen inside Modal from dataset_hf/dataset_volume_path; do not set it")

    if "dataset_repo_id" not in spec or not spec["dataset_repo_id"]:
        spec["dataset_repo_id"] = dataset_hf or f"local/{PurePosixPath(spec['dataset_volume_path']).name}"
    else:
        spec["dataset_repo_id"] = _repo_id(spec["dataset_repo_id"], "dataset_repo_id")
    if spec.get("push_to"):
        spec["push_to"] = _repo_id(spec["push_to"], "push_to")
    if spec.get("init_from"):
        init = spec["init_from"]
        if init.startswith("/"):
            spec["init_from"] = _volume_path(init, "init_from")
        elif not HF_REPO.match(init):
            _fail(f"init_from must be a Hugging Face repo id or an absolute /store path, got {init!r}")

    gpu = spec.get("gpu", "H100") or "H100"
    if gpu not in GPUS:
        _fail(f"gpu must be one of {GPUS}, got {gpu!r}")
    spec["gpu"] = gpu
    spec["num_gpus"] = spec.get("num_gpus", 1)
    if not 1 <= spec["num_gpus"] <= 8:
        _fail(f"num_gpus must be 1..8, got {spec['num_gpus']}")

    name = spec.get("name")
    if not name:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        name = f"{backbone}-{stamp}-{uuid.uuid4().hex[:6]}"
    spec["name"] = _plain_name(name, "name")

    if spec.get("_run_key"):
        spec["_run_key"] = _plain_name(spec["_run_key"], "_run_key")
    if spec.get("cache_root"):
        spec["cache_root"] = _cache_path(spec["cache_root"], "cache_root")

    if spec.get("output_dir"):
        spec["output_dir"] = _volume_path(spec["output_dir"], "output_dir")
    else:
        suffix = f"__{spec['_run_key']}" if spec.get("_run_key") else ""
        spec["output_dir"] = f"/store/runs/{spec['name']}{suffix}"

    device = spec.get("device", "auto") or "auto"
    if device not in ("auto", "cuda"):
        _fail("device must be auto/cuda on Modal; the container selects cuda")
    spec["device"] = "cuda"

    if isinstance(spec.get("image_keys"), str):
        spec["image_keys"] = [k.strip() for k in spec["image_keys"].split(",") if k.strip()]
    elif spec.get("image_keys") is not None and not isinstance(spec["image_keys"], list):
        _fail("image_keys must be a list or comma-separated string")

    train_values = {k: v for k, v in spec.items() if k in TRAIN_KEYS}
    train_values["dataset_root"] = spec.get("dataset_volume_path") or "/store/datasets/hf"
    try:
        ts = TrainSpec(**train_values)
        ts.validate()
    except ValueError as exc:
        _fail(str(exc))
    for key in TRAIN_KEYS - {"dataset_root"}:
        spec[key] = getattr(ts, key)
    return spec
