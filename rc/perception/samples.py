"""Load the sim agent's sample renders ($RC_STORE/cache/samples/<task_id>_<seed>/) as synthetic.Scene.

Expected per directory: <cam>.png for overhead/left/right/wrist, goal_<cam>.png, one GT-mask .npz and
one spec .json. The loader is tolerant about npz key naming: "<cam>/<name>", "<cam>__<name>",
"<cam>:<name>", "<cam>.<name>"; goal masks as "goal_<cam>/<name>" (or "goal/<name>"). Integer label maps
("<cam>" or "<cam>_seg" with an id->name table in the spec under "seg_ids"/"ids") are expanded too.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

from rc.common.types import ObjectState, Privileged, Proprio, TaskSpec

from .synthetic import Frame, Scene

CAMS = ("overhead", "left", "right", "wrist")


def samples_root() -> Path:
    base = os.environ.get("RC_STORE") or ("/Volumes/YES/rc" if Path("/Volumes/YES").is_dir()
                                          else str(Path.home() / ".rc-store"))
    return Path(base) / "cache" / "samples"


def samples_ready() -> bool:
    return (samples_root() / "READY").exists()


def list_samples() -> list[Path]:
    root = samples_root()
    if not root.is_dir():
        return []
    return sorted(d for d in root.iterdir() if d.is_dir() and any((d / f"{c}.png").exists() for c in CAMS))


def _rgb(p: Path) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)


def _split_key(k: str) -> tuple[str, str] | None:
    for sep in ("/", "__", ":", "."):
        if sep in k:
            a, b = k.split(sep, 1)
            return a, b
    return None


def _norm_cam(c: str) -> str:
    c = c.lower()
    if c in ("top",):
        return "overhead"
    if c in ("goal", "goal_top"):
        return "goal_overhead"
    return c


def load_masks(npz_path: Path, spec: dict) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    ids = spec.get("seg_ids") or spec.get("ids") or {}
    with np.load(npz_path, allow_pickle=False) as z:
        for k in z.files:
            arr = z[k]
            sp = _split_key(k)
            if sp is not None and arr.dtype == bool or (sp is not None and arr.ndim == 2 and arr.max() <= 1):
                cam, name = sp
                out.setdefault(_norm_cam(cam), {})[name] = arr.astype(bool)
            elif arr.ndim == 2 and ids:
                cam = _norm_cam(re.sub(r"_(seg|ids|labels?)$", "", k))
                table = ids.get(cam, ids) if isinstance(ids, dict) else ids
                for i, name in (table.items() if isinstance(table, dict) else enumerate(table)):
                    m = arr == int(i)
                    if m.any() and isinstance(name, str):
                        out.setdefault(cam, {})[name] = m
            elif arr.ndim == 3 and sp is None and "names" in spec:
                cam = _norm_cam(k)
                for name, m in zip(spec["names"], arr):
                    out.setdefault(cam, {})[name] = m.astype(bool)
    return out


def load_sample(d: Path) -> Scene:
    d = Path(d)
    jsons = sorted(d.glob("*.json"))
    spec = json.loads(jsons[0].read_text()) if jsons else {}
    sp = spec.get("spec", spec)
    task_id = sp.get("task_id") or d.name.rsplit("_", 1)[0]
    seed = int(sp.get("seed", d.name.rsplit("_", 1)[-1] if d.name.rsplit("_", 1)[-1].isdigit() else 0))
    instruction = sp.get("instruction", spec.get("instruction", ""))
    ts = TaskSpec(task_id, sp.get("family", "unknown"), sp.get("target", ""), sp.get("destination"), instruction)
    images = {c: _rgb(d / f"{c}.png") for c in CAMS if (d / f"{c}.png").exists()}
    goals = {c: _rgb(d / f"goal_{c}.png") for c in CAMS if (d / f"goal_{c}.png").exists()}
    if not goals and (d / "goal.png").exists():
        goals["overhead"] = _rgb(d / "goal.png")
    npzs = sorted(d.glob("*.npz"))
    masks = load_masks(npzs[0], spec) if npzs else {}
    objs = {}
    for name, o in (spec.get("objects") or {}).items():
        if isinstance(o, dict):
            objs[name] = ObjectState(name, np.asarray(o.get("pos", [0, 0, 0]), float),
                                     np.asarray(o.get("quat", [1, 0, 0, 0]), float), None,
                                     tuple(o["color"][:3]) if o.get("color") is not None else None)
    pj = spec.get("proprio")
    proprio = Proprio.from_json(pj) if isinstance(pj, dict) else Proprio(
        np.zeros(6), np.zeros(6), 1.0, np.zeros(3), np.array([1.0, 0, 0, 0]))
    priv = Privileged(objs, ts, "start", 0, masks, {}, spec.get("cameras") or {})
    return Scene(task_id, seed, instruction, ts, goals, [Frame(0, images, proprio, priv)])
