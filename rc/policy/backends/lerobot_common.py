"""Shared loader/adapter for LeRobot 0.7.0 checkpoints (ACT, SmolVLA, PI0.5).

Loads policy + saved pre/post processors from the checkpoint dir via the policy factory, maps our
cameras onto the checkpoint's image keys, builds the state vector, runs predict_action_chunk with
seeded noise (flow models) and returns the whole chunk as absolute joint targets + gripper.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from ..util import log
from .base import Backend, Prediction

OUR_CAMERAS = ("overhead", "left", "right", "wrist")


def resolve_device(name: str) -> str:
    import torch
    name = (os.environ.get("RC_POLICY_DEVICE") or name or "auto").lower()
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        return "cpu"
    if name == "mps" and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        return "cpu"
    return name


def map_cameras(image_keys: list[str], explicit: dict[str, str], default_order: tuple[str, ...]) -> dict[str, str]:
    """checkpoint image key -> our camera. Explicit config wins, then a key ending in one of our camera
    names (e.g. observation.images.overhead), then the model's default positional order."""
    out: dict[str, str] = {}
    for key in image_keys:
        if key in explicit:
            out[key] = explicit[key]
            continue
        tail = key.rsplit(".", 1)[-1]
        for cam in OUR_CAMERAS:
            if tail == cam or tail.startswith(cam + "_") or tail.endswith("_" + cam):
                out[key] = cam
                break
    free = [c for c in default_order if c not in out.values()]
    for key in image_keys:
        if key not in out and free:
            out[key] = free.pop(0)
    return out


class LeRobotBackend(Backend):
    name = "lerobot"
    policy_type: str | None = None
    default_view_order: tuple[str, ...] = ("overhead", "left", "right", "wrist")
    flow = False                 # flow-matching model: accepts `noise` in predict_action_chunk
    uses_text = False

    # model-specific hooks ------------------------------------------------
    def configure(self, pcfg: Any, root: Path, cfg: Any) -> None:
        """Adjust the loaded PreTrainedConfig before the policy is built."""

    def preprocessor_overrides(self, pcfg: Any, root: Path, cfg: Any, device: str) -> dict[str, Any]:
        return {"device_processor": {"device": device}}

    # ---------------------------------------------------------------------
    def load(self, weights_dir: Path, device: str, cfg: Any) -> None:
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        self.cfg = cfg
        self.torch = torch
        root = (Path(weights_dir) / cfg.checkpoint).resolve()
        if not (root / "config.json").is_file():
            raise RuntimeError(f"{self.name}: no LeRobot checkpoint at {root}")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")      # never reach for the network
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        self.device = resolve_device(device)
        pcfg = PreTrainedConfig.from_pretrained(str(root))
        if self.policy_type and pcfg.type != self.policy_type:
            raise RuntimeError(f"{root} holds policy type {pcfg.type!r}, expected {self.policy_type!r}")
        pcfg.device = self.device
        self.configure(pcfg, root, cfg)
        self.policy = get_policy_class(pcfg.type).from_pretrained(str(root), config=pcfg)
        self.policy.to(self.device).eval()
        self.pre, self.post = make_pre_post_processors(
            self.policy.config, pretrained_path=str(root),
            preprocessor_overrides=self.preprocessor_overrides(pcfg, root, cfg, self.device),
            postprocessor_overrides={"device_processor": {"device": "cpu"}})
        pc = self.policy.config
        feats = pc.input_features
        self.visual = [k for k, f in feats.items() if f.type.name == "VISUAL"]
        self.state_key = next((k for k, f in feats.items() if f.type.name == "STATE"), None)
        self.state_dim = int(feats[self.state_key].shape[0]) if self.state_key else 0
        self.image_shape = {k: tuple(int(x) for x in feats[k].shape) for k in self.visual}
        self.cam_map = map_cameras(self.visual, dict(cfg.model.camera_map or {}), self.default_view_order)
        self.chunk_size = int(getattr(pc, "chunk_size", 1) or 1)
        self.max_action_dim = int(getattr(pc, "max_action_dim", 0) or 0)
        out = pc.output_features.get("action") if pc.output_features else None
        self.action_dim = int(out.shape[0]) if out is not None else 7
        log(f"{self.name}: loaded {pcfg.type} on {self.device} cams={self.cam_map} state_dim={self.state_dim} "
            f"action_dim={self.action_dim} chunk={self.chunk_size}")

    def reset(self, episode: dict) -> None:
        try:
            self.policy.reset()
        except Exception as exc:  # noqa: BLE001
            log(f"{self.name}: reset failed: {exc!r}")

    # ---------------------------------------------------------------------
    def _image(self, img: np.ndarray | None, key: str):
        torch = self.torch
        c, h, w = self.image_shape[key]
        if img is None:
            return torch.zeros(c, h, w, dtype=torch.float32)
        img = np.asarray(img, dtype=np.uint8)
        if img.shape[:2] != (h, w) and self.cfg.model.image_resize == "pillow_bilinear":
            from PIL import Image
            img = np.asarray(Image.fromarray(img).resize((w, h), Image.Resampling.BILINEAR))
        t = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float() / 255.0
        if tuple(t.shape[1:]) != (h, w):
            t = torch.nn.functional.interpolate(t[None], size=(h, w), mode="bilinear", align_corners=False)[0]
        return t

    def _state(self, batch: dict[str, Any]):
        mc = self.cfg.model
        p = batch["proprio"]
        q = np.asarray(p.joint_pos, dtype=np.float64)[:6]
        if mc.state_units == "deg":
            q = np.degrees(q)
        mode = mc.state_mode
        if mode == "auto":
            mode = {20: "proprio20", 7: "joints_gripper", 6: "joints"}.get(self.state_dim, "joints_gripper")
        if mode == "proprio20":
            v = np.concatenate([q, p.joint_vel, [p.gripper], p.ee_pos, p.ee_quat])
        elif mode == "joints":
            v = q
        else:
            v = np.r_[q, p.gripper]
        v = np.asarray(v, dtype=np.float32)
        v = np.pad(v, (0, max(0, self.state_dim - v.size)))[: self.state_dim]
        return self.torch.from_numpy(v)

    def _run(self, obs: dict[str, Any], seed: int) -> np.ndarray:
        torch = self.torch
        with torch.inference_mode():
            if self.flow:
                g = torch.Generator(device="cpu").manual_seed(int(seed))
                noise = torch.randn((1, self.chunk_size, self.max_action_dim or self.action_dim), generator=g)
                self._last_vel = None
                if getattr(self.cfg.chunk, "mode", "") == "geoaac":
                    from ..geoaac import VelocityRecorder
                    with VelocityRecorder(self.policy) as rec:
                        chunk = self.policy.predict_action_chunk(obs, noise=noise.to(self.device))
                    self._last_vel = rec.arrays(min(7, self.action_dim or 7))
                else:
                    chunk = self.policy.predict_action_chunk(obs, noise=noise.to(self.device))
            else:
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(int(seed))
                    chunk = self.policy.predict_action_chunk(obs)
            act = self.post(chunk)
        if isinstance(act, dict):
            act = act.get("action")
        a = torch.as_tensor(act).detach().float().cpu().numpy()
        while a.ndim > 2:
            a = a[0]
        if a.ndim == 1:
            a = a[None]
        return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)

    def _to_targets(self, a: np.ndarray, batch: dict[str, Any]) -> np.ndarray:
        mc = self.cfg.model
        j = a[:, :6].astype(np.float64)
        if j.shape[1] < 6:
            j = np.pad(j, ((0, 0), (0, 6 - j.shape[1])))
        if mc.action_units == "deg":
            j = np.radians(j)
        if mc.action_mode == "delta":
            j = np.asarray(batch["q_cmd"], dtype=np.float64)[:6] + np.cumsum(j, axis=0)
        gi = int(mc.gripper_index)
        if 0 <= gi < a.shape[1]:
            g = np.clip(a[:, gi], 0.0, 1.0)
        else:
            g = np.full(a.shape[0], float(mc.gripper_default))
        return np.concatenate([j, g[:, None]], axis=1)

    def predict(self, batch: dict[str, Any]) -> Prediction:
        views = batch.get("views") or {}
        frame: dict[str, Any] = {}
        missing = []
        for key in self.visual:
            cam = self.cam_map.get(key)
            img = views.get(cam) if cam else None
            if img is None:
                missing.append(cam or key)
            frame[key] = self._image(img, key)
        if missing:
            log(f"{self.name}: missing views {missing}; using black frames", key=f"{self.name}_missing", every=5.0)
        if self.state_key:
            frame[self.state_key] = self._state(batch)
        if self.uses_text:
            frame["task"] = batch.get("text") or batch.get("instruction") or "do the task"
        obs = self.pre(frame)
        a = self._run(obs, batch["seed"])
        targets = self._to_targets(a, batch)
        aux: dict[str, Any] = {}
        vel = getattr(self, "_last_vel", None)
        if vel is not None:
            from ..geoaac import geoaac_horizon
            c = self.cfg.chunk
            geo = geoaac_horizon(vel[0], targets, vel[1], horizon=16, k_min=int(c.geo_k_min), alpha=float(c.geo_alpha))
            aux["geoaac_k"] = geo["k"]
            aux["info"] = {"geoaac": {k: geo[k] for k in ("k", "k50", "k_motion")}}
        if self.flow and self.cfg.model.two_sample:
            obs2 = self.pre(frame)
            b = self._to_targets(self._run(obs2, (int(batch["seed"]) + 1) & 0xFFFFFFFF), batch)
            n = min(16, len(targets), len(b))
            aux["spread"] = float(np.mean(np.abs(targets[:n, :6] - b[:n, :6])))
        return Prediction(targets, aux)
