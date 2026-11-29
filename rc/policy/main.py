"""RCPolicy: the judged entry point (manifest entry_point "rc.policy.main:RCPolicy").

act(envelope): memo (episode_id, step) -> decode images -> GHOST ground + paint -> backend
-> chunker -> safety -> joint_delta / action_chunk JSON.

Rules this file keeps (AGENTS.md "Judged-container rules"): no network, everything from /weights
(RC_WEIGHTS_DIR overrides), imports limited to the package itself, numpy/stdlib, and pinned-image
packages loaded lazily by the configured backend. act() never raises: anything unexpected degrades
to a hold action, which is logged and memoised like any other reply.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..common.types import (CAMERA_ALIASES, EPISODE_STEPS, FASTENER_EPISODE_STEPS, HOME_Q, THIRD_PERSON, Grounding, JointDelta,
                            Proprio, chunk_to_json, decode_jpeg_b64, validate_action)
from .backends import Prediction, make_backend
from .chunker import Chunker, gripper_switch_index
from .config import PolicyConfig, load_config
from .safety import Plan, Safety
from .util import as_int_step, log, stable_seed

try:  # the pinned image ships rc_sdk; outside it a same-shaped shim keeps the package importable
    from rc_sdk.policy import Policy as _PolicyBase
except Exception:  # noqa: BLE001
    class _PolicyBase:  # type: ignore[no-redef]
        def load(self) -> None:
            raise NotImplementedError

        def act(self, obs: dict[str, Any]) -> dict[str, Any]:
            raise NotImplementedError


@dataclass
class EpisodeState:
    episode_id: Any
    q_cmd: np.ndarray | None = None
    gripper_cmd: float | None = None
    tail_start: int = 0
    tail: np.ndarray | None = None
    prev_step: int | None = None
    prev_ee: np.ndarray | None = None
    prev_gripper: float | None = None
    tcp_speed: float | None = None
    grasp_wait_step: int | None = None
    slip_count: int = 0
    slip: bool = False
    phase: str = "approach"
    goal_payload: str | dict[str, str] | None = None
    goal_img: np.ndarray | dict[str, np.ndarray] | None = None
    scratch: dict = field(default_factory=dict)     # backend-owned per-episode state
    requests: int = 0


def _episode_key(episode_id: Any) -> str:
    try:
        return json.dumps(episode_id, sort_keys=True)
    except (TypeError, ValueError):
        return repr(episode_id)


def _digest(obs: dict[str, Any]) -> str:
    """Content hash of a request, so a reused (episode_id, step) with new content is recomputed."""
    h = hashlib.blake2b(digest_size=16)
    for k in ("task_id", "instruction", "schema_version"):
        v = obs.get(k)
        h.update(f"{k}={v!s}|".encode("utf-8", "replace") if not isinstance(v, str) else (k + "=" + v + "|").encode("utf-8", "replace"))
    try:
        h.update(json.dumps(obs.get("proprio"), sort_keys=True).encode())
    except (TypeError, ValueError):
        h.update(repr(obs.get("proprio")).encode())
    for field in ("goal", "images"):
        payload = obs.get(field)
        h.update(f"|{field}:".encode())
        if isinstance(payload, dict):
            for k in sorted(payload, key=str):
                v = payload[k]
                h.update(f"|{k}:".encode())
                h.update(v.encode("utf-8", "replace") if isinstance(v, str) else repr(v).encode())
        else:
            h.update(payload.encode("utf-8", "replace") if isinstance(payload, str) else repr(payload).encode())
    return h.hexdigest()


def _finite_list(x: Any, n: int) -> list[float] | None:
    if not isinstance(x, (list, tuple)) or len(x) < n:
        return None
    try:
        out = [float(v) for v in list(x)[:n]]
    except (TypeError, ValueError):
        return None
    return out if all(math.isfinite(v) for v in out) else None


def parse_proprio(raw: Any) -> Proprio | None:
    """Tolerant proprio parse: joint_pos is required, everything else has defaults."""
    if not isinstance(raw, dict):
        return None
    q = _finite_list(raw.get("joint_pos"), 6)
    if q is None:
        return None
    qd = _finite_list(raw.get("joint_vel"), 6) or [0.0] * 6
    ee = _finite_list(raw.get("ee_pos"), 3) or [0.0, 0.0, 0.0]
    eq = _finite_list(raw.get("ee_quat"), 4) or [1.0, 0.0, 0.0, 0.0]
    try:
        g = float(raw.get("gripper", 1.0))
    except (TypeError, ValueError):
        g = 1.0
    g = float(np.clip(g, 0.0, 1.0)) if math.isfinite(g) else 1.0
    return Proprio(np.asarray(q), np.asarray(qd), g, np.asarray(ee), np.asarray(eq))


class _NoPerception:
    def __init__(self, cfg: dict | None = None) -> None:
        pass

    def reset(self, episode_id: Any) -> None:
        pass

    def ground(self, images, instruction, goal, proprio, step) -> Grounding:
        return Grounding(source="none", confidence=0.0)


def _identity_paint(images: dict[str, np.ndarray], grounding: Grounding, cfg: dict) -> dict[str, np.ndarray]:
    return dict(images)


class RCPolicy(_PolicyBase):
    """GHOST policy behind the rc_sdk Policy contract."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._loaded = False
        self.cfg: PolicyConfig | None = None
        self._memo: OrderedDict[tuple[str, int], tuple[str, dict]] = OrderedDict()
        self._episodes: OrderedDict[str, EpisodeState] = OrderedDict()
        self._perc_episode: str | None = None
        self.latencies: deque[float] = deque(maxlen=2000)
        # In-process test hook only (practice runner with sim truth). Never set in the container.
        self.grounding_override: Callable[[dict, dict[str, np.ndarray]], Grounding] | None = None

    # ================================================================== load
    def load(self) -> None:
        t0 = time.monotonic()
        cfg = load_config()
        self.cfg = cfg
        wdir = Path(cfg.weights_dir)
        log(f"load: weights={wdir} backend={cfg.backend} observation={cfg.observation} chunk={cfg.chunk.mode}")

        # perception (optional): rc.perception.api; fall back to no-op grounding + identity paint
        self._perception: Any = _NoPerception()
        self._paint: Callable = _identity_paint
        self._perception_ok = False
        pcfg = dict(cfg.perception or {})
        pcfg.setdefault("weights_dir", str(wdir))
        self._pcfg = pcfg
        want_perception = cfg.observation == "painted" or cfg.text == "grounded" or cfg.backend == "geom"
        if want_perception:
            try:
                from ..perception.api import GhostPerception, paint  # type: ignore[import-not-found]
                self._perception = GhostPerception(pcfg)
                self._paint = paint
                self._perception_ok = True
            except Exception as exc:  # noqa: BLE001
                log(f"load: perception unavailable ({type(exc).__name__}: {exc}); raw views, no grounding")
        try:
            from ..perception.parse import grounded_text, parse  # type: ignore[import-not-found]
            self._parse, self._gtext = parse, grounded_text
        except Exception:  # noqa: BLE001
            self._parse = self._gtext = None

        # kinematics for the workspace check (mujoco is in the image; skip the check without it)
        self._kin = None
        if cfg.safety.workspace:
            try:
                from .kin import Kinematics
                xml = None
                if cfg.kin.xml:
                    for base in (wdir, Path(__file__).resolve().parent / "assets"):
                        if (base / cfg.kin.xml).is_file():
                            xml = base / cfg.kin.xml
                            break
                self._kin = Kinematics(xml, cfg.kin)
            except Exception as exc:  # noqa: BLE001
                log(f"load: kinematics unavailable ({exc!r}); workspace check off")
        self.safety = Safety(cfg.safety, self._kin)
        self.chunker = Chunker(cfg.chunk)
        self._phase_head = None
        ph_dir = Path(wdir) / "phase_head"
        if (ph_dir / "phase_head.npz").is_file():
            try:
                from .phase_head import PhaseHead
                self._phase_head = PhaseHead(ph_dir)
                log(f"load: phase head from {ph_dir}")
            except Exception as exc:  # noqa: BLE001
                log(f"load: phase head unusable ({exc!r}); heuristic phases")

        self.backend = make_backend(cfg.backend)
        self.backend.load(wdir, cfg.device, cfg)
        self._loaded = True
        if cfg.warmup:
            dummy = {"episode_id": "__warmup__", "step": 0, "task_id": "warmup", "instruction": "lift the cup",
                     "images": {}, "proprio": {"joint_pos": list(HOME_Q), "gripper": 1.0}}
            self.act(dummy)
            with self._lock:
                self._memo.clear()
                self._episodes.clear()
                self.latencies.clear()
                self._perc_episode = None
        log(f"load: ready in {time.monotonic() - t0:.1f}s (perception={'on' if self._perception_ok else 'off'}, "
            f"workspace={'on' if self._kin is not None else 'off'})")

    # ================================================================== act
    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        with self._lock:
            if not self._loaded:
                self.load()
            obs = obs if isinstance(obs, dict) else {}
            ek = _episode_key(obs.get("episode_id"))
            step = as_int_step(obs.get("step"))
            key = (ek, step if step is not None else -1)
            dig = _digest(obs)
            hit = self._memo.get(key)
            if hit is not None and hit[0] == dig:
                self._memo.move_to_end(key)
                return copy.deepcopy(hit[1])
            if hit is not None:
                log(f"act: {key} re-sent with different content; recomputing", key="memo_mismatch", every=5.0)
            try:
                action = self._act(obs, ek, step, fresh_step0=hit is not None and step == 0)
                validate_action(action)
            except Exception as exc:  # noqa: BLE001  never raise out of act()
                log(f"act: degraded to hold at step {step}: {type(exc).__name__}: {exc}", key="act_err", every=1.0)
                action = self._hold(ek)
            self._memo[key] = (dig, action)
            while len(self._memo) > self.cfg.memo_size:
                self._memo.popitem(last=False)
            self.latencies.append(time.perf_counter() - t0)
            return copy.deepcopy(action)

    # ------------------------------------------------------------------ helpers
    def _hold(self, ek: str) -> dict[str, Any]:
        ep = self._episodes.get(ek)
        g = ep.gripper_cmd if ep is not None and ep.gripper_cmd is not None else 1.0
        return JointDelta((0.0,) * 6, float(g)).to_json()

    def _episode(self, obs: dict[str, Any], ek: str, step: int, force_new: bool) -> EpisodeState:
        ep = self._episodes.get(ek)
        # Step-0 retries never get here (memo), so a step-0 request for a known episode is a new
        # repetition under a reused id: start clean.
        if ep is None or force_new or (step == 0 and ep.requests > 0):
            ep = EpisodeState(obs.get("episode_id"))
            self._episodes[ek] = ep
            try:
                self.backend.reset(ep.scratch)
            except Exception as exc:  # noqa: BLE001
                log(f"act: backend reset failed: {exc!r}")
            self._perc_episode = None
        self._episodes.move_to_end(ek)
        while len(self._episodes) > self.cfg.max_episodes:
            self._episodes.popitem(last=False)
        if self._perc_episode != ek:
            try:
                self._perception.reset(obs.get("episode_id"))
            except Exception as exc:  # noqa: BLE001
                log(f"act: perception reset failed: {exc!r}")
            self._perc_episode = ek
        return ep

    def _decode_images(self, obs: dict[str, Any]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        imgs = obs.get("images")
        if not isinstance(imgs, dict):
            return out
        for k, v in imgs.items():
            cam = CAMERA_ALIASES.get(k, k)
            if not isinstance(v, str) or not v:
                continue
            try:
                arr = decode_jpeg_b64(v)
                if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 8 or arr.shape[1] < 8:
                    raise ValueError(f"shape {arr.shape}")
                out[cam] = arr
            except Exception as exc:  # noqa: BLE001
                log(f"act: camera {k!r} undecodable ({type(exc).__name__}); skipped", key=f"img_{k}", every=5.0)
        return out

    def _goal(self, ep: EpisodeState, obs: dict[str, Any]) -> np.ndarray | dict[str, np.ndarray] | None:
        payload = obs.get("goal")
        if isinstance(payload, dict):
            # Wrist goal photos are taken from a different arm pose. Only static views can be differenced.
            payload = {c: payload[c] for c in THIRD_PERSON if isinstance(payload.get(c), str) and payload[c]}
        elif not isinstance(payload, str):
            payload = None
        if payload == ep.goal_payload:
            return ep.goal_img
        ep.goal_payload = payload
        if isinstance(payload, dict):
            ep.goal_img = self._decode_images({"images": payload})
        else:
            ep.goal_img = None
            if payload:
                try:
                    ep.goal_img = decode_jpeg_b64(payload)
                except Exception as exc:  # noqa: BLE001
                    log(f"act: goal undecodable ({type(exc).__name__})", key="goal", every=5.0)
        return ep.goal_img

    def _text(self, instruction: str, grounding: Grounding | None) -> str:
        text = self._text_core(instruction, grounding)
        q = getattr(self.cfg, "text_quality", "")
        return f"{text} | quality: {q}" if q else text

    def _text_core(self, instruction: str, grounding: Grounding | None) -> str:
        if self.cfg.text != "grounded" or self._gtext is None:
            return instruction
        try:
            tgt, dst, fam = self._parse(instruction)
            if grounding is not None and grounding.target_name:
                tgt = grounding.target_name
            if grounding is not None and grounding.destination_name:
                dst = grounding.destination_name
            return self._gtext(tgt, dst, fam)
        except Exception as exc:  # noqa: BLE001
            log(f"act: grounded text failed ({exc!r}); raw instruction", key="gtext", every=10.0)
            return instruction

    # ------------------------------------------------------------------ the pipeline
    def _act(self, obs: dict[str, Any], ek: str, step: int | None, fresh_step0: bool) -> dict[str, Any]:
        cfg = self.cfg
        if step is None or step < 0:
            raise ValueError(f"bad step {obs.get('step')!r}")
        ep = self._episode(obs, ek, step, fresh_step0)
        proprio = parse_proprio(obs.get("proprio"))
        if proprio is None:
            raise ValueError("proprio.joint_pos missing or not finite")
        ep.requests += 1

        # state from the measurement
        ee = np.asarray(proprio.ee_pos, dtype=np.float64)
        ep.tcp_speed = self.chunker.tcp_speed(ep.prev_ee, ep.prev_step, ee, step)
        self.safety.observe(ep, step, proprio)

        images = self._decode_images(obs)
        instruction = obs.get("instruction") if isinstance(obs.get("instruction"), str) else ""
        task_id = obs.get("task_id") if isinstance(obs.get("task_id"), str) else ""
        goal = self._goal(ep, obs)

        # grasp-confirm hold short-circuits the model (cheap reply while the gripper settles)
        episode_steps = FASTENER_EPISODE_STEPS if obs.get("schema_version") == 3 else EPISODE_STEPS
        hold_n = self.safety.grasp_hold(ep, step, proprio, episode_steps)
        grounding: Grounding | None = None
        phase, src, aux = "gripper_event", "grasp_confirm", {}
        if hold_n:
            plan = self.safety.hold_plan(ep, hold_n)
        else:
            # GROUND + PAINT
            need_ground = self._perception_ok or self.grounding_override is not None
            views = dict(images)
            if need_ground and images:
                try:
                    if self.grounding_override is not None:
                        grounding = self.grounding_override(obs, images)
                    else:
                        grounding = self._perception.ground(images, instruction, goal, proprio, step)
                except Exception as exc:  # noqa: BLE001
                    log(f"act: grounding failed ({type(exc).__name__}: {exc})", key="ground", every=2.0)
                    grounding = ep.scratch.get("_last_grounding")
                if grounding is not None:
                    ep.scratch["_last_grounding"] = grounding
                if cfg.observation == "painted" and grounding is not None and self._perception_ok:
                    try:
                        painted = self._paint(images, grounding, self._pcfg)
                        for c in THIRD_PERSON:
                            if c in painted and painted[c] is not None:
                                views[c] = painted[c]
                        if self._pcfg.get("paint_wrist") and painted.get("wrist") is not None:
                            views["wrist_ghost"] = painted["wrist"]      # raw "wrist" stays available too
                    except Exception as exc:  # noqa: BLE001
                        log(f"act: paint failed ({type(exc).__name__}: {exc}); raw views", key="paint", every=2.0)
            batch = {
                "episode_id": obs.get("episode_id"), "step": step, "seed": stable_seed(obs.get("episode_id"), step),
                "instruction": instruction, "text": self._text(instruction, grounding), "task_id": task_id,
                "images": images, "views": views, "goal": goal, "proprio": proprio,
                "q_cmd": ep.q_cmd.copy(), "gripper_cmd": float(ep.gripper_cmd), "grounding": grounding,
                "episode": ep.scratch, "slip": ep.slip, "cfg": cfg,
            }
            pred: Prediction = self.backend.predict(batch)
            targets = np.asarray(pred.targets, dtype=np.float64)
            if targets.ndim != 2 or targets.shape[0] < 1 or targets.shape[1] < 7:
                raise ValueError(f"backend returned targets of shape {targets.shape}")
            targets = self.chunker.merge(ep, step, targets[:, :7])
            aux = pred.aux or {}
            if self._phase_head is not None and "phase" not in aux and "phase_logits" not in aux and proprio is not None:
                aux = dict(aux, phase_logits=self._phase_head.probs(proprio.vector()), phase_names=self._phase_head.stages)
            phase, src = self.chunker.phase(ep, proprio, aux, targets)
            if ep.slip and phase not in ("gripper_event",):
                phase, src = "pre_grasp", "slip"
            h = self.chunker.horizon(phase, aux, step, len(targets), episode_steps)
            k = gripper_switch_index(targets[:h], float(ep.gripper_cmd))
            if k is not None:
                h = min(h, k + 1)
            plan = self.safety.plan(ep, step, targets[:h])
            n = len(plan.actions)
            ep.tail_start, ep.tail = step + n, targets[n:].copy()
            if "close_at" in plan.info:
                ep.grasp_wait_step = plan.info["close_at"]

        # commit
        n = len(plan.actions)
        actions = plan.actions
        ep.q_cmd = np.array(ep.q_cmd, dtype=np.float64) + np.sum([a.values for a in actions], axis=0)
        ep.gripper_cmd = float(actions[-1].gripper)
        ep.prev_step, ep.prev_ee, ep.prev_gripper = step, ee, float(proprio.gripper)
        ep.phase = phase
        reply = chunk_to_json(actions)
        if cfg.debug:
            reply["_ghost"] = {"phase": phase, "src": src, "n": n, "slip": bool(ep.slip),
                               "hold": bool(plan.info.get("hold", False)), "clamped": int(plan.info.get("clamped", 0)),
                               "grounding": getattr(grounding, "source", None) if grounding is not None else None,
                               "info": aux.get("info") if isinstance(aux.get("info"), dict) else None}
        return reply

    # ------------------------------------------------------------------ introspection
    def latency_stats(self) -> dict[str, float]:
        if not self.latencies:
            return {}
        a = np.asarray(self.latencies) * 1e3
        return {"n": int(a.size), "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
                "max_ms": float(a.max())}
