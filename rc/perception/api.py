"""Public API of GHOST perception. The policy and the flywheel import exactly these names:

    from rc.perception.api import GhostPerception, paint, default_cfg

    perc = GhostPerception(cfg)              # cfg["backend"] in {"sam3", "gt", "color"}
    perc.reset(episode_id)
    g = perc.ground(images, instruction, goal, proprio, step, privileged=None)   # -> Grounding
    views = paint(images, g, cfg)            # new images; wrist passes through raw

Timing policy (docs/GHOST.md 2.1): full grounding at step 0, on gripper events (close/open detected from
proprio, fired once the gripper settles) and every cfg["reground_every"] steps; in between, masks are
propagated cheaply (static masks fixed; robot by change detection; grasped target follows the gripper).
Calls may skip steps (action chunking): propagation uses the step gap. Results are memoised per
(episode, step, image fingerprint), so repeated calls for the same request return the same Grounding.
"""
from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace

import numpy as np

from rc.common.types import THIRD_PERSON, Grounding, Privileged, Proprio

from .augment import augment_grounding  # noqa: F401  (re-export for convenience)
from .backends import make_backend
from .config import default_cfg, merge_cfg
from .ground import CamPropagator, full_ground, robot_mask, target_touches_robot
from .paint import paint
from .parse import Parsed, grounded_text as _grounded_text, parse_instruction

__all__ = ["GhostPerception", "paint", "default_cfg", "augment_grounding", "grounded_text"]


@dataclass
class _Episode:
    episode_id: str
    instruction: str = ""
    parsed: Parsed | None = None
    last_step: int = -1
    last_full_step: int = -10 ** 9
    grounding: Grounding | None = None
    full_info: dict | None = None
    goal_camera: str | None = None
    goal_image: np.ndarray | None = None
    goal_cache: dict = field(default_factory=dict)
    props: dict = field(default_factory=dict)
    g_prev: float | None = None
    g_open_ref: float = 1.0
    g_closed_min: float = 0.0
    closed: bool = False
    pending: tuple[int, str] | None = None
    grasped: bool = False
    searching: bool = False
    search_n: int = 0                 # searches since the target was last seen (for back-off)
    fp0: bytes | None = None
    memo: OrderedDict = field(default_factory=OrderedDict)
    log: list = field(default_factory=list)


def _fingerprint(images: dict[str, np.ndarray]) -> bytes:
    parts = []
    for c in sorted(images):
        a = np.asarray(images[c])
        parts.append(a[::32, ::32].tobytes())
    return b"".join(parts)


class GhostPerception:
    def __init__(self, cfg: dict | None = None):
        self.cfg = merge_cfg(cfg)
        self._backend = None
        self._ep: _Episode | None = None
        self._n_auto = 0
        self.last_info: dict = {}
        self.last_full_info: dict = {}

    # ------------------------------------------------------------------ plumbing
    @property
    def backend(self):
        if self._backend is None:
            self._backend = make_backend(self.cfg)
        return self._backend

    def reset(self, episode_id: str) -> None:
        self._ep = _Episode(str(episode_id))

    @property
    def episode(self) -> _Episode | None:
        return self._ep

    def grounded_text(self) -> str:
        ep = self._ep
        if ep is None or ep.parsed is None:
            return ""
        g = ep.grounding
        t = (g.target_name if g else "") or ep.parsed.target.text
        d = (g.destination_name if g else "") or (ep.parsed.destination.text if ep.parsed.destination else None)
        return _grounded_text(t, d, ep.parsed.family)

    # ------------------------------------------------------------------ gripper events
    def _gripper_event(self, ep: _Episode, proprio: Proprio | None, step: int, gap: int) -> str | None:
        if proprio is None:
            return None
        g = float(proprio.gripper)
        cfg = self.cfg
        if ep.g_prev is None:
            ep.g_prev, ep.g_open_ref, ep.g_closed_min = g, g, g
            return None
        d = cfg["gripper_close_delta"]
        if not ep.closed:
            ep.g_open_ref = max(ep.g_open_ref, g)
            if g < ep.g_open_ref - d:
                ep.closed, ep.g_closed_min, ep.pending = True, g, (step, "close")
        else:
            ep.g_closed_min = min(ep.g_closed_min, g)
            if g > ep.g_closed_min + d:
                ep.closed, ep.g_open_ref, ep.pending = False, g, (step, "open")
        fire = None
        if ep.pending is not None:
            settled = abs(g - ep.g_prev) < cfg["gripper_settle"]
            waited = step - ep.pending[0]
            if settled or waited >= cfg["gripper_event_timeout"] or gap >= cfg["gripper_event_timeout"]:
                fire = ep.pending[1]
                ep.pending = None
        ep.g_prev = g
        return fire

    # ------------------------------------------------------------------ main entry
    def ground(self, images: dict[str, np.ndarray], instruction: str, goal: np.ndarray | dict[str, np.ndarray] | None,
               proprio: Proprio | None, step: int, privileged: Privileged | None = None) -> Grounding:
        t0 = time.perf_counter()
        step = int(step)
        cams = [c for c in THIRD_PERSON if c in images]
        imgs = {c: np.asarray(images[c]) for c in cams}
        fp = _fingerprint(imgs)
        ep = self._ep
        new_episode = ep is None or step < ep.last_step or (step == 0 and ep.fp0 is not None and fp != ep.fp0)
        if new_episode:
            self._n_auto += 1
            self.reset(ep.episode_id + f"#{self._n_auto}" if ep is not None else f"auto-{self._n_auto}")
            ep = self._ep
        # Legacy single photos use the overhead camera. The v3 cell supplies named fixed side views.
        goal_views = goal if isinstance(goal, dict) else {"overhead": goal}
        camera = next((c for c in cams if goal_views.get(c) is not None), None)
        image = goal_views.get(camera)
        if (ep.goal_camera != camera or
                (ep.goal_image is not image and not np.array_equal(ep.goal_image, image))):
            ep.goal_image, ep.goal_camera = image, camera
            ep.goal_cache.clear()
            ep.memo.clear()
            ep.grounding = None
        key = (step, fp)
        if key in ep.memo:
            self.last_info = {"step": step, "reason": "memo", "latency_s": time.perf_counter() - t0}
            return ep.memo[key]
        if step == 0:
            ep.fp0 = fp
        if ep.parsed is None or instruction != ep.instruction:
            ep.instruction, ep.parsed = instruction, parse_instruction(instruction)
            ep.grounding = None                          # instruction changed: start over
        gap = step - ep.last_step if ep.last_step >= 0 else 1

        reason = None
        event = self._gripper_event(ep, proprio, step, gap)
        if ep.grounding is None:
            reason = "init"
        elif event is not None:
            reason = f"gripper_{event}"
        elif (ep.searching and not ep.grasped and step - ep.last_full_step
              >= self.cfg["search_every"] * 2 ** min(ep.search_n, self.cfg.get("search_backoff_max", 3))):
            reason = "search"                            # 4, 8, 16, 32... steps apart: bounded cost on a GPU
        elif step - ep.last_full_step >= self.cfg["reground_every"]:
            reason = "periodic"
        elif self.cfg["backend"] == "gt" and self.cfg.get("gt_full_every_step", True) and privileged is not None:
            reason = "gt_step"
        elif set(cams) != set(ep.props):
            reason = "cams_changed"

        if reason is not None:
            g = self._full(ep, imgs, image, privileged, step, reason)
        else:
            g = self._propagate(ep, imgs, step)
        ep.last_step = step
        ep.grounding = g
        if self.cfg.get("paint_wrist") and images.get("wrist") is not None:
            g = self._wrist(ep, g, np.asarray(images["wrist"]), privileged)
        ep.memo[key] = g
        while len(ep.memo) > self.cfg["memo_size"]:
            ep.memo.popitem(last=False)
        dt = time.perf_counter() - t0
        self.last_info = {"step": step, "reason": reason or "prop", "latency_s": dt, "grasped": ep.grasped,
                          "source": g.source, "confidence": g.confidence}
        ep.log.append((step, reason or "prop", round(dt, 4)))
        return g

    # ------------------------------------------------------------------ full / propagate
    def _full(self, ep: _Episode, imgs, goal, privileged, step, reason) -> Grounding:
        prev = ep.grounding if reason != "init" else None
        tracking = prev is not None and any(m is not None and m.any() for m in prev.target.values())
        # robot hint: change-detection robot mask, used where the segmenter finds no robot
        hint = {}
        for c, img in imgs.items():
            pr = ep.props.get(c)
            if pr is not None and pr.ready:
                hint[c], _ = pr.step_to(img, step, ep.grasped)
        res = full_ground(self.backend, imgs, ep.parsed, goal, self.cfg, privileged, ep.goal_cache,
                          prev=prev if tracking else None, prev_info=ep.full_info if tracking else None,
                          robot_hint=hint or None, goal_camera=ep.goal_camera)
        g = res.grounding
        if reason == "gripper_close":
            any_robot = any(r.any() for r in g.robot.values())
            ep.grasped = target_touches_robot(g, self.cfg["grasp_touch_px"]) if any_robot else True
        elif reason == "gripper_open":
            ep.grasped = False
        for c, img in imgs.items():
            pr = ep.props.get(c) or CamPropagator(self.cfg)
            pr.reset_ref(img, g.robot.get(c, np.zeros(img.shape[:2], bool)),
                         g.target.get(c, np.zeros(img.shape[:2], bool)), ep.grasped, step)
            ep.props[c] = pr
        for c in list(ep.props):
            if c not in imgs:
                del ep.props[c]
        if not tracking:
            ep.full_info = res.info
        ep.searching = not any(m is not None and m.any() for m in g.target.values())
        ep.search_n = ep.search_n + 1 if (ep.searching and reason == "search") else (ep.search_n if ep.searching else 0)
        ep.last_full_step = step
        timing = getattr(self.backend, "last_timing", {})
        self.last_full_info = dict(res.info, reason=reason, backend_timing=timing)
        return g

    def _wrist(self, ep: _Episode, g: Grounding, img: np.ndarray, privileged) -> Grounding:
        """Wrist masks for cfg["paint_wrist"]: the target and destination the third-person grounding resolved,
        plus the gripper, segmented in the wrist image every call (the camera moves with the arm, so nothing
        is propagated). No ghost here. Returns a copy; the episode's own grounding stays third-person only."""
        hw = img.shape[:2]
        t = g.target_name or (ep.parsed.target.text if ep.parsed else "")
        d = g.destination_name or (ep.parsed.destination.text if ep.parsed and ep.parsed.destination else "")
        prompts = [p for p in dict.fromkeys([t, d, *self.cfg["robot_prompts"]]) if p]
        try:
            seg = self.backend.segment({"wrist": img}, prompts, privileged).get("wrist", {})
        except Exception:  # noqa: BLE001  (a failed wrist call must not cost the third-person views)
            seg = {}

        def top(p: str) -> np.ndarray:
            insts = [i for i in seg.get(p, []) if i.score >= self.cfg["text_min_score"]] if p else []
            return max(insts, key=lambda i: (i.score, i.area)).mask if insts else np.zeros(hw, bool)

        out = replace(g, target=dict(g.target), destination=dict(g.destination), robot=dict(g.robot))
        out.target["wrist"] = top(t)
        if d:
            out.destination["wrist"] = top(d)
        out.robot["wrist"] = robot_mask(seg, hw, self.cfg) if seg else np.zeros(hw, bool)
        return out

    def _propagate(self, ep: _Episode, imgs, step) -> Grounding:
        prev = ep.grounding
        g = replace(prev, target=dict(prev.target), robot=dict(prev.robot))
        for c, img in imgs.items():
            robot, tgt = ep.props[c].step_to(img, step, ep.grasped)
            g.robot[c] = robot
            if ep.grasped:
                g.target[c] = tgt
        base = prev.source.split("+prop")[0]
        g.source = base + "+prop"
        return g


def grounded_text(target: str, destination: str | None, family: str) -> str:
    return _grounded_text(target, destination, family)
