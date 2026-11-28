"""Perturbations and scene stress for the fastener engine, around a `TabletopCell`, for local robustness sweeps.

Self-contained (numpy, OpenCV, the engine's own model): nothing in rc/sim or the engine is edited. Two layers:

1. Scene stress (`apply_scene_stress(level)`): the rules say judged scenes "vary more than the public ranges". It
   widens the engine's public variation profile *in this process* and the registered tasks' spawns. Call it once,
   before the first reset. At level 1:
   - fixture xy ±6 cm (the engine's maximum), yaw ±25 deg;
   - tripod cameras ±3 cm / ±3 deg;
   - up to 4 clutter parts, allowed to touch task parts;
   - part spawn jitter ×2 (at most the engine's 6 cm) and yaw jitter 90 deg;
   - parts 35 % closer to their common centre.
2. Per-episode perturbations (`Perturber`), one magnitude in [0, 1] per axis, like rc/robust/battery.py:

   bad camera     blur, noise, exposure, color, jpeg (quality 70 -> 40), cam_extrinsic (tripods up to +-3 cm /
                  +-4 deg beyond their pose), wrist_mount (+-2 mm / +-1 deg), stale (repeat the previous frame for 1-3
                  steps, chance 0.3 per step), img_latency (images up to 3 steps old)
   bad robot      act_latency (each action applied up to 2 steps late), joint_bias (per-joint delta scale +-3 % and
                  noise 0.001 rad), gripper_slow (gripper command slew limited to 0.035 per step: the real 2F-140
                  takes 13-16 steps to close), gripper_offset (proprio gripper reading -0.05, as on the real gripper)
   bad physics    friction (part friction x(1 +- 0.3)), mass (x(1 +- 0.3)), com (bolt centre of mass +-5 mm along
                  its axis: real prints are wall-heavy), table_z (robot base +-1 cm against the table)

   spec = parse_spec("blur:0.5,act_latency:1")
   pert = Perturber(spec, seed)
   obs = pert.on_reset(cell, obs)          # after cell.reset: physics, camera poses (re-renders the first frame)
   obs = pert.obs(obs)                     # every observation, before it is encoded
   q = pert.jpeg_quality(default)          # JPEG quality for the request
   a = pert.action(a)                      # every action, before cell.step (None: nothing to apply this step)

Used by `tools/eval_teacher_submission.py --perturb <axis[:mag],...> --stress <level>`. Eval suite owners: the
wrapper has no dependency on the teacher.
"""
from __future__ import annotations

import dataclasses
import math
from collections import deque
from typing import Any

import numpy as np

AXES = ("blur", "noise", "exposure", "color", "jpeg", "cam_extrinsic", "wrist_mount", "stale", "img_latency",
        "act_latency", "joint_bias", "gripper_slow", "gripper_offset", "friction", "mass", "com", "table_z")
TRIPODS = ("left", "right")


def parse_spec(text: str) -> dict[str, float]:
    """'blur:0.5,act_latency' -> {'blur': 0.5, 'act_latency': 1.0}."""
    out: dict[str, float] = {}
    for item in (t.strip() for t in (text or "").split(",")):
        if not item:
            continue
        name, _, mag = item.partition(":")
        if name not in AXES:
            raise ValueError(f"unknown perturbation {name!r}; axes: {', '.join(AXES)}")
        out[name] = float(mag) if mag else 1.0
        if not 0.0 <= out[name] <= 2.0:
            raise ValueError(f"{name}: magnitude {out[name]} outside [0, 2]")
    return out


# ------------------------------------------------------------------------------------------- scene stress
def apply_scene_stress(level: float = 1.0) -> None:
    """Widen the engine's public variation and every registered task's spawns (this process only)."""
    if level <= 0:
        return
    from rc.sim.tabletop_env import _import_engine
    _import_engine()
    from rc_engine.tasks import tabletop, variation
    p = variation.PUBLIC
    variation.PUBLIC = dataclasses.replace(
        p, fixture_xy_m=min(0.06, p.fixture_xy_m + 0.02 * level), fixture_yaw_deg=min(35.0, p.fixture_yaw_deg + 10 * level),
        camera_pos_m=min(0.05, p.camera_pos_m + 0.015 * level), camera_rot_deg=p.camera_rot_deg + 1.5 * level,
        clutter_max=min(4, p.clutter_max + int(round(2 * level))), clutter_touching=True)

    def widen(task):
        parts = task.parts
        if parts:
            c = np.mean([tp.spawn.xy for tp in parts], axis=0)
            k = 1.0 - 0.35 * min(level, 1.0)
            parts = tuple(dataclasses.replace(tp, spawn=dataclasses.replace(
                tp.spawn, xy=tuple(float(v) for v in c + k * (np.asarray(tp.spawn.xy) - c)),
                jitter=tuple(min(0.06, 2.0 * j * level if level >= 1 else j * (1 + level)) for j in tp.spawn.jitter),
                yaw_jitter=max(tp.spawn.yaw_jitter, math.radians(90) * min(level, 1.0)))) for tp in parts)
        variants = tuple(widen(v) for v in task.variants)
        return dataclasses.replace(task, parts=parts, variants=variants)

    for tid in list(tabletop.TASKS):
        tabletop.TASKS[tid] = widen(tabletop.TASKS[tid])


# ------------------------------------------------------------------------------------------- per episode
class Perturber:
    def __init__(self, spec: dict[str, float], seed: int):
        self.spec = dict(spec)
        self.rng = np.random.default_rng(int(seed) * 7919 + 17)
        self._img_hist: deque = deque(maxlen=8)
        self._stale_left = 0
        self._stale_imgs: dict | None = None
        self._act_q: deque = deque()
        self._grip_cmd: float | None = None
        r = self.rng
        n = 6
        self.joint_scale = 1.0 + r.uniform(-0.03, 0.03, n) * self.m("joint_bias")
        self.color_gain = 1.0 + r.uniform(-0.15, 0.15, 3) * self.m("color")
        self.exposure = (1.0 + r.choice([-1, 1]) * 0.30 * self.m("exposure"),
                         1.0 + r.choice([-1, 1]) * 0.50 * self.m("exposure"))   # gain, gamma
        self.blur_sigma = 2.5 * self.m("blur")
        self.motion = r.random() < 0.5
        self.noise_std = 12.0 * self.m("noise")
        self.notes: dict[str, Any] = {}

    def m(self, axis: str) -> float:
        return float(self.spec.get(axis, 0.0))

    # ---------------------------------------------------------------------------------- reset
    _SAVED = ("cam_pos", "cam_quat", "geom_friction", "body_mass", "body_inertia", "body_ipos", "body_pos")

    def restore(self, cell) -> None:
        """Undo the model edits of `on_reset` (the worker's model is reused by the next episode)."""
        saved = getattr(self, "_saved", None)
        if saved:
            model = cell.env.model
            for k, v in saved.items():
                getattr(model, k)[...] = v
            self._saved = None

    def on_reset(self, cell, obs):
        env, model = cell.env, cell.env.model
        self._saved = {k: getattr(model, k).copy() for k in self._SAVED}
        r = self.rng
        changed_cams = False
        import mujoco
        if self.m("cam_extrinsic") or self.m("wrist_mount"):
            for i in range(model.ncam):
                name = model.camera(i).name
                if name in TRIPODS and self.m("cam_extrinsic"):
                    dp, dr = 0.03 * self.m("cam_extrinsic"), 4.0 * self.m("cam_extrinsic")
                elif name == "wrist" and self.m("wrist_mount"):
                    dp, dr = 0.002 * self.m("wrist_mount"), 1.0 * self.m("wrist_mount")
                else:
                    continue
                model.cam_pos[i] = model.cam_pos[i] + r.uniform(-dp, dp, 3)
                q = np.zeros(4)
                mujoco.mju_axisAngle2Quat(q, _unit(r), math.radians(r.uniform(-dr, dr)))
                out = np.zeros(4)
                mujoco.mju_mulQuat(out, q, model.cam_quat[i])
                model.cam_quat[i] = out
                changed_cams = True
        names = list(getattr(env, "part_body", {}))
        for n in names:
            b = int(env.part_body[n])
            geoms = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == b]
            if self.m("friction"):
                k = 1.0 + r.choice([-1, 1]) * 0.30 * self.m("friction")
                for g in geoms:
                    model.geom_friction[g, 0] *= k
            if self.m("mass"):
                k = 1.0 + r.uniform(-0.30, 0.30) * self.m("mass")
                model.body_mass[b] *= k
                model.body_inertia[b] *= k
            if self.m("com") and "bolt" in env._parts[n].part.part_id:
                model.body_ipos[b, 0] += r.uniform(-0.005, 0.005) * self.m("com")   # body +x: the bolt axis
        if self.m("table_z"):
            dz = r.uniform(-0.01, 0.01) * self.m("table_z")
            base = _robot_root(model)
            if base is not None:
                model.body_pos[base, 2] += dz
                self.notes["table_dz"] = dz
        if changed_cams or self.m("table_z") or self.m("com") or self.m("mass"):
            mujoco.mj_forward(model, env.data)
        if changed_cams and cell.render:
            obs = _rerender(cell, obs)
        return obs

    # ---------------------------------------------------------------------------------- observations
    def obs(self, obs):
        imgs = dict(obs.images or {})
        if imgs:
            imgs = {k: self._corrupt(v) for k, v in imgs.items()}
            self._img_hist.append(imgs)
            k = int(round(3 * self.m("img_latency")))
            if k and len(self._img_hist) > 1:
                imgs = self._img_hist[max(0, len(self._img_hist) - 1 - k)]
            if self.m("stale"):
                if self._stale_left > 0 and self._stale_imgs is not None:
                    imgs = self._stale_imgs
                    self._stale_left -= 1
                elif self.rng.random() < 0.3 * self.m("stale") and len(self._img_hist) > 1:
                    self._stale_imgs = self._img_hist[-2]
                    self._stale_left = int(self.rng.integers(1, 4)) - 1
                    imgs = self._stale_imgs
        prop = obs.proprio
        if self.m("gripper_offset"):
            prop = dataclasses.replace(prop, gripper=float(np.clip(prop.gripper - 0.05 * self.m("gripper_offset"), 0, 1)))
        return dataclasses.replace(obs, images=imgs, proprio=prop)

    def _corrupt(self, img: np.ndarray) -> np.ndarray:
        import cv2
        x = np.asarray(img).astype(np.float32)
        if self.blur_sigma > 0:
            if self.motion:
                n = max(3, int(round(4 * self.blur_sigma)) | 1)
                ker = np.zeros((n, n), np.float32)
                ker[n // 2, :] = 1.0 / n
                x = cv2.filter2D(x, -1, ker)
            else:
                x = cv2.GaussianBlur(x, (0, 0), self.blur_sigma)
        if self.m("exposure"):
            gain, gamma = self.exposure
            x = 255.0 * np.power(np.clip(x * gain / 255.0, 0, 1), gamma)
        if self.m("color"):
            x = x * self.color_gain[None, None, :]
        if self.noise_std > 0:
            x = x + self.rng.normal(0.0, self.noise_std, x.shape).astype(np.float32)
        return np.clip(x, 0, 255).astype(np.uint8)

    def jpeg_quality(self, default: int) -> int:
        return int(round(70 - 30 * self.m("jpeg"))) if self.m("jpeg") else default

    # ---------------------------------------------------------------------------------- actions
    def action(self, a):
        """The action to apply this step (latency queue, joint tracking error, gripper slew)."""
        vals = np.asarray(a.values, float).copy()
        if self.m("joint_bias"):
            vals = vals * self.joint_scale + self.rng.normal(0.0, 0.001 * self.m("joint_bias"), vals.shape)
        g = float(a.gripper)
        if self.m("gripper_slow"):
            rate = 0.1 / (1.0 + 1.86 * self.m("gripper_slow"))      # 1.0 -> 0.035 per step
            prev = g if self._grip_cmd is None else self._grip_cmd
            g = prev + float(np.clip(g - prev, -rate, rate))
            self._grip_cmd = g
        out = type(a)(vals, g)
        k = int(round(2 * self.m("act_latency")))
        if k:
            self._act_q.append(out)
            if len(self._act_q) <= k:              # the first k steps: the arm has not received anything yet
                return type(a)(np.zeros_like(vals), 1.0)
            return self._act_q.popleft()
        return out


def _unit(r) -> np.ndarray:
    v = r.normal(size=3)
    return v / np.linalg.norm(v)


def _robot_root(model) -> int | None:
    """The robot's root body (the arm's base mount), whose world position sets the table height against it."""
    try:
        b = model.body("base_link").id
    except KeyError:
        return None
    while int(model.body_parentid[b]) != 0:
        b = int(model.body_parentid[b])
    return b


def _rerender(cell, obs):
    """Re-render the current frame after a camera change (the reset's frame used the old poses)."""
    env = cell.env
    try:
        raw = env._obs()
    except TypeError:
        return obs
    new = cell._to_obs(raw, int(obs.step))
    return dataclasses.replace(obs, images=new.images)
