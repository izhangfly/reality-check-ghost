"""EnvAdapter over the official fastener engine (contestant pack `rc_engine.tasks.tabletop.TabletopEnv`).

In-process, so evaluation and data generation skip HTTP and JPEG round trips. The engine source lives outside
this repo: point `RC_ENGINE` at the pack's `engine/` folder (default `$RC_STORE/org/reality-check-contestants/engine`).

    env = TabletopCell()
    obs = env.reset("bolt_to_tray", 0)            # SimObs: wrist/left/right 640x360, goal_images["goal"] 640x480
    res = env.step(JointDelta(values, gripper))   # res.info: score (engine-v2 points), quality, doneness, ...
    pv = env.privileged(masks=True)               # part and seat poses, per-camera masks (parts, seats, robot)

Everything engine-specific stays in this file. Scores are the engine's own (`StepResult.score`), so they match
the judged scorer for the same seed and actions.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from rc.common.types import DRConfig, JointDelta, ObjectState, Privileged, Proprio, SimObs, StepResult, TaskSpec

TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
CAMS = ("wrist", "left", "right")


def engine_root() -> Path:
    root = os.environ.get("RC_ENGINE")
    if not root:
        store = os.environ.get("RC_STORE", "/Volumes/YES/rc")
        root = f"{store}/org/reality-check-contestants/engine"
    return Path(root)


def _import_engine() -> None:
    root = str(engine_root())
    if root not in sys.path:
        sys.path.insert(0, root)
    os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")


class TabletopCell:
    """EnvAdapter (rc.common.types) for the fastener tasks. One engine env per task id, built on first use."""

    episode_length = 1200
    cameras = CAMS

    def __init__(self, render: bool = True, nudge: bool = False, mask_size: tuple[int, int] = (360, 640)):
        _import_engine()
        from rc_engine.schema import JointDelta as EngineDelta
        from rc_engine.tasks.tabletop import TabletopEnv
        try:                                    # pack engine 742e99b: one 640x480 goal picture by goal id
            from rc_engine.schema import goal_image
        except ImportError:                     # real-cell engine (28 Nov, schema v3): three goal views per episode
            goal_image = None
        self._EngineEnv, self._EngineDelta, self._goal_image = TabletopEnv, EngineDelta, goal_image
        self.render = render
        self.nudge = nudge
        self.mask_size = mask_size
        self._envs: dict[str, Any] = {}
        self.env: Any = None
        self.task_id = ""
        self.seed = 0
        self._obs: SimObs | None = None
        self._goal: np.ndarray | None = None
        self._seg = None
        self.last: Any = None

    # ------------------------------------------------------------------ lifecycle
    max_envs = 2   # engine envs kept per cell. Each holds a model and renderers (~0.2-0.4 GB); an unbounded cache
                   # over 21 stand-in tasks x 3 workers filled 16 GB and rebooted Ian's Mac (28 Nov, 08:16).

    def _get(self, task_id: str):
        if task_id in self._envs:
            self._envs[task_id] = self._envs.pop(task_id)          # most recently used goes last
            return self._envs[task_id]
        while len(self._envs) >= self.max_envs:
            old_id, old = next(iter(self._envs.items()))
            del self._envs[old_id]
            if self._seg is not None and self._seg[0] is getattr(old, "model", None):
                try:
                    self._seg[1].close()
                except Exception:  # noqa: BLE001
                    pass
                self._seg = None
            if old is self.env:
                self.env = None
            try:
                old.close()
            except Exception:  # noqa: BLE001
                pass
        env = self._EngineEnv(task_id)
        env.render = self.render
        env.configure_episode("three_view", self.episode_length)
        self._envs[task_id] = env
        return env

    def reset(self, task_id: str, seed: int, dr: DRConfig | None = None, nudge: bool | None = None) -> SimObs:
        self.env = self._get(task_id)
        self.env.render = self.render
        self.task_id, self.seed = task_id, int(seed)
        want_nudge = self.nudge if nudge is None else nudge
        # the real-cell engine has no nudge option (judged scenes "vary more than the public ranges" instead)
        opts = {"nudge": True} if (want_nudge and self._goal_image is not None) else None
        raw = self.env.reset(int(seed), opts) if opts else self.env.reset(int(seed))
        self._goal = None
        self._goals: dict[str, np.ndarray] = {}
        if self.render:
            try:
                if self._goal_image is not None:
                    self._goal = np.asarray(self._goal_image(self.env.spec.goal_id()))
                else:
                    self._goals = {k: np.asarray(v) for k, v in self.env.episode_goal.frames().items()}
            except Exception:  # noqa: BLE001  the goal picture is best effort for in-process runs
                self._goal, self._goals = None, {}
        self.last = None
        self._obs = self._to_obs(raw, 0)
        return self._obs

    def step(self, action: JointDelta) -> StepResult:
        # No clipping here: the engine applies the judged boundary itself (per-joint 0.10472 / 0.15708 rad clamps,
        # 1.5 m/s TCP and elbow scaling). JointDelta.clipped() is the old 0.05 rad rehearsal limit and made every
        # in-process score slower than judging (spotted by Tejas's Claude, 28 Nov).
        vals = [float(v) if math.isfinite(float(v)) else 0.0 for v in action.values]
        grip = float(np.clip(action.gripper, 0.0, 1.0)) if math.isfinite(float(action.gripper)) else 1.0
        r = self.env.step(self._EngineDelta(vals, grip))
        self.last = r
        self._obs = self._to_obs(r.obs, int(self.env.step_count))
        info = {"score": float(r.score), "quality": float(r.quality or 0.0), "quality_limit": r.quality_limit,
                "doneness": float(r.doneness), "speed": float(r.speed)}
        if r.limits:
            info["limits"] = r.limits
        return StepResult(self._obs, bool(r.success), bool(r.done), info)

    def observe(self) -> SimObs:
        assert self._obs is not None, "reset first"
        return self._obs

    def joint_command(self) -> np.ndarray:
        return np.asarray(self.env.target, dtype=np.float64).copy()

    def snapshot(self) -> bytes:
        raise NotImplementedError("TabletopCell has no snapshot yet")

    def restore(self, blob: bytes) -> None:
        raise NotImplementedError("TabletopCell has no snapshot yet")

    def evaluation(self):
        return self.env.evaluate()

    # ------------------------------------------------------------------ conversion
    def _to_obs(self, raw, step: int) -> SimObs:
        images = {k: np.asarray(v) for k, v in (raw.images or {}).items()} if self.render else {}
        prop = Proprio(joint_pos=np.asarray(raw.joint_pos, float), joint_vel=np.asarray(raw.joint_vel, float),
                       gripper=float(raw.gripper), ee_pos=np.asarray(raw.ee_pos, float),
                       ee_quat=np.asarray(raw.ee_quat, float))
        ep = self.env.episode
        instr = getattr(ep, "instruction", "") or ""
        goals = {"goal": self._goal} if self._goal is not None else dict(getattr(self, "_goals", {}) or {})
        return SimObs(task_id=self.task_id, step=step, instruction=instr, images=images, proprio=prop,
                      goal_images=goals)

    # ------------------------------------------------------------------ simulator truth
    def goals(self) -> list[tuple[str, str]]:
        """(part, seat) per goal of the current scene, in the task's order."""
        return [(g.part, g.seat) for g in self.env.task.goals]

    def privileged(self, masks: bool = True) -> Privileged:
        env = self.env
        objects: dict[str, ObjectState] = {}
        for name in env.part_body:
            p, q = env.part_pose(name)
            p = np.asarray(p, float)
            if p[2] < -0.1:                      # parked clutter below the table: not in this episode
                continue
            objects[name] = ObjectState(name, p, np.asarray(q, float))
        for sid, s in env.seats.items():
            objects[f"seat:{sid}"] = ObjectState(f"seat:{sid}", np.array([s.xy[0], s.xy[1], s.top_z]),
                                                 np.array([math.cos(s.yaw / 2), 0, 0, math.sin(s.yaw / 2)]))
        goals = self.goals()
        part, seat = goals[0] if goals else ("", "")
        spec = TaskSpec(self.task_id, "fastener", part, f"seat:{seat}" if seat else None,
                        self._obs.instruction if self._obs else "")
        ev = env.evaluate()
        met = sum(bool(g.met) for g in ev.goals)
        cams = {c: self._camera(c) for c in CAMS}
        pv = Privileged(objects=objects, spec=spec, stage="done" if ev.success_now else f"goals_met_{met}",
                        stage_index=met, masks={}, cameras=cams,
                        extra={"goals": goals, "materials": dict(getattr(env, "materials", {})), "seats": env.seats,
                               "evaluation": ev, "active_clutter": tuple(env.active_clutter)})
        if masks:
            pv.masks = self.masks()
        return pv

    def _camera(self, cam: str) -> dict[str, Any]:
        m, d = self.env.model, self.env.data
        i = m.camera(cam).id
        h, w = self.mask_size
        f = 0.5 * h / math.tan(math.radians(float(m.cam_fovy[i])) / 2)
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
        T = np.eye(4)
        T[:3, :3] = np.asarray(d.cam_xmat[i]).reshape(3, 3)
        T[:3, 3] = d.cam_xpos[i]
        return {"K": K, "T_world_cam": T, "w": w, "h": h, "convention": "mujoco (x right, y up, looks along -z)"}

    def project(self, cam: str, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points (N,3) -> pixel (N,2) and in-front flag, for camera `cam` at mask_size."""
        c = self._camera(cam)
        R, t = c["T_world_cam"][:3, :3], c["T_world_cam"][:3, 3]
        pc = (np.asarray(pts, float) - t) @ R
        z = -pc[:, 2]
        f = c["K"][0, 0]
        u = c["w"] / 2 + f * pc[:, 0] / np.maximum(z, 1e-6)
        v = c["h"] / 2 - f * pc[:, 1] / np.maximum(z, 1e-6)
        return np.stack([u, v], 1), z > 1e-3

    def _seat_outline(self, s) -> np.ndarray:
        """World polygon of a seat's mouth: tray rectangle, hex pocket, or hole circle (with chamfer)."""
        if s.kind == "tray":
            hx, hy = s.half
            loc = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
            z = s.top_z
        elif s.kind == "hex_pocket":
            r = s.apothem / math.cos(math.pi / 6) + s.chamfer
            loc = [(r * math.cos(s.flat_normal_yaw - s.yaw + math.pi / 6 + k * math.pi / 3),
                    r * math.sin(s.flat_normal_yaw - s.yaw + math.pi / 6 + k * math.pi / 3)) for k in range(6)]
            z = s.top_z
        else:
            r = s.radius + s.chamfer
            loc = [(r * math.cos(a), r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
            z = s.top_z
        return np.array([[*s.world(p), z] for p in loc])

    def masks(self, cams: tuple[str, ...] | list[str] | None = None, names=None,
              shared_renderer: bool = False) -> dict[str, dict[str, np.ndarray]]:
        """cam -> name -> HxW bool. Names: every active part, "seat:<id>" for every seat, "fixture", "robot".

        Defaults (cams=None, names=None, shared_renderer=False) are the original behaviour. Optional, for data
        generation: `cams` limits the cameras rendered, `names` limits the masks built (any of "robot", "fixture",
        "seat:<id>", part names; parts must still be active), and `shared_renderer=True` segments with the
        engine's own renderer of this size (e._renderer) instead of a second mujoco.Renderer (one GL context
        fewer per model; RGB rendering on that renderer is unchanged afterwards)."""
        import mujoco
        env, m = self.env, self.env.model
        h, w = self.mask_size
        cams = CAMS if cams is None else tuple(cams)
        want = None if names is None else set(names)
        if shared_renderer:
            r = env._renderer(w, h)
            r.enable_segmentation_rendering()
            try:
                return self._segment(r, *self._seg_bodies(), cams, want)
            finally:
                r.disable_segmentation_rendering()
        if self._seg is None or self._seg[0] is not m:
            r = mujoco.Renderer(m, h, w)
            r.enable_segmentation_rendering()
            self._seg = (m, r, *self._seg_bodies())
        _, r, robot_bodies, fixture_body = self._seg
        return self._segment(r, robot_bodies, fixture_body, cams, want)

    def _seg_bodies(self) -> tuple[set[int], int]:
        """(robot body ids, fixture body id) of the current engine model (cached per model)."""
        env, m = self.env, self.env.model
        cached = getattr(self, "_seg_bodies_cache", None)
        if cached is not None and cached[0] is m:
            return cached[1]
        root = int(m.body_rootid[m.site_bodyid[env.tip]])
        robot_bodies = {b for b in range(m.nbody) if int(m.body_rootid[b]) == root and b != 0}
        fixture_body = int(m.body(getattr(sys.modules[type(env).__module__], "FIXTURE_BODY", "fixture")).id)
        self._seg_bodies_cache = (m, (robot_bodies, fixture_body))
        return robot_bodies, fixture_body

    def _segment(self, r, robot_bodies, fixture_body, cams, want) -> dict[str, dict[str, np.ndarray]]:
        import cv2
        import mujoco
        env, m = self.env, self.env.model
        h, w = self.mask_size
        body_of_geom = np.asarray(m.geom_bodyid)
        active = [n for n in env.part_body if env.part_pose(n)[0][2] > -0.1]
        out: dict[str, dict[str, np.ndarray]] = {}
        for cam in cams:
            r.update_scene(env.data, camera=cam)
            seg = r.render()
            gid = seg[..., 0].astype(np.int64)
            is_geom = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (gid >= 0)
            body = np.where(is_geom, body_of_geom[np.clip(gid, 0, m.ngeom - 1)], -1)
            cm: dict[str, np.ndarray] = {}
            if want is None or "robot" in want:
                cm["robot"] = np.isin(body, list(robot_bodies))
            if want is None or "fixture" in want:
                cm["fixture"] = body == fixture_body
            for n in active:
                if want is None or n in want:
                    cm[n] = body == env.part_body[n]
            for sid, s in env.seats.items():
                if want is not None and f"seat:{sid}" not in want:
                    continue
                uv, ok = self.project(cam, self._seat_outline(s))
                mk = np.zeros((h, w), np.uint8)
                if ok.all():
                    cv2.fillPoly(mk, [np.round(uv).astype(np.int32)], 1)
                cm[f"seat:{sid}"] = mk.astype(bool)
            out[cam] = cm
        return out
