"""EnvAdapter over the official Reality Check engine (rc_engine), for Saturday.

Written against the engine API visible in the organisers' rehearsal code (Nov 2026):
  env = CupsEnv(task_id, PUBLIC[task_id]); env.render = True; obs = env.reset(seed)
  obs.images["top"], obs.joint_pos/joint_vel/gripper/ee_pos/ee_quat
  res = env.step(rc_engine.schema.JointDelta(values, gripper)); res.obs / res.success / res.done
  env.data (MjData), env.target (joint command), env.cup_body / env.cup2_body / env.target_mocap / env.tip,
  env.ctrl_range, env.params.kind, env.spec.episode_length, env.step_count
Everything engine-specific is isolated here; verify each `getattr` against the real engine at kick-off and run
tests/test_sim_*.py against this adapter (RC_ENV=engine).
"""
from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

import numpy as np

from rc.common.types import (CAMERA_ALIASES, DRConfig, JointDelta, ObjectState, Privileged, Proprio, SimObs,
                             StepResult, TaskSpec)


def _engine_path() -> None:
    root = os.environ.get("RC_ENGINE")
    if root and root not in sys.path:
        sys.path.insert(0, root)


def _task_registry() -> dict:
    _engine_path()
    reg = {}
    from rc_engine.tasks import cups
    reg.update({k: (cups.CupsEnv, v) for k, v in cups.PUBLIC.items()})
    try:                                   # other families appear with the same pattern
        from rc_engine.tasks import bench
        reg.update({k: (getattr(bench, "BenchEnv"), v) for k, v in bench.PUBLIC.items()})
    except Exception:
        pass
    return reg


class RcEngineEnv:
    episode_length = 300
    cameras = ("overhead", "left", "right", "wrist")

    def __init__(self, render_size: tuple[int, int] = (320, 240)):
        self.reg = _task_registry()
        self.env = None
        self.task_id = ""
        self.spec: TaskSpec | None = None
        self.render_size = render_size
        self._renderer = None
        self._last: SimObs | None = None
        self._goal: dict[str, np.ndarray] = {}

    # -- conversion ---------------------------------------------------------------------------------
    def _obs(self, o) -> SimObs:
        imgs = {CAMERA_ALIASES.get(k, k): np.asarray(v) for k, v in o.images.items()}
        pro = Proprio(np.asarray(o.joint_pos, float), np.asarray(o.joint_vel, float), float(o.gripper),
                      np.asarray(o.ee_pos, float), np.asarray(o.ee_quat, float))
        self._last = SimObs(self.task_id, int(getattr(self.env, "step_count", 0)), self.spec.instruction, imgs, pro,
                            dict(self._goal))
        return self._last

    def _spec(self) -> TaskSpec:
        kind = str(getattr(getattr(self.env, "params", None), "kind", "unknown"))
        instr = getattr(self.env, "instruction", None) or getattr(getattr(self.env, "params", None), "instruction", "") \
            or self.task_id.replace("_v0", "").replace("_", " ")
        fam = next((f for f in ("lift", "pick", "place", "stack", "tip") if f in self.task_id or f in kind), "unknown")
        dest = "target" if getattr(self.env, "target_mocap", None) is not None else (
            "cup2" if getattr(self.env, "cup2_body", None) is not None else None)
        return TaskSpec(self.task_id, fam, "cup", dest, instr)

    # -- EnvAdapter ---------------------------------------------------------------------------------
    def reset(self, task_id: str, seed: int, dr: DRConfig | None = None) -> SimObs:
        cls, params = self.reg[task_id]
        self.env, self.task_id = cls(task_id, params), task_id
        self.env.render = True
        o = self.env.reset(seed)
        self.episode_length = int(getattr(getattr(self.env, "spec", None), "episode_length", 300))
        self.spec = self._spec()
        self._goal = self._render_goal()
        return self._obs(o)

    def step(self, action: JointDelta) -> StepResult:
        from rc_engine.schema import JointDelta as EngineDelta
        a = action.clipped()
        r = self.env.step(EngineDelta(tuple(a.values), a.gripper))
        return StepResult(self._obs(r.obs), bool(r.success), bool(r.done), {})

    def observe(self) -> SimObs:
        o = self.env.observe() if hasattr(self.env, "observe") else None
        return self._obs(o) if o is not None else self._last

    def joint_command(self) -> np.ndarray:
        return np.asarray(self.env.target, float)[:6]

    def snapshot(self) -> bytes:
        import mujoco
        m, d = self._model(), self.env.data
        st = np.zeros(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS))
        mujoco.mj_getState(m, d, st, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        extra = {k: getattr(self.env, k) for k in ("target", "step_count") if hasattr(self.env, k)}
        return pickle.dumps({"state": st, "extra": extra, "last": self._last})

    def restore(self, blob: bytes) -> None:
        import mujoco
        z = pickle.loads(blob)
        mujoco.mj_setState(self._model(), self.env.data, z["state"], mujoco.mjtState.mjSTATE_FULLPHYSICS)
        for k, v in z["extra"].items():
            setattr(self.env, k, v)
        mujoco.mj_forward(self._model(), self.env.data)
        self._last = z["last"]

    def privileged(self) -> Privileged:
        d = self.env.data
        objs = {}
        for name, attr in (("cup", "cup_body"), ("cup2", "cup2_body")):
            b = getattr(self.env, attr, None)
            if b is not None:
                objs[name] = ObjectState(name, d.xpos[b].copy(), d.xquat[b].copy())
        if getattr(self.env, "target_mocap", None) is not None:
            objs["target"] = ObjectState("target", d.mocap_pos[self.env.target_mocap].copy(), np.array([1.0, 0, 0, 0]))
        return Privileged(objs, self.spec, "start", 0, masks=self._masks())

    # -- rendering helpers --------------------------------------------------------------------------
    def _model(self):
        return getattr(self.env, "model", None) or getattr(self.env, "m", None)

    def _masks(self) -> dict:
        try:
            import mujoco
            m = self._model()
            if self._renderer is None:
                self._renderer = mujoco.Renderer(m, self.render_size[1], self.render_size[0])
            out = {}
            for cam in range(m.ncam):
                name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
                self._renderer.enable_segmentation_rendering()
                self._renderer.update_scene(self.env.data, camera=cam)
                seg = self._renderer.render()[..., 0]
                self._renderer.disable_segmentation_rendering()
                per = {}
                for oname, attr in (("cup", "cup_body"), ("cup2", "cup2_body")):
                    b = getattr(self.env, attr, None)
                    if b is not None:
                        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
                        per[oname] = np.isin(seg, geoms)
                out[CAMERA_ALIASES.get(name, name)] = per
            return out
        except Exception:
            return {}

    def _render_goal(self) -> dict:
        return {}  # fill on the day: place the cup at env.target_mocap (or on cup2) in a copy of data and render
