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
        m = self._model()
        name = lambda b: m.body(int(b)).name                                         # noqa: E731
        tgt = name(self.env.cup_body) if getattr(self.env, "cup_body", None) is not None else "cup"
        dest = None
        if getattr(self.env, "cup2_body", None) is not None:
            dest = name(self.env.cup2_body)
        elif getattr(self.env, "target_mocap", None) is not None:
            dest = name(int(np.flatnonzero(m.body_mocapid == self.env.target_mocap)[0]))   # mocap id -> body
        return TaskSpec(self.task_id, fam, tgt, dest, instr)

    def kinematics(self):
        """IK/FK on the ENGINE's own arm and gripper (UR12e + 2F-140), not MockCell's 2F-85 default. The
        scripted expert picks this up automatically (ScriptedOracle.reset)."""
        from rc.oracle.ik import Kinematics
        if not self._tcp_site:
            raise RuntimeError("no gripper TCP site found in the engine model: set RC_ENGINE_TCP_SITE")
        return Kinematics(self._model(), site=self._tcp_site)

    def _find_site(self, words: tuple[str, ...]) -> str | None:
        m = self._model()
        for i in range(m.nsite):
            n = m.site(i).name
            if any(w in n.lower() for w in words):
                return n
        return None

    # -- EnvAdapter ---------------------------------------------------------------------------------
    def reset(self, task_id: str, seed: int, dr: DRConfig | None = None) -> SimObs:
        cls, params = self.reg[task_id]
        self.env, self.task_id = cls(task_id, params), task_id
        self.env.render = True
        o = self.env.reset(seed)
        self.episode_length = int(getattr(getattr(self.env, "spec", None), "episode_length", 300))
        self.spec = self._spec()
        from rc.sim.mj_introspect import MjIntrospect
        named = [n for n in (self.spec.target, self.spec.destination) if n]
        free = [self._model().body(int(self._model().jnt_bodyid[j])).name for j in range(self._model().njnt)
                if self._model().jnt_type[j] == 0]                       # mjJNT_FREE
        self.mi = MjIntrospect(self._model(), self.env.data, object_bodies=list(dict.fromkeys(free + named)),
                               robot_root=os.environ.get("RC_ENGINE_ROBOT_ROOT") or None)
        self._tcp_site = os.environ.get("RC_ENGINE_TCP_SITE") or self._find_site(("tcp", "pinch", "grasp"))
        self._rest_z = float(self.mi.body(self.spec.target).pos[2])
        self._table_z = float(os.environ.get("RC_ENGINE_TABLE_Z", "nan"))
        if self._table_z != self._table_z:                                     # NaN: find it
            self._table_z = self.mi.table_top(default=0.0)
        self._grip_cmd, self._latched = 1.0, False
        self._goal = self._render_goal(o)
        return self._obs(o)

    def step(self, action: JointDelta) -> StepResult:
        from rc_engine.schema import JointDelta as EngineDelta
        a = action.clipped()
        r = self.env.step(EngineDelta(tuple(a.values), a.gripper))
        self._grip_cmd = float(a.gripper)
        self._latched = self._latched or bool(r.success)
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

    def privileged(self, masks: bool = True) -> Privileged:
        """Sim truth for the oracle, factory, flywheel and GT painting, derived generically (rc.sim.mj_introspect)."""
        mi, spec = self.mi, self.spec
        objs = {}
        for n in mi.objects:
            if not mi.in_workspace(n) and n not in (spec.target, spec.destination):
                continue
            b = mi.body(n)
            objs[n] = ObjectState(n, b.pos, b.quat, b.size, tuple(float(x) for x in mi.objects[n].rgba[:3]))
        o = self._last
        grip = float(o.proprio.gripper) if o is not None else 1.0
        tip_dir = getattr(self.env, "tip_dir", None)
        truth = mi.truth(spec.family, spec.target, spec.destination, grip, self._grip_cmd, self._rest_z,
                         table_z=self._table_z, tcp_site=self._tcp_site,
                         tip_dir=np.asarray(tip_dir, float) if tip_dir is not None else None)
        st, si = mi.stage(truth, success_latched=self._latched)
        m = self._model()
        cams = {}
        for i in range(m.ncam):
            short = m.camera(i).name.split("/")[-1]                                # "gripper/wrist" -> "wrist"
            cams[CAMERA_ALIASES.get(short, short)] = i
        mk = mi.masks(cams, self.render_size[1], self.render_size[0]) if masks else {}
        # the same `extra` keys MockCell provides: the scripted expert reads held / rest height / table / tip
        extra = {
            "target_rest_z": self._rest_z, "table_z": self._table_z,
            "tip_dir": list(np.asarray(tip_dir, float)) if tip_dir is not None else None,
            "success": self._latched, "tcp_site": self._tcp_site,
            "robot": {"q_cmd": self.joint_command(), "tcp_pos": truth.tcp, "gripper": truth.gripper,
                      "gripper_cmd": self._grip_cmd, "held": truth.held, "left_contact": truth.left_contact,
                      "right_contact": truth.right_contact},
        }
        return Privileged(objs, spec, st, si, masks=mk, extra=extra)

    # -- rendering helpers --------------------------------------------------------------------------
    def _model(self):
        return getattr(self.env, "model", None) or getattr(self.env, "m", None)

    def _render_goal(self, o=None) -> dict:
        """Goal images: use the engine's own if it provides them (obs.goal_images / env.goal_image), otherwise
        none, and GHOST synthesises the ghost from the instruction. Rendering our own needs the engine's goal
        poses: once known, pass them to self.mi.goal_scene(...)."""
        g = getattr(o, "goal_images", None) or {}
        if not g and getattr(self.env, "goal_image", None) is not None:
            g = {"overhead": np.asarray(self.env.goal_image)}
        return {CAMERA_ALIASES.get(k, k): np.asarray(v) for k, v in g.items()}
