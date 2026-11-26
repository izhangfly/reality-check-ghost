"""ScriptedOracle: privileged, closed-loop scripted expert implementing rc.common.types.Oracle.

Every act() re-reads the privileged state (object poses, stage), the current joint COMMAND and the
proprio, picks a skill from that state, and takes one IK step toward the skill's target. The only memory
is small timers / flags (grasp-confirm counter, release latch, regrasp count, tip push), never a
trajectory, so it can resume from any restored snapshot.
"""
from __future__ import annotations

import numpy as np

from rc.common.types import DT, EnvAdapter, JointDelta, Privileged, TaskSpec
from rc.oracle import skills
from rc.oracle.ik import MAX_STEP, Kinematics, down_frame, tool_yaw
from rc.oracle.progress import Body, on_dest, tilt_deg

GRASP_CONFIRM_MAX = 14           # steps to wait for the fingers to settle after a close command
LIFT_HEIGHT = 0.16


def _privileged(env: EnvAdapter) -> Privileged:
    try:
        return env.privileged(masks=False)       # MockCell: skip mask rendering
    except TypeError:
        return env.privileged()


def _body(o) -> Body:
    size = o.size if o.size is not None else np.array([0.035, 0.035, 0.045])
    return Body(o.name, np.asarray(o.pos, float), np.asarray(o.quat, float), np.asarray(size, float))


class ScriptedOracle:
    def __init__(self, kin: Kinematics | None = None, vmax: float = 0.40):
        self.kin = kin or Kinematics()
        self._auto_kin = kin is None          # adopt env.kinematics() on the first reset, if the env has one
        self.vmax = vmax
        self.spec: TaskSpec | None = None
        self.reset_memory()

    def reset_memory(self) -> None:
        self.close_steps = 0
        self.last_grip = 1.0
        self.confirmed = False
        self.released = False
        self.pushing = False
        self.push_steps = 0
        self.regrasps = 0
        self.was_held = False
        self.descending = False
        self.last_note = ""
        self.notes: list[str] = []

    def reset(self, env: EnvAdapter, spec: TaskSpec) -> None:
        if self._auto_kin and hasattr(env, "kinematics"):
            self.kin = env.kinematics()
            self._auto_kin = False
        self.spec = spec
        self.reset_memory()

    # ------------------------------------------------------------------ main loop
    def act(self, env: EnvAdapter) -> JointDelta:
        priv = _privileged(env)
        spec = self.spec or priv.spec
        q_cmd = np.asarray(env.joint_command(), dtype=float)
        prop = env.observe().proprio
        ctx = self._ctx(priv, prop, q_cmd)
        cmd = self._decide(spec, priv, ctx)
        self.last_note = cmd.note
        self.notes.append(cmd.note)
        dq = self._ik_step(q_cmd, ctx, cmd)
        return JointDelta(tuple(float(x) for x in dq), float(cmd.grip))

    def _ctx(self, priv: Privileged, prop, q_cmd) -> skills.Ctx:
        spec = priv.spec
        p_cmd, R_cmd = self.kin.fk(q_cmd)
        tcp_meas, _ = self.kin.fk(np.asarray(prop.joint_pos, float))   # measured fingertip TCP via FK
        target = _body(priv.objects[spec.target])
        dest = _body(priv.objects[spec.destination]) if spec.destination else None
        others = [_body(o) for n, o in priv.objects.items() if n != spec.target]
        extra = getattr(priv, "extra", None) or {}
        robot = extra.get("robot") or {}
        held = bool(robot.get("held", priv.stage in ("grasped", "lifted", "transported")))
        return skills.Ctx(
            tcp=tcp_meas, tcp_cmd=p_cmd, yaw_cmd=tool_yaw(R_cmd), gripper=float(prop.gripper),
            target=target, dest=dest, others=others, held=held, table_z=float(extra.get("table_z", 0.0)),
            rest_z=float(extra.get("target_rest_z", target.pos[2])),
            tip_dir=np.asarray(extra["tip_dir"]) if extra.get("tip_dir") else None,
        )

    def _decide(self, spec: TaskSpec, priv: Privileged, ctx: skills.Ctx) -> skills.Command:
        fam = spec.family
        if fam == "tip":
            return self._tip(ctx)
        done_like = priv.stage in ("placed", "released", "done")
        # ---- finished: let go / hold
        if fam in ("lift", "pick"):
            if ctx.held and self.confirmed:
                self.was_held = True
                return skills.lift(ctx, LIFT_HEIGHT)
        else:
            t_on = ctx.dest is not None and on_dest(self._truth_like(ctx))
            if self.released or (done_like and t_on and not ctx.held):
                self.released = True
                if ctx.gripper < 0.8 and ctx.held:
                    return skills.release(ctx)
                return skills.retreat(ctx)
            if ctx.held and self.confirmed:
                self.was_held = True
                c = skills.carry_and_place(ctx)
                if c.note == "release":
                    self.released = True
                return c
        # ---- slip / lost object while we thought we had it
        if self.confirmed and not ctx.held:
            self.confirmed = False
            self.close_steps = 0
            self.regrasps += 1
            self.descending = False
            return skills.regrasp(ctx)
        # ---- closing / grasp confirm
        if self.close_steps > 0:
            self.close_steps += 1
            settled = abs(ctx.gripper - self.last_grip) < 0.004
            self.last_grip = ctx.gripper
            if ctx.held and (settled or self.close_steps > GRASP_CONFIRM_MAX):
                self.confirmed = True
                self.close_steps = 0
                return skills.grasp(ctx)
            if (not ctx.held) and (ctx.gripper < 0.05 or self.close_steps > GRASP_CONFIRM_MAX + 6):
                # missed: open and try again
                self.close_steps = 0
                self.regrasps += 1
                return skills.regrasp(ctx)
            return skills.grasp(ctx)
        # ---- approach / descend
        if ctx.gripper < 0.85:
            # make sure the hand is open before going down on an object
            c = skills.regrasp(ctx)
            return c
        c = skills.reach(ctx, committed=self.descending)
        self.descending = c.note == "descend"
        if c.note == "descend":
            g = c.pos
            if np.linalg.norm(ctx.tcp[:2] - g[:2]) < 0.008 and abs(ctx.tcp[2] - g[2]) < 0.007:
                self.descending = False
                self.close_steps = 1
                self.last_grip = ctx.gripper
                return skills.grasp(ctx)
        return c

    def _tip(self, ctx: skills.Ctx) -> skills.Command:
        tilt = tilt_deg(ctx.target.quat)
        if tilt > 55.0 or self.push_steps > 40:
            return skills.retreat(ctx, grip=skills.CLOSED)
        cmd, self.pushing = skills.tip(ctx, self.pushing)
        if self.pushing:
            self.push_steps += 1
        return cmd

    @staticmethod
    def _truth_like(ctx: skills.Ctx):
        from rc.oracle.progress import Truth
        return Truth(family="place", tcp=ctx.tcp, gripper=ctx.gripper, gripper_cmd=1.0, target=ctx.target,
                     target_rest_z=ctx.rest_z, left_contact=ctx.held, right_contact=ctx.held, dest=ctx.dest,
                     table_z=ctx.table_z)

    # ------------------------------------------------------------------ motion
    def _ik_step(self, q_cmd: np.ndarray, ctx: skills.Ctx, cmd: skills.Command) -> np.ndarray:
        p = ctx.tcp_cmd
        delta = cmd.pos - p
        dist = float(np.linalg.norm(delta))
        step = min(cmd.speed * DT, 0.5 * dist + 0.0015, dist) if cmd.speed > 0 else 0.0
        tgt = p + (delta / dist * step if dist > 1e-9 else 0.0)
        yaw = ctx.yaw_cmd if cmd.yaw is None else cmd.yaw
        dyaw = float(np.clip(yaw - ctx.yaw_cmd, -0.15, 0.15))
        R = down_frame(ctx.yaw_cmd + dyaw)
        return self.kin.step_toward(q_cmd, tgt, R, MAX_STEP)


def rollout(env: EnvAdapter, task_id: str, seed: int, dr=None, oracle: ScriptedOracle | None = None,
            callback=None) -> dict:
    """Run one oracle episode. callback(obs, action, result, oracle) is called after every step."""
    obs = env.reset(task_id, seed, dr)
    oracle = oracle or ScriptedOracle()
    oracle.reset(env, _privileged(env).spec)
    res = None
    for _ in range(env.episode_length):
        a = oracle.act(env)
        res = env.step(a)
        if callback is not None:
            callback(obs, a, res, oracle)
        obs = res.obs
        if res.done:
            break
    return {"task_id": task_id, "seed": seed, "success": bool(res.success) if res else False,
            "steps": res.obs.step if res else 0, "regrasps": oracle.regrasps}
