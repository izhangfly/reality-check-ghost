from types import SimpleNamespace

import numpy as np

from rc.common.types import TASK_IDS, JointDelta as RcDelta

PUBLIC = {t: SimpleNamespace(kind=t.split("_")[1] if t.startswith("cup_") else "bench") for t in TASK_IDS}
_MC = None


def _mockcell():
    global _MC
    if _MC is None:
        from rc.sim.mockcell import MockCell
        _MC = MockCell()
    return _MC


class _Obs:
    def __init__(self, o):
        self.images = {("top" if k == "overhead" else k): v for k, v in o.images.items()}
        p = o.proprio
        self.joint_pos, self.joint_vel, self.gripper, self.ee_pos, self.ee_quat = (
            p.joint_pos, p.joint_vel, p.gripper, p.ee_pos, p.ee_quat)


class CupsEnv:
    def __init__(self, task_id, params):
        self.task_id, self.params = task_id, params
        self.render = False
        self.mc = _mockcell()
        self.spec = SimpleNamespace(episode_length=300)
        self.step_count = 0

    @property
    def data(self):
        return self.mc.data

    @property
    def model(self):
        return self.mc.model

    @property
    def target(self):
        return self.mc.q_cmd

    @target.setter
    def target(self, v):
        self.mc.q_cmd[:] = v

    def reset(self, seed):
        o = self.mc.reset(self.task_id, seed)
        sp = self.mc.privileged(masks=False).spec
        m = self.mc.model
        self.instruction = sp.instruction
        self.cup_body = m.body(sp.target).id
        self.cup2_body = m.body(sp.destination).id if sp.destination else None
        self.target_mocap = None
        self.goal_image = self.mc.goal_images.get("overhead")
        self.tip_dir = self.mc.ep.tip_dir
        self.step_count = 0
        return _Obs(o)

    def observe(self):
        return _Obs(self.mc.observe())

    def step(self, a):
        r = self.mc.step(RcDelta(tuple(a.values), float(a.gripper)))
        self.step_count += 1
        return SimpleNamespace(obs=_Obs(r.obs), success=r.success, done=r.done)
