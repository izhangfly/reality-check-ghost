"""FakeCell: a tiny kinematic EnvAdapter for runner/policy tests before MockCell lands.

Perfect position servo on the joint command (our UR12e kinematics), a slow gripper, one cylindrical
"cup" drawn into a calibrated straight-down overhead camera (OpenCV convention), and a grasp rule:
the cup is held when the gripper closes with the palm 0.095 m above the cup centre (+-4 cm) and
within 3 cm in xy. Success (lift tasks): the held cup is 8 cm above its start. Not physics: it only
exercises the contract, chunking, safety, geom localisation and IK.
"""
from __future__ import annotations

import pickle
from typing import Any

import numpy as np

from rc.common.types import (CAMERAS, EPISODE_STEPS, HOME_Q, DRConfig, Grounding, JointDelta, ObjectState,
                             Privileged, Proprio, SimObs, StepResult, TaskSpec)

W, H = 640, 480
K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
CAM_POS = np.array([0.55, 0.0, 1.40])
# camera x -> world -y, camera y -> world -x, camera z (optical axis) -> world -z (straight down)
R_WC = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
T_WORLD_CAM = np.eye(4)
T_WORLD_CAM[:3, :3] = R_WC
T_WORLD_CAM[:3, 3] = CAM_POS
CUP_R, CUP_Z = 0.03, 0.03         # radius, centre height (table z = 0)
PALM_ABOVE = 0.095
TASKS = ("cup_lift_v0", "bench_lift_can_v0")


def calibration() -> dict[str, Any]:
    return {"overhead": {"K": K.tolist(), "T_world_cam": T_WORLD_CAM.tolist(), "w": W, "h": H, "convention": "opencv"}}


def project(p: np.ndarray) -> np.ndarray:
    pc = R_WC.T @ (np.asarray(p, dtype=float) - CAM_POS)
    return np.array([K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]])


class FakeCell:
    episode_length = EPISODE_STEPS
    cameras = CAMERAS
    task_ids = TASKS

    def __init__(self) -> None:
        from rc.policy.config import KinConfig
        from rc.policy.kin import Kinematics
        self.kin = Kinematics(kc=KinConfig())
        self._yy, self._xx = np.mgrid[0:H, 0:W]
        self.reset(TASKS[0], 0)

    # ------------------------------------------------------------------ EnvAdapter
    def reset(self, task_id: str, seed: int, dr: DRConfig | None = None) -> SimObs:
        if task_id not in TASKS:
            raise ValueError(f"FakeCell has no task {task_id!r}")
        rng = np.random.default_rng(seed)
        self.task_id = task_id
        self.q = np.array(HOME_Q, dtype=float)
        self.qd = np.zeros(6)
        self.g_cmd, self.g = 1.0, 1.0
        self.cup = np.array([rng.uniform(0.45, 0.65), rng.uniform(-0.15, 0.15), CUP_Z])
        self.cup0 = self.cup.copy()
        self.held = False
        self.t = 0
        self.success = False
        return self.observe()

    def step(self, action: JointDelta) -> StepResult:
        a = action.clipped()
        dq = np.asarray(a.values, dtype=float)
        self.q = self.q + dq
        self.qd = dq / 0.05
        self.g_cmd = a.gripper
        tcp = self.kin.fk_pos(self.q)
        in_grip = (np.linalg.norm(tcp[:2] - self.cup[:2]) < 0.03 and abs(tcp[2] - (self.cup[2] + PALM_ABOVE)) < 0.04)
        floor = 0.35 if (in_grip or self.held) else 0.0
        self.g = float(np.clip(self.g + np.clip(self.g_cmd - self.g, -0.25, 0.25), floor if self.g_cmd < 0.5 else 0.0, 1.0))
        if not self.held and in_grip and self.g_cmd < 0.5 and self.g <= 0.36:
            self.held = True
        if self.held and self.g_cmd >= 0.5:
            self.held = False
            self.cup[2] = CUP_Z
        if self.held:
            self.cup = tcp - np.array([0.0, 0.0, PALM_ABOVE])
        self.t += 1
        self.success = self.success or (self.held and self.cup[2] > self.cup0[2] + 0.08)
        return StepResult(self.observe(), bool(self.success), self.t >= self.episode_length, {})

    def observe(self) -> SimObs:
        p, R = self.kin.fk(self.q)
        from rc.policy.kin import _mat_to_quat
        img = np.full((H, W, 3), 110, np.uint8)
        m = self._cup_mask()
        img[m] = (200, 30, 30)
        grey = np.full((H, W, 3), 100, np.uint8)
        images = {"overhead": img, "left": grey, "right": grey, "wrist": grey}
        prop = Proprio(self.q.copy(), self.qd.copy(), float(self.g), p, _mat_to_quat(R))
        return SimObs(self.task_id, self.t, "lift the red cup", images, prop, {"overhead": img})

    def _cup_mask(self) -> np.ndarray:
        uv = project(self.cup)
        r_px = K[0, 0] * CUP_R / (CAM_POS[2] - self.cup[2])
        return (self._xx - uv[0]) ** 2 + (self._yy - uv[1]) ** 2 <= r_px ** 2

    def privileged(self) -> Privileged:
        spec = TaskSpec(self.task_id, "lift", "red_cup", None, "lift the red cup")
        objs = {"red_cup": ObjectState("red_cup", self.cup.copy(), np.array([1.0, 0, 0, 0]))}
        cams = {"overhead": {"K": K, "T_world_cam": T_WORLD_CAM, "w": W, "h": H, "convention": "opencv"}}
        return Privileged(objs, spec, "lifted" if self.success else "start", int(self.success) * 3,
                          {"overhead": {"red_cup": self._cup_mask()}}, {}, cams)

    def gt_grounding(self, *_: Any) -> Grounding:
        return Grounding(target={"overhead": self._cup_mask()}, target_name="red cup", source="gt")

    def snapshot(self) -> bytes:
        return pickle.dumps((self.q, self.qd, self.g_cmd, self.g, self.cup, self.cup0, self.held, self.t,
                             self.success, self.task_id))

    def restore(self, blob: bytes) -> None:
        (self.q, self.qd, self.g_cmd, self.g, self.cup, self.cup0, self.held, self.t, self.success,
         self.task_id) = pickle.loads(blob)

    def joint_command(self) -> np.ndarray:
        return self.q.copy()
