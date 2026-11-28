"""Everything engine-specific the fastener teacher needs, in one place.

The teacher (`fastener_teacher.py`) reads true state from the in-process engine (`TabletopCell.env`, a
`rc_engine.tasks.tabletop.TabletopEnv`). This module is the only place that touches the engine's internals,
so a new engine (kick-off: grey parts, fixture rotated -90 deg, base-frame observations) means re-checking the
names and constants here, not the skills.

What adapts by itself: the fixture pose and seats (read from `env.seats` every episode), part poses and sizes
(from `env._parts`), gripper pad geometry (measured from the model's pad geoms), the arm kinematics (MuJoCo on a
scratch copy of the engine model), and the table height (`TABLE_Z`, the only frame constant: the v3-cell engine
puts the table at z = -0.187 in the base frame; re-check it there).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

# ---------------------------------------------------------------- frame and limits (re-check on a new engine)
TABLE_Z = 0.0                    # table top in the engine's world frame (v3-cell engine: -0.187 in base frame)
ARM_DOF = 6                      # arm joints are qpos[0:6] and dof[0:6]
STEP_LIMIT = np.array([0.10472, 0.10472, 0.15708, 0.15708, 0.15708, 0.15708])  # rad per 20 Hz step (RULES)
STEP_SAFE = 0.92 * STEP_LIMIT    # stay clear of the clamp (float32 margin)
TCP_SPEED_LIMIT = 1.5            # m/s, the engine scales steps above this
CONTROL_DT = 0.05
PAD_GEOMS = ("gripper/right_pad1", "gripper/left_pad1")
SITE = "gripperframe"

# Seat kinds as the engine names them.
TRAY, HOLE, POCKET = "tray", "hole_vertical", "hex_pocket"


@dataclass(frozen=True)
class PartGeom:
    """Kit geometry of one part (metres), copied from the engine's `Part`."""
    name: str
    part_id: str
    shape: str            # bolt | nut | washer
    across_flats: float
    thickness: float
    hole: float
    outer_diameter: float
    diameter: float
    length: float
    head_height: float
    mass: float

    @property
    def head_x(self) -> float:          # bolt head centre along body +x
        return 0.5 * self.length

    @property
    def under_head_x(self) -> float:    # bearing face along body +x
        return 0.5 * (self.length - self.head_height)

    @property
    def tip_x(self) -> float:           # shank end along body +x (negative)
        return -0.5 * (self.length + self.head_height)

    @property
    def width(self) -> float:
        """Grip width for the default grasp: bolt shank, nut across flats, washer outer diameter."""
        return {"bolt": self.diameter, "nut": self.across_flats, "washer": self.outer_diameter}[self.shape]


class EngineView:
    """Read-only privileged access to one `TabletopEnv` (plus the gripper calibration)."""

    def __init__(self, env):
        self.env = env
        m = env.model
        self.model = m
        self.site = m.site(SITE).id
        self.pads = [m.geom(n).id for n in PAD_GEOMS]
        self.pad_half = np.array(m.geom_size[self.pads[0]], float)  # (x width, z length, y thickness) half sizes
        root = int(m.body_rootid[m.site_bodyid[self.site]])
        self.robot_body = np.array([int(m.body_rootid[b]) == root and b != 0 for b in range(m.nbody)])
        self.part_geoms: dict[str, set[int]] = {}
        for name, b in env.part_body.items():
            self.part_geoms[name] = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == b}
        self.grip_table = calibrate_gripper(env)

    # ------------------------------------------------------------ state
    @property
    def data(self):
        return self.env.data

    def target(self) -> np.ndarray:
        return np.asarray(self.env.target, float).copy()

    def gripper_obs(self) -> float:
        d, e = self.env.data, self.env
        return float(d.qpos[e.grip_qadr] - e.grip_closed_q) / float(e.grip_open_q - e.grip_closed_q) \
            if hasattr(e, "grip_closed_q") else float(e._obs().gripper)

    def part(self, name: str) -> PartGeom:
        tp = self.env._parts[name]
        p = tp.part
        return PartGeom(name, p.part_id, p.shape, p.across_flats, p.thickness, p.hole, p.outer_diameter,
                        p.diameter, p.length, p.head_height, float(self.env.mass(name)))

    def pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        p, R = self.env.part_pose(name)
        return np.asarray(p, float), np.asarray(R, float)

    def vel(self, name: str) -> float:
        return float(np.linalg.norm(self.env.data.cvel[self.env.part_body[name]][3:]))

    def site_pose(self) -> tuple[np.ndarray, np.ndarray]:
        d = self.env.data
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()

    def seats(self) -> dict:
        return self.env.seats

    def goals(self):
        return list(self.env.task.goals)

    def active_parts(self) -> list[str]:
        return [n for n in self.env.part_body if self.env.part_pose(n)[0][2] > TABLE_Z - 0.1]

    def fixture_pose(self):
        return self.env.fixture_pose

    def block_top(self) -> float:
        return max(s.top_z for s in self.env.seats.values() if s.kind != TRAY)

    def goal_ok(self, goal) -> bool:
        return bool(self.env._goal_ok(goal))

    def evaluate(self):
        return self.env.evaluate()

    def pad_contacts(self, name: str) -> int:
        """How many finger pads touch part `name` (0, 1 or 2)."""
        d = self.env.data
        geoms = self.part_geoms[name]
        hit = set()
        for c in d.contact[:d.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            for a, b in ((g1, g2), (g2, g1)):
                if a in self.pads and b in geoms:
                    hit.add(a)
        return len(hit)

    def robot_touching(self, name: str) -> bool:
        return name in self.env._contact_parts()

    def pad_frame(self) -> tuple[float, float]:
        """Live pad gap (inner faces) and pad-centre reach along the site z."""
        return pad_gap_reach(self.env.model, self.env.data, self.site, self.pads)

    # gripper command <-> pad gap / reach ----------------------------------------
    def grip_for_gap(self, gap: float) -> float:
        g, gaps, _, _ = self.grip_table
        return float(np.clip(np.interp(gap, gaps, g), 0.0, 1.0))

    def reach_for_gap(self, gap: float) -> float:
        _, gaps, reach, _ = self.grip_table
        return float(np.interp(gap, gaps, reach))

    def gap_for_obs(self, obs: float) -> float:
        """Pad gap from the proprio gripper reading (0 closed .. 1 open)."""
        _, gaps, _, ob = self.grip_table
        order = np.argsort(ob)
        return float(np.interp(obs, ob[order], gaps[order]))


class SimRobot:
    """The teacher's robot I/O on the in-process engine: commanded target, proprio, gripper calibration,
    kinematics and collision checks. A judge-time robot offers the same methods from the /act request."""

    def __init__(self, env):
        from .fastener_arm import Arm
        self.view = EngineView(env)
        self.env = env
        self.arm = Arm(env.model, self.view.site, self.view.robot_body)
        self.pad_half = self.view.pad_half

    def q_cmd(self) -> np.ndarray:
        return np.asarray(self.env.target, float).copy()

    def joint_pos(self) -> np.ndarray:
        return self.env.data.qpos[:ARM_DOF].copy()

    def site_live(self) -> tuple[np.ndarray, np.ndarray]:
        return self.view.site_pose()

    def gripper_obs(self) -> float:
        e, d = self.env, self.env.data
        return float(np.clip((d.qpos[e.grip_qadr] - e.grip_closed_q) / (e.grip_open_q - e.grip_closed_q), 0, 1))

    def gap(self) -> float:
        return self.view.gap_for_obs(self.gripper_obs())

    def grip_for_gap(self, gap: float) -> float:
        return self.view.grip_for_gap(gap)

    def reach_for_gap(self, gap: float) -> float:
        return self.view.reach_for_gap(gap)

    def collisions(self, q: np.ndarray, held: str | None = None) -> list:
        ignore = {self.env.part_body[held]} if held else set()
        return self.arm.collisions(self.env.data, q, ignore)


def pad_gap_reach(m, d, site: int, pads) -> tuple[float, float]:
    R = d.site_xmat[site].reshape(3, 3)
    p = d.site_xpos[site]
    a = R.T @ (d.geom_xpos[pads[0]] - p)
    b = R.T @ (d.geom_xpos[pads[1]] - p)
    t = float(m.geom_size[pads[0]][2])
    return float(abs(a[1] - b[1]) - 2 * t), float(0.5 * (a[2] + b[2]))


_CAL_CACHE: dict[int, tuple] = {}


def calibrate_gripper(env) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gripper command -> (pad inner gap, pad-centre reach along site z), measured on a scratch copy of the
    live state with the arm parked (no part between the pads). Sorted by gap for interpolation."""
    m = env.model
    key = id(m)
    if key in _CAL_CACHE:
        return _CAL_CACHE[key]
    d = mujoco.MjData(m)
    mujoco.mj_copyData(d, m, env.data)
    site = m.site(SITE).id
    pads = [m.geom(n).id for n in PAD_GEOMS]
    gs, gaps, reach, obs = [], [], [], []
    for g in np.linspace(0.0, 1.0, 21):
        d.ctrl[env.grip_act] = env.grip_closed_ctrl + g * (env.grip_open_ctrl - env.grip_closed_ctrl)
        for _ in range(250):
            mujoco.mj_step(m, d)
        gap, r = pad_gap_reach(m, d, site, pads)
        gs.append(g), gaps.append(gap), reach.append(r)
        obs.append((d.qpos[env.grip_qadr] - env.grip_closed_q) / (env.grip_open_q - env.grip_closed_q))
    order = np.argsort(gaps)
    out = (np.array(gs)[order], np.array(gaps)[order], np.array(reach)[order], np.array(obs)[order])
    _CAL_CACHE[key] = out
    return out


# ---------------------------------------------------------------- small rotation helpers
def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_err(R_des: np.ndarray, R: np.ndarray) -> np.ndarray:
    """World-frame axis-angle vector taking R to R_des."""
    E = R_des @ R.T
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, E.reshape(-1))
    if q[0] < 0:
        q = -q
    v = q[1:]
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        return np.zeros(3)
    return v / s * 2.0 * math.atan2(s, q[0])


def frame(x: np.ndarray | None = None, y: np.ndarray | None = None, z: np.ndarray | None = None) -> np.ndarray:
    """Right-handed rotation from two of its column axes (the first given is kept exactly)."""
    if z is not None and y is not None:
        z = z / np.linalg.norm(z)
        y = y - (y @ z) * z
        y /= np.linalg.norm(y)
        return np.column_stack([np.cross(y, z), y, z])
    if z is not None and x is not None:
        z = z / np.linalg.norm(z)
        x = x - (x @ z) * z
        x /= np.linalg.norm(x)
        return np.column_stack([x, np.cross(z, x), z])
    if x is not None and y is not None:
        x = x / np.linalg.norm(x)
        y = y - (y @ x) * x
        y /= np.linalg.norm(y)
        return np.column_stack([x, y, np.cross(x, y)])
    raise ValueError("need two axes")


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi
