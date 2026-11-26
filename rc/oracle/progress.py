"""Progress-graph stage predicates and grasp geometry, computed from simulator truth.

Sim-agnostic: everything works from a `Truth` record that MockCell (or an rc_engine adapter) fills in
from its own state. Stage names come from rc.common.types.STAGES; the stage index reported in
Privileged / datasets is the index into that global tuple, so it is consistent across families.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rc.common.types import STAGES

TABLE_Z = 0.0
FAMILY_STAGES = {
    "lift": ("start", "reached", "grasped", "lifted", "done"),
    "pick": ("start", "reached", "grasped", "lifted", "done"),
    "place": ("start", "reached", "grasped", "lifted", "transported", "placed", "released", "done"),
    "stack": ("start", "reached", "grasped", "lifted", "transported", "placed", "released", "done"),
    "bin": ("start", "reached", "grasped", "lifted", "transported", "placed", "released", "done"),
    "tip": ("start", "reached", "done"),
}
LIFT_SUCCESS = 0.10          # m above the rest height
LIFTED = 0.03                # stage "lifted"
TIP_SUCCESS_DEG = 60.0

# Gripper geometry (2F-85 pinch TCP), measured from the collision hulls: pads span about
# [-0.005, +0.033] m around the TCP along the tool axis (closed fingertips reach 0.018 below it), and the
# palm hull starts 0.055 above it.
PAD_BELOW = 0.005
PALM_ABOVE = 0.045
MIN_TCP_Z = 0.022

ROUND = {"cup", "can", "bottle", "plate", "ball", "cylinder"}
SQUARE = {"cube", "milk", "bin"}
EXTRA_TOP = {"bottle": 0.03}     # neck above the body


def kind_of(name: str) -> str:
    for k in ("cup", "plate", "cube", "bin", "can", "cereal", "bread", "milk", "bottle", "ball", "block", "cylinder"):
        if k in name:
            return k
    return "unknown"


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def tilt_deg(quat) -> float:
    """Angle between the object's local z axis and world z."""
    R = quat_to_mat(quat)
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))


@dataclass
class Body:
    """Geometric view of one object: centre pos, quat (wxyz), local half-extents."""
    name: str
    pos: np.ndarray
    quat: np.ndarray
    size: np.ndarray

    @property
    def kind(self) -> str:
        return kind_of(self.name)

    def world_half_extents(self) -> np.ndarray:
        R = quat_to_mat(self.quat)
        return np.abs(R) @ np.asarray(self.size, dtype=float)

    def vertical_axis(self) -> int:
        R = quat_to_mat(self.quat)
        return int(np.argmax(np.abs(R[2, :])))

    @property
    def top(self) -> float:
        extra = EXTRA_TOP.get(self.kind, 0.0) if self.vertical_axis() == 2 else 0.0
        return float(self.pos[2] + self.world_half_extents()[2] + extra)

    @property
    def bottom(self) -> float:
        return float(self.pos[2] - self.world_half_extents()[2])

    @property
    def upright(self) -> bool:
        return tilt_deg(self.quat) < 20.0


def grasp_pose(b: Body, table_z: float = TABLE_Z) -> tuple[np.ndarray, float | None, int]:
    """Top-down grasp for object b. Returns (tcp_point, closing-axis yaw or None if free, symmetry).

    symmetry: the closing-axis yaw is defined modulo pi / symmetry (1 = parallel jaw, 2 = square)."""
    R = quat_to_mat(b.quat)
    size = np.asarray(b.size, dtype=float)
    vert = b.vertical_axis()
    horiz = [i for i in range(3) if i != vert]
    kind = b.kind
    top = b.top
    z = max(b.pos[2] - 0.015, top - PALM_ABOVE, table_z + MIN_TCP_Z)
    point = np.array([b.pos[0], b.pos[1], z])
    if kind in ROUND and vert == 2:
        return point, None, 1
    # close across the narrower horizontal local axis
    a, c = horiz
    narrow = a if size[a] <= size[c] else c
    axis = R[:, narrow]
    yaw = float(np.arctan2(axis[1], axis[0]))
    sym = 2 if (kind in SQUARE and vert == 2 and abs(size[a] - size[c]) < 1e-3) else 1
    return point, yaw, sym


def nearest_yaw(target: float, current: float, symmetry: int = 1) -> float:
    """Closest equivalent of `target` (mod pi/symmetry) to `current`."""
    period = np.pi / symmetry
    k = np.round((current - target) / period)
    return float(target + k * period)


@dataclass
class Truth:
    """Everything the predicates need. Filled by the sim each step."""
    family: str
    tcp: np.ndarray
    gripper: float                    # measured opening 0 closed .. 1 open
    gripper_cmd: float
    target: Body
    target_rest_z: float
    left_contact: bool                # target touches left finger
    right_contact: bool
    dest: Body | None = None
    tip_dir: np.ndarray | None = None
    table_z: float = TABLE_Z
    extra: dict = field(default_factory=dict)

    @property
    def held(self) -> bool:
        return self.left_contact and self.right_contact

    @property
    def touching(self) -> bool:
        return self.left_contact or self.right_contact


# ----------------------------------------------------------------------------- predicates
def tip_start(t: Truth) -> np.ndarray:
    d = np.asarray(t.tip_dir if t.tip_dir is not None else (0.0, -1.0, 0.0), dtype=float)
    r = float(np.max(t.target.size[:2]))
    p = t.target.pos.copy()
    p[:2] -= d[:2] * (r + 0.045)
    p[2] = t.table_z + 0.055
    return p


def reached(t: Truth) -> bool:
    if t.family == "tip":
        g = tip_start(t)
        return bool(np.linalg.norm(t.tcp - g) < 0.03)
    g, _, _ = grasp_pose(t.target, t.table_z)
    dxy = float(np.linalg.norm(t.tcp[:2] - g[:2]))
    dz = float(t.tcp[2] - g[2])
    return dxy < 0.03 and -0.02 < dz < 0.03


def grasped(t: Truth) -> bool:
    return t.held and t.gripper < 0.97


def lifted(t: Truth, h: float = LIFTED) -> bool:
    return grasped(t) and (t.target.pos[2] - t.target_rest_z) > h


def dest_xy_tol(t: Truth) -> float:
    if t.dest is None:
        return 0.0
    k = t.dest.kind
    if k == "plate":
        return float(t.dest.size[0] - 0.025)
    if k == "bin":
        return float(min(t.dest.size[0], t.dest.size[1]) - 0.035)
    return 0.025                      # cup-on-cup


def over_dest(t: Truth) -> bool:
    if t.dest is None:
        return False
    return float(np.linalg.norm(t.target.pos[:2] - t.dest.pos[:2])) < max(dest_xy_tol(t), 0.02)


def transported(t: Truth) -> bool:
    return lifted(t, 0.01) and over_dest(t)


def on_dest(t: Truth) -> bool:
    """Target rests on / in the destination (ignores whether the gripper still holds it)."""
    if t.dest is None:
        return False
    if not over_dest(t):
        return False
    if t.dest.kind == "bin":
        floor = t.dest.pos[2] - t.dest.size[2]
        return t.target.bottom < t.dest.pos[2] + t.dest.size[2] and t.target.bottom > floor - 0.01
    if not t.target.upright:
        return False
    gap = t.target.bottom - t.dest.top
    return -0.012 < gap < 0.012


def placed(t: Truth) -> bool:
    return on_dest(t)


def released(t: Truth) -> bool:
    if not on_dest(t) or t.touching or t.gripper < 0.5:
        return False
    return bool(t.tcp[2] > t.target.top + 0.005 or np.linalg.norm(t.tcp[:2] - t.target.pos[:2]) > 0.06)


def success(t: Truth) -> bool:
    f = t.family
    if f in ("lift", "pick"):
        return t.held and (t.target.pos[2] - t.target_rest_z) >= LIFT_SUCCESS
    if f in ("place", "stack", "bin"):
        if f == "stack" and t.dest is not None and not t.dest.upright:
            return False
        return on_dest(t) and not t.touching
    if f == "tip":
        return tilt_deg(t.target.quat) > TIP_SUCCESS_DEG
    return False


PREDICATES = {
    "reached": reached, "grasped": grasped, "lifted": lifted, "transported": transported,
    "placed": placed, "released": released,
}


def stage(t: Truth, stages: tuple[str, ...] | None = None, success_latched: bool = False) -> tuple[str, int]:
    """Furthest stage (in the family's order) whose predicate holds now. Returns (name, global index)."""
    stages = stages or FAMILY_STAGES.get(t.family, FAMILY_STAGES["lift"])
    if "done" in stages and (success_latched or success(t)):
        return "done", STAGES.index("done")
    for s in reversed(stages):
        if s in ("start", "done"):
            continue
        if PREDICATES[s](t):
            return s, STAGES.index(s)
    return "start", STAGES.index("start")
