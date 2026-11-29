"""Shared contracts for every workstream. Owned by the lead: change only after a board post.

Everything here mirrors the Reality Check contract v0 / schema v2 as published in the organisers'
rehearsal repos (see docs/INTEL.md section 3). Sim code, the data factory, the trainer and the judged
policy package all speak these types, so a policy that works in our MockCell speaks the judged API.
"""
from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

# ----------------------------------------------------------------------------- contract constants
CONTROL_HZ = 20
DT = 1.0 / CONTROL_HZ
EPISODE_STEPS = 300                 # schema-v2 rehearsal, also used by MockCell
FASTENER_EPISODE_STEPS = 1200       # schema-v3 contest, 60 s at 20 Hz
MAX_JOINT_DELTA = 0.05              # rad per 50 ms step, per joint
MAX_CHUNK = 16                      # action_chunk length limit
JPEG_QUALITY = 90                   # engine default
ENVELOPE_IMAGE_SIZE: tuple[int, int] | None = None
# The judged runner sends each camera at its native size (640x360 on both the pack and the real-cell engine). This
# was (640, 480) from the rehearsal contract until 28 Nov: every local test before then stretched frames to 4:3.
SCHEMA_VERSION = 2
CONTRACT = "v0"

JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
HOME_Q = (-0.2055, -0.60, 1.15, -3.60, 1.5708, 0.0)   # radians, real cell home pose

# Camera names. The judged envelope has used "top" (v0) and "overhead" + "wrist"/"left"/"right"
# (three_view, newer). Our sim renders all four under canonical names; envelopes alias as needed.
CAMERAS = ("overhead", "left", "right", "wrist")
THIRD_PERSON = ("overhead", "left", "right")
CAMERA_ALIASES = {"top": "overhead"}

# Progress-graph stage names (SimPT-style). Families use an ordered subset.
STAGES = ("start", "reached", "grasped", "lifted", "transported", "placed", "released", "done")

# Public task ids seen in the organisers' rehearsal repos, plus the website demo task.
TASK_IDS = (
    "cup_lift_v0", "cup_pick_red_v0", "cup_place_v0", "cup_stack_v0", "cup_tip_v0",
    "bench_lift_can_v0", "bench_lift_cereal_v0", "bench_lift_bread_v0",
    "bench_lift_milk_v0", "bench_lift_bottle_v0",
    "cube_bin_v0",
)


# ----------------------------------------------------------------------------- observation side
@dataclass
class Proprio:
    joint_pos: np.ndarray          # (6,) rad, JOINT_NAMES order
    joint_vel: np.ndarray          # (6,) rad/s
    gripper: float                 # measured opening, 0 closed .. 1 open
    ee_pos: np.ndarray             # (3,) m, robot base frame (palm / TCP)
    ee_quat: np.ndarray            # (4,) wxyz

    def vector(self) -> np.ndarray:
        """20-d proprio vector in the order the organisers' policies use."""
        return np.concatenate([self.joint_pos, self.joint_vel, [self.gripper], self.ee_pos, self.ee_quat]).astype(np.float32)

    def to_json(self) -> dict:
        return {
            "joint_pos": [float(x) for x in self.joint_pos],
            "joint_vel": [float(x) for x in self.joint_vel],
            "gripper": float(self.gripper),
            "ee_pos": [float(x) for x in self.ee_pos],
            "ee_quat": [float(x) for x in self.ee_quat],
        }

    @staticmethod
    def from_json(d: dict) -> "Proprio":
        return Proprio(
            joint_pos=np.asarray(d["joint_pos"], dtype=np.float64),
            joint_vel=np.asarray(d.get("joint_vel", [0.0] * 6), dtype=np.float64),
            gripper=float(d.get("gripper", 1.0)),
            ee_pos=np.asarray(d.get("ee_pos", [0.0] * 3), dtype=np.float64),
            ee_quat=np.asarray(d.get("ee_quat", [1.0, 0, 0, 0]), dtype=np.float64),
        )


@dataclass
class SimObs:
    """What the sim produces each control step (raw arrays; envelope() turns it into /act JSON)."""
    task_id: str
    step: int
    instruction: str
    images: dict[str, np.ndarray]                 # cam -> HxWx3 uint8 (RGB)
    proprio: Proprio
    goal_images: dict[str, np.ndarray] = field(default_factory=dict)   # cam -> finished-scene render


@dataclass
class TaskSpec:
    task_id: str
    family: str                    # lift | pick | place | stack | tip | bin | unknown
    target: str                    # object name in the scene, e.g. "red_cup"
    destination: str | None        # object/region name, e.g. "green_plate"; None for lift/tip
    instruction: str               # natural language, as the envelope would carry it
    stages: tuple[str, ...] = ("start", "reached", "grasped", "lifted", "done")


@dataclass
class ObjectState:
    name: str
    pos: np.ndarray                # (3,) world == robot base frame in our sim
    quat: np.ndarray               # (4,) wxyz
    size: np.ndarray | None = None
    color: tuple[float, float, float] | None = None


@dataclass
class Privileged:
    """Simulator truth. Only sim-side code (oracle, factory, flywheel, eval) may read it."""
    objects: dict[str, ObjectState]
    spec: TaskSpec
    stage: str
    stage_index: int
    masks: dict[str, dict[str, np.ndarray]]       # cam -> name -> HxW bool (names include "robot")
    goal_poses: dict[str, ObjectState] = field(default_factory=dict)
    cameras: dict[str, dict[str, Any]] = field(default_factory=dict)    # cam -> {"K":3x3,"T_world_cam":4x4,"w":..,"h":..}
    extra: dict[str, Any] = field(default_factory=dict)                 # env-specific facts, e.g. table_z


@dataclass
class DRConfig:
    """Domain-randomisation knobs. 0 = off. Scales are multipliers on the env's default ranges."""
    seed: int = 0
    light: float = 0.0             # intensity / direction / colour temperature
    texture: float = 0.0           # table + object rgba jitter
    camera_pose: float = 0.0       # 1.0 = +-2 cm / +-3 deg extrinsic jitter
    camera_fov: float = 0.0
    object_pose: float = 1.0       # initial object layout randomness
    distractors: int = 0           # extra non-task objects
    jpeg_quality: int = JPEG_QUALITY
    action_latency_steps: int = 0  # applied delay of commands (real-arm latency proxy)
    gripper_speed: float = 1.0     # <1 = slower gripper (real 2F-140 is slow)
    friction: float = 0.0
    table_height: float = 0.0      # 1.0 = +-1 cm
    image_noise: float = 0.0
    slip: float | None = None      # probability of an injected grasp slip during transport; None = use the
                                   # env's own setting (MockCell(slip_prob=...), i.e. factory --slip)


# ----------------------------------------------------------------------------- action side
@dataclass
class JointDelta:
    values: tuple[float, ...]      # 6 rad deltas added to the joint COMMAND over 50 ms
    gripper: float                 # commanded opening 0 closed .. 1 open (absolute, not a change)

    def clipped(self) -> "JointDelta":
        v = tuple(float(np.clip(x, -MAX_JOINT_DELTA, MAX_JOINT_DELTA)) for x in self.values)
        return JointDelta(v, float(np.clip(self.gripper, 0.0, 1.0)))

    def to_json(self) -> dict:
        c = self.clipped()
        return {"type": "joint_delta", "values": list(c.values), "gripper": c.gripper}

    @staticmethod
    def from_json(d: dict) -> "JointDelta":
        return JointDelta(tuple(float(x) for x in d["values"]), float(d["gripper"]))


def chunk_to_json(actions: list[JointDelta]) -> dict:
    if not 1 <= len(actions) <= MAX_CHUNK:
        raise ValueError(f"chunk length {len(actions)} outside 1..{MAX_CHUNK}")
    if len(actions) == 1:
        return actions[0].to_json()
    return {"type": "action_chunk", "chunk_len": len(actions), "actions": [a.to_json() for a in actions]}


def validate_action(action: Any) -> list[JointDelta]:
    """Strict check of a /act `action` object exactly as the judged runner applies it.
    Returns the list of JointDelta it expands to. Raises ValueError on any violation."""
    if not isinstance(action, dict):
        raise ValueError("action must be an object")
    unknown = [k for k in action if k not in {"type", "values", "gripper", "actions", "chunk_len"} and not k.startswith("_")]
    if unknown:
        raise ValueError(f"unknown fields: {unknown}")
    t = action.get("type")
    if t == "joint_delta":
        vals = action.get("values")
        if not isinstance(vals, list) or len(vals) != 6:
            raise ValueError("values must be a list of 6 numbers")
        for x in vals:
            if not isinstance(x, (int, float)) or not math.isfinite(x) or abs(x) > MAX_JOINT_DELTA + 1e-9:
                raise ValueError(f"joint delta {x!r} not finite or outside +-{MAX_JOINT_DELTA}")
        g = action.get("gripper")
        if not isinstance(g, (int, float)) or not math.isfinite(g) or not 0.0 <= g <= 1.0:
            raise ValueError(f"gripper {g!r} outside [0,1]")
        return [JointDelta(tuple(float(x) for x in vals), float(g))]
    if t == "action_chunk":
        acts = action.get("actions")
        if not isinstance(acts, list) or not 1 <= len(acts) <= MAX_CHUNK:
            raise ValueError("actions must be a list of 1..16 joint_delta objects")
        if "chunk_len" in action and action["chunk_len"] != len(acts):
            raise ValueError("chunk_len must equal len(actions)")
        out: list[JointDelta] = []
        for a in acts:
            if not isinstance(a, dict) or a.get("type") != "joint_delta":
                raise ValueError("every chunk entry must be a joint_delta")
            out.extend(validate_action(a))
        return out
    raise ValueError(f"unknown action type {t!r}")


@dataclass
class StepResult:
    obs: SimObs
    success: bool
    done: bool
    info: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- grounding / paint
@dataclass
class Grounding:
    """Output of GHOST grounding for one moment: which pixels matter in each third-person camera.
    Masks are HxW bool at the camera's native resolution. The ghost is the target at its goal pose,
    taken from the goal image when one is available: `ghost_mask[cam]` is HxW bool and
    `ghost_rgb[cam]` is a full-frame HxWx3 uint8 image (only pixels under ghost_mask are meaningful).
    Goal-image masks from the simulator go in `Privileged.masks["goal_overhead"]` by convention."""
    target: dict[str, np.ndarray] = field(default_factory=dict)
    destination: dict[str, np.ndarray] = field(default_factory=dict)
    robot: dict[str, np.ndarray] = field(default_factory=dict)
    ghost_mask: dict[str, np.ndarray] = field(default_factory=dict)
    ghost_rgb: dict[str, np.ndarray] = field(default_factory=dict)
    target_name: str = ""
    destination_name: str = ""
    source: str = ""               # "gt" | "sam3" | "color" | "goal_diff" | combos, for the ledger
    confidence: float = 1.0


# ----------------------------------------------------------------------------- interfaces
@runtime_checkable
class EnvAdapter(Protocol):
    episode_length: int
    cameras: tuple[str, ...]

    def reset(self, task_id: str, seed: int, dr: DRConfig | None = None) -> SimObs: ...
    def step(self, action: JointDelta) -> StepResult: ...
    def privileged(self) -> Privileged: ...
    def snapshot(self) -> bytes: ...
    def restore(self, blob: bytes) -> None: ...
    def observe(self) -> SimObs: ...                 # current observation without stepping (after restore)
    def joint_command(self) -> np.ndarray: ...       # (6,) current joint COMMAND (q_cmd), for absolute labels


@runtime_checkable
class Oracle(Protocol):
    def reset(self, env: EnvAdapter, spec: TaskSpec) -> None: ...
    def act(self, env: EnvAdapter) -> JointDelta: ...


# ----------------------------------------------------------------------------- envelope helpers
def encode_jpeg_b64(img: np.ndarray, quality: int = JPEG_QUALITY, size: tuple[int, int] | None = ENVELOPE_IMAGE_SIZE) -> str:
    from PIL import Image
    im = Image.fromarray(img)
    if size is not None and im.size != size:
        im = im.resize(size, Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, subsampling=0)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_jpeg_b64(s: str) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB"), dtype=np.uint8)


def obs_to_envelope(obs: SimObs, episode_id: str, *, cameras: tuple[str, ...] = CAMERAS,
                    goal_camera: str | None = "overhead", jpeg_quality: int = JPEG_QUALITY,
                    hidden_task: bool = False) -> dict:
    """Exactly what the judged runner would POST to /act for this observation."""
    env = {
        "episode_id": episode_id,
        "step": int(obs.step),
        "task_id": "hidden" if hidden_task else obs.task_id,
        "schema_version": SCHEMA_VERSION,
        "instruction": obs.instruction,
        "images": {c: encode_jpeg_b64(obs.images[c], jpeg_quality) for c in cameras if c in obs.images},
        "proprio": obs.proprio.to_json(),
    }
    if goal_camera and goal_camera in obs.goal_images:
        env["goal"] = encode_jpeg_b64(obs.goal_images[goal_camera], jpeg_quality)
    elif goal_camera and all(r in obs.goal_images for r in ("wrist", "left", "right")):
        # schema v3 (real-cell engine, 28 Nov): the finished scene from all three camera roles
        env["goal"] = {r: encode_jpeg_b64(obs.goal_images[r], jpeg_quality) for r in ("wrist", "left", "right")}
        env["schema_version"] = max(int(env["schema_version"]), 3)
    return env


def envelope_images(envelope: dict) -> dict[str, np.ndarray]:
    out = {}
    for k, v in (envelope.get("images") or {}).items():
        if isinstance(v, str) and v:
            out[CAMERA_ALIASES.get(k, k)] = decode_jpeg_b64(v)
    return out
