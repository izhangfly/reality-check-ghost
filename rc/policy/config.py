"""Policy configuration: what /weights/config.json may say, with defaults for everything.

Layout of a judged /weights snapshot (any subset works):

    /weights/config.json      this file (ours: has a "backend" key)
    /weights/policy/          LeRobot checkpoint (config.json, model.safetensors, policy_*processor*)
    /weights/assets/          optional kinematic MJCF, calibration, segmenter weights

A bare LeRobot checkpoint at the root (its config.json has "type" instead of "backend") is also
accepted: the backend is taken from that "type" and everything else uses defaults. Our own file can
also be named ghost.json, which wins when both exist.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

BACKENDS = ("hold", "geom", "act", "smolvla", "pi05")
OUR_CONFIG_NAMES = ("ghost.json", "config.json")


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


@dataclass
class ChunkConfig:
    mode: str = "adaptive"              # adaptive (phase rules) | geoaac (GeoAAC from flow geometry) | fixed
    fixed_len: int = 8
    horizons: dict[str, int] = field(default_factory=lambda: {
        "transport": 16, "approach": 12, "pre_grasp": 4, "place": 4, "release": 4,
        "gripper_event": 2, "done": 16,
    })
    min_len: int = 1
    max_len: int = 16
    overlap: str = "soft"               # soft | none  (blend kept tail with the new prediction)
    blend_steps: int = 4
    blend_w0: float = 0.75              # weight of the old plan on the first overlapping step
    spread_ref: float = 0.02            # rad; sample spread above this shortens the horizon
    geo_k_min: int = 2                  # GeoAAC Eq. 12 minimum horizon
    geo_alpha: float = 0.3              # GeoAAC Eq. 11 motion reference scale (rad of joint path)
    # heuristic phase thresholds (proprio only)
    slow_speed: float = 0.05            # m/s TCP speed below which the arm counts as "slow"
    low_z: float = 0.20                 # m TCP height below which slow motion counts as fine work
    gripper_moving_eps: float = 0.02


@dataclass
class SafetyConfig:
    max_delta: float = 0.049            # rad per step (contract limit 0.05, keep a margin)
    delta_base: str = "command"         # command (integrated commands) | measured
    resync_tol: float = 0.15            # rad; resync the command estimate to measured beyond this
    workspace: bool = True
    workspace_lo: list[float] = field(default_factory=lambda: [-1.30, -1.30, 0.03])
    workspace_hi: list[float] = field(default_factory=lambda: [1.30, 1.30, 1.40])
    grasp_confirm: bool = True
    grasp_confirm_max_steps: int = 10
    grasp_stable_eps: float = 0.01
    grasp_hold_chunk: int = 2
    slip_closed_below: float = 0.02     # measured opening this small while holding => object lost
    slip_consecutive: int = 2


@dataclass
class KinConfig:
    """Kinematic model for FK/IK. Default: our UR12e MJCF generated from the public DH table, in the
    organisers' robot-base frame (ROS base_link: DH base yawed by pi) with their palm TCP."""
    xml: str = ""                       # path relative to /weights or rc/policy/assets; "" = builtin
    dh: str = "ur12e"
    base_yaw: float = math.pi
    tcp_pos: list[float] = field(default_factory=lambda: [0.0, 0.107, 0.0])          # in DH frame 6
    tcp_rot: list[list[float]] = field(default_factory=lambda: [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    site: str = "tcp"
    approach_axis: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])     # in TCP frame; points down to grasp


@dataclass
class GeomConfig:
    camera: str = "overhead"
    table_z: float = 0.0                # table plane in the robot base frame
    target_plane_dz: float = 0.03       # mask centroid assumed this far above the table
    # TCP heights above the table (defaults = the organisers' tuned cup values, palm TCP, table z=0)
    top_dz: float = 0.30
    hover_dz: float = 0.22
    grasp_dz: float = 0.125
    lift_dz: float = 0.22
    place_dz: float = 0.125
    release_dz: float = 0.01            # open this much above the place height
    stack_extra: float = 0.07
    dest_plane_by_noun: dict = field(default_factory=dict)   # destination centre height above the table per kind
                                                             # (plate, cup, bin); default target_plane_dz
    retreat_dz: float = 0.28
    tip_start: list[float] = field(default_factory=lambda: [0.0, 0.10, 0.09])   # dx, dy from target; z above table
    tip_end: list[float] = field(default_factory=lambda: [0.0, -0.08, 0.07])
    reveal_xyz: list[float] = field(default_factory=lambda: [0.45, 0.0, 0.45])
    min_pixels: int = 60
    arrive_xy: float = 0.02
    arrive_z: float = 0.03
    stall_steps: int = 6               # arm stopped this long within 2x arrive_xy of a waypoint = arrived
    stall_eps: float = 0.002           #   (contact: open fingers resting on the object stop the descent)
    dwell_close: int = 12
    dwell_open: int = 6
    step_rad: float = 0.045             # per-step joint motion of the target trajectory
    horizon: int = 16                   # targets returned per predict
    ik_iters: int = 60
    ik_orient_gain: float = 0.4


@dataclass
class ModelConfig:
    """LeRobot backends: how our envelope maps onto the checkpoint's inputs and outputs."""
    camera_map: dict[str, str] = field(default_factory=dict)     # checkpoint image key -> our camera
    image_resize: str = "torch_bilinear"  # torch_bilinear | pillow_bilinear, matching the training recipe
    state_mode: str = "auto"            # auto | proprio20 | joints_gripper | joints
    state_units: str = "rad"            # rad | deg  (joint angles in the state vector)
    action_units: str = "rad"           # rad | deg  (absolute joint targets in the action)
    action_mode: str = "absolute"       # absolute | delta  (delta: action = per-step joint delta)
    gripper_index: int = 6              # action column holding the gripper; -1 = none (hold open)
    gripper_default: float = 1.0
    two_sample: bool = False            # flow models: draw two seeded samples, report spread
    dtype: str = ""                     # "" = checkpoint default; float32 | bfloat16
    tokenizer: str = ""                 # local tokenizer dir (relative to /weights) for pi05
    vlm: str = ""                       # local VLM config dir (relative to /weights) for smolvla


@dataclass
class PolicyConfig:
    backend: str = "hold"
    checkpoint: str = "policy"          # LeRobot checkpoint dir, relative to the weights dir
    device: str = "auto"                # auto | cpu | cuda | mps
    observation: str = "painted"        # painted | raw  (what the backend sees on third-person views)
    text: str = "grounded"              # grounded | raw
    text_quality: str = ""              # RECAP-lite: "good" when the checkpoint was trained with quality tags
    perception: dict[str, Any] = field(default_factory=lambda: {"backend": "color"})
    chunk: ChunkConfig = field(default_factory=ChunkConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    kin: KinConfig = field(default_factory=KinConfig)
    geom: GeomConfig = field(default_factory=GeomConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    calibration: dict[str, dict[str, Any]] = field(default_factory=dict)  # cam -> {K, T_world_cam, w, h, convention}
    debug: bool = False                 # add "_ghost" debug fields to replies (allowed by the contract)
    warmup: bool = True                 # run one dummy act() at the end of load()
    memo_size: int = 4096
    max_episodes: int = 8
    weights_dir: str = ""               # filled at load time

    # ------------------------------------------------------------------ io
    def to_json(self) -> dict:
        d = asdict(self)
        d.pop("weights_dir", None)
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "PolicyConfig":
        cfg = PolicyConfig()
        sub = {"chunk": ChunkConfig, "safety": SafetyConfig, "kin": KinConfig, "geom": GeomConfig, "model": ModelConfig}
        for k, v in (d or {}).items():
            if k.startswith("_") or not hasattr(cfg, k):
                continue
            if k in sub and isinstance(v, dict):
                obj = getattr(cfg, k)
                for kk, vv in v.items():
                    if hasattr(obj, kk):
                        if isinstance(getattr(obj, kk), dict) and isinstance(vv, dict):
                            merged = dict(getattr(obj, kk))
                            merged.update(vv)
                            vv = merged
                        setattr(obj, kk, vv)
            else:
                setattr(cfg, k, v)
        if cfg.backend not in BACKENDS:
            raise ValueError(f"unknown backend {cfg.backend!r}; expected one of {BACKENDS}")
        return cfg


def load_config(wdir: str | os.PathLike | None = None) -> PolicyConfig:
    """Read our config from the weights dir (see module docstring for the accepted layouts)."""
    root = Path(wdir) if wdir else weights_dir()
    for name in OUR_CONFIG_NAMES:
        p = root / name
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "backend" in data:
            cfg = PolicyConfig.from_dict(data)
            cfg.weights_dir = str(root)
            return cfg
        if isinstance(data, dict) and data.get("type") in BACKENDS and name == "config.json":
            # a bare LeRobot checkpoint mounted at the root
            cfg = PolicyConfig(backend=data["type"], checkpoint=".")
            cfg.weights_dir = str(root)
            return cfg
    cfg = PolicyConfig()            # nothing usable: hold backend (always valid actions)
    cfg.weights_dir = str(root)
    return cfg


def write_example_weights(directory: str | os.PathLike, backend: str = "hold", **overrides: Any) -> Path:
    """Write a complete weights dir for tests and smoke runs: config.json (+ kinematic MJCF for geom).

    `overrides` are top-level PolicyConfig fields (sub-configs as dicts are merged)."""
    from .kin import write_mjcf

    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    cfg = PolicyConfig(backend=backend)
    data = cfg.to_json()
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(data.get(k), dict):
            data[k].update(v)
        else:
            data[k] = v
    if backend == "geom":
        (d / "assets").mkdir(exist_ok=True)
        kc = PolicyConfig.from_dict(data).kin
        write_mjcf(d / "assets" / "ur_kin.xml", kc)
        data["kin"]["xml"] = "assets/ur_kin.xml"
        if "observation" not in overrides:
            data["observation"] = "raw"     # geom reads masks, not pixels
    (d / "config.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return d
