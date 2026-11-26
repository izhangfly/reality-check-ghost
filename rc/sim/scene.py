"""MockCell scene: Menagerie UR10e (re-dimensioned to UR12e DH) + Robotiq 2F-85 + table, cameras, objects.

World frame == robot base frame. The table top is the plane z = 0 (before table_height DR).
The robot base sits on the table at the origin and faces +x, like the organisers' ur12e_kin.xml.

Every object that any task can use lives in ONE compiled model. Objects a task does not need are
"parked": no collisions, gravity compensated, hidden render group, far below the floor. This keeps a
single MjModel + Renderer for every task, so snapshot/restore never has to swap models.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"
UR_XML = ASSETS / "universal_robots_ur10e" / "ur10e.xml"
GRIPPER_XML = ASSETS / "robotiq_2f85" / "2f85.xml"

# UR12e DH (public UR data): d1, a2, a3, d4, d5, d6.
UR12E_DH = {"d1": 0.1807, "a2": 0.6127, "a3": 0.57155, "d4": 0.17415, "d5": 0.11985, "d6": 0.11655}
# Spacer between the flange and the 2F-85 so flange->fingertip (0.236 m) matches a 2F-140. Without it
# the HOME_Q wrist (wrist_1 housing ~2.5 cm below the TCP height) hits the table and neighbours first.
BRACKET = 0.08
# Fingertip pinch point of the 2F-85 measured from the flange along the tool axis (oracle / IK TCP).
TCP_FROM_FLANGE = BRACKET + 0.007 + 0.0038 + 0.145
# The judged API's ee_pos/ee_quat is the organisers' palm frame ("gripperframe", 0.107 m from the flange
# along the same tool axis, same orientation). Proprio reports this point.
PALM_FROM_FLANGE = 0.107

TIMESTEP = 0.002
# Table top. HOME_Q puts the TCP 0.123 m above the base plane; the robot sits on a 12.5 cm riser so the
# home TCP hovers ~25 cm above the table (world frame == robot base frame).
TABLE_TOP = -0.125
TABLE_CENTER = (0.55, 0.0)
TABLE_HALF = (0.80, 0.75)
WORKSPACE = ((0.68, 1.00), (-0.30, 0.30))      # x range, y range where task objects spawn (IK-clean)
OBJECT_REGION_CENTER = (0.81, 0.0)
PARK_Z = -3.0
HIDDEN_GROUP = 5

# Joint gains: kp, kv per joint (UR size classes). Velocity feed-forward is folded into ctrl.
ARM_KP = (30000.0, 30000.0, 15000.0, 4000.0, 4000.0, 4000.0)
ARM_KV = (900.0, 900.0, 450.0, 60.0, 60.0, 60.0)

RED = (0.85, 0.10, 0.10)
GREEN = (0.10, 0.65, 0.20)
BLUE = (0.10, 0.25, 0.85)


@dataclass
class ObjDef:
    name: str
    kind: str                          # cup | plate | bin | cube | can | cereal | bread | milk | bottle | distractor
    shape: str                         # cylinder | box | capsule_x | sphere | bin
    size: tuple[float, ...]            # geometry half-sizes (see _add_object)
    color: tuple[float, float, float]
    mass: float
    half_height: float                 # z of body origin above the table when resting upright
    extra: dict = field(default_factory=dict)

    @property
    def half_extents(self) -> np.ndarray:
        """Local axis-aligned half extents of the main body (centre at the body origin)."""
        s = self.size
        if self.shape in ("cylinder",):
            return np.array([s[0], s[0], s[1]])
        if self.shape == "capsule_x":
            return np.array([s[1] + s[0], s[0], s[0]])
        if self.shape == "sphere":
            return np.array([s[0]] * 3)
        return np.array(s[:3], dtype=float)

    @property
    def footprint(self) -> float:
        """Radius of the horizontal bounding circle."""
        s = self.size
        if self.shape == "cylinder":
            return s[0]
        if self.shape == "box":
            return float(np.hypot(s[0], s[1]))
        if self.shape == "capsule_x":
            return s[1] + s[0]
        if self.shape == "sphere":
            return s[0]
        if self.shape == "bin":
            return float(np.hypot(s[0], s[1]))
        return 0.05


def _cup(name, color):
    return ObjDef(name, "cup", "cylinder", (0.035, 0.045), color, 0.08, 0.045)


def _plate(name, color):
    light = tuple(float(0.55 * c + 0.4) for c in color)
    return ObjDef(name, "plate", "cylinder", (0.065, 0.006), light, 0.3, 0.006)


OBJECTS: tuple[ObjDef, ...] = (
    _cup("red_cup", RED), _cup("green_cup", GREEN), _cup("blue_cup", BLUE),
    _plate("red_plate", RED), _plate("green_plate", GREEN), _plate("blue_plate", BLUE),
    ObjDef("red_cube", "cube", "box", (0.0225, 0.0225, 0.0225), RED, 0.05, 0.0225),
    ObjDef("green_bin", "bin", "bin", (0.085, 0.085, 0.035), GREEN, 0.8, 0.035),
    ObjDef("blue_bin", "bin", "bin", (0.085, 0.085, 0.035), BLUE, 0.8, 0.035),
    ObjDef("can", "can", "cylinder", (0.033, 0.06), (0.75, 0.12, 0.12), 0.10, 0.06),
    ObjDef("cereal", "cereal", "box", (0.025, 0.055, 0.075), (0.95, 0.72, 0.10), 0.12, 0.075),
    ObjDef("bread", "bread", "capsule_x", (0.028, 0.04), (0.62, 0.40, 0.17), 0.08, 0.028),
    ObjDef("milk", "milk", "box", (0.032, 0.032, 0.07), (0.95, 0.95, 0.93), 0.10, 0.07),
    ObjDef("bottle", "bottle", "cylinder", (0.03, 0.055), (0.10, 0.60, 0.60), 0.10, 0.055, {"neck": True}),
    # distractors (activated by DRConfig.distractors)
    ObjDef("yellow_ball", "distractor", "sphere", (0.03,), (0.95, 0.90, 0.15), 0.05, 0.03),
    ObjDef("purple_block", "distractor", "box", (0.025, 0.035, 0.02), (0.55, 0.20, 0.70), 0.05, 0.02),
    ObjDef("orange_cylinder", "distractor", "cylinder", (0.025, 0.03), (0.98, 0.50, 0.10), 0.05, 0.03),
    ObjDef("pink_ball", "distractor", "sphere", (0.025,), (0.95, 0.50, 0.70), 0.04, 0.025),
    ObjDef("grey_block", "distractor", "box", (0.03, 0.02, 0.015), (0.45, 0.45, 0.48), 0.05, 0.015),
    ObjDef("brown_cylinder", "distractor", "cylinder", (0.02, 0.04), (0.45, 0.28, 0.12), 0.05, 0.04),
)
OBJ_BY_NAME = {o.name: o for o in OBJECTS}
DISTRACTORS = tuple(o.name for o in OBJECTS if o.kind == "distractor")


# ----------------------------------------------------------------------------- camera geometry
def look_at_quat(pos, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """wxyz quaternion of a MuJoCo camera at pos looking at target (camera looks along -z, y up)."""
    pos, target, up = (np.asarray(v, dtype=float) for v in (pos, target, up))
    f = target - pos
    f /= np.linalg.norm(f)
    z = -f
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross((1.0, 0.0, 0.0), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    mat = np.stack([x, y, z], axis=1)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, mat.reshape(-1))
    return q


# Third-person cameras: (pos, target, up, fovy). "left" is on the robot's left (+y), seen from the front.
CAMERA_DEFS = {
    "overhead": ((0.82, 0.0, 1.025), (0.82, 0.0, -0.125), (1.0, 0.0, 0.0), 45.0),
    "left": ((1.47, 0.65, 0.825), (0.82, 0.0, -0.095), (0.0, 0.0, 1.0), 50.0),
    "right": ((1.47, -0.65, 0.825), (0.82, 0.0, -0.095), (0.0, 0.0, 1.0), 50.0),
}
WRIST_FOVY = 62.0


# ----------------------------------------------------------------------------- builders
def _arm_spec(geometry: bool = True) -> mujoco.MjSpec:
    s = mujoco.MjSpec.from_file(str(UR_XML))
    s.meshdir = str(UR_XML.parent / "assets")
    for k in list(s.keys):
        s.delete(k)
    s.body("base").quat = [1.0, 0.0, 0.0, 0.0]          # face +x like the real cell (ur12e_kin.xml)
    dh = UR12E_DH
    s.body("shoulder_link").pos = [0.0, 0.0, dh["d1"]]
    s.body("forearm_link").pos = [0.0, -0.137, dh["a2"]]
    s.body("wrist_1_link").pos = [0.0, 0.0, dh["a3"]]
    s.body("wrist_2_link").pos = [0.0, dh["d4"] - 0.176 + 0.137, 0.0]
    s.body("wrist_3_link").pos = [0.0, 0.0, dh["d5"]]
    # Tool mount. The organisers' engine (kin/ur12e_kin.xml, "same pose as the engine cell") hangs the
    # gripper along its flange frame's z axis, which is perpendicular to the UR wrist_3 axis: an
    # angle-bracket mount. At HOME_Q that points the tool straight down. We copy that mount frame so
    # joint-space behaviour (and IK) match rc_engine exactly; a straight mount would point the tool
    # back at the robot base at HOME_Q.
    s.site("attachment_site").pos = [0.0, dh["d6"], 0.0]
    s.site("attachment_site").quat = [0.0, 0.70710678, 0.70710678, 0.0]
    for b in s.bodies:
        if b.name != "world":
            b.gravcomp = 1.0
    for i, a in enumerate(s.actuators):
        kp, kv = ARM_KP[i], ARM_KV[i]
        a.gainprm[0] = kp
        a.biasprm[0], a.biasprm[1], a.biasprm[2] = 0.0, -kp, -kv
        a.ctrlrange = [-12.6, 12.6]
    if not geometry:
        for g in list(s.geoms):
            s.delete(g)
        for a in list(s.actuators):
            s.delete(a)
    return s


def _gripper_spec() -> mujoco.MjSpec:
    g = mujoco.MjSpec.from_file(str(GRIPPER_XML))
    g.meshdir = str(GRIPPER_XML.parent / "assets")
    base = g.body("base")
    base.add_site(name="tcp", pos=[0.0, 0.0, 0.145], size=[0.006, 0.006, 0.006], group=HIDDEN_GROUP,
                  rgba=[1, 0, 1, 1])
    base.add_site(name="palm", pos=[0.0, 0.0, PALM_FROM_FLANGE - 0.007 - BRACKET - 0.0038],
                  size=[0.006, 0.006, 0.006], group=HIDDEN_GROUP, rgba=[0, 1, 1, 1])
    # Wrist camera: on the gripper body, off-axis along +x, looking along the fingers.
    cam_pos = np.array([0.085, 0.0, 0.06])
    tgt = np.array([0.0, 0.0, 0.24])
    base.add_camera(name="wrist", pos=cam_pos.tolist(), quat=look_at_quat(cam_pos, tgt, up=(1.0, 0.0, 0.0)).tolist(),
                    fovy=WRIST_FOVY)
    base.add_geom(name="wrist_cam_body", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.015, 0.02, 0.012],
                  pos=[0.085, 0.0, 0.045], rgba=[0.12, 0.12, 0.12, 1], contype=0, conaffinity=0, group=2)
    mount = g.body("base_mount")
    mount.pos = [0.0, 0.0, 0.007 + BRACKET]
    mount.add_geom(name="bracket", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.032, BRACKET / 2 + 0.002, 0],
                   pos=[0.0, 0.0, -BRACKET / 2 - 0.002], rgba=[0.15, 0.15, 0.16, 1], contype=0, conaffinity=0,
                   group=2, mass=0.0)
    for b in g.bodies:
        if b.name != "world":
            b.gravcomp = 1.0
    return g


def _add_object(world: mujoco.MjsBody, o: ObjDef, index: int) -> None:
    body = world.add_body(name=o.name, pos=[-2.0 - 0.3 * index, 0.0, PARK_Z])
    body.add_freejoint(name=o.name + "/joint")
    rgba = [*o.color, 1.0]
    common = dict(rgba=rgba, friction=[1.0, 0.005, 0.0001], condim=4, group=0)
    G = mujoco.mjtGeom
    s = o.size
    if o.shape == "cylinder":
        body.add_geom(name=o.name + "/g0", type=G.mjGEOM_CYLINDER, size=[s[0], s[1], 0], mass=o.mass, **common)
        if o.kind == "cup":
            # dark disc at the rim so the cup reads as open from above (visual only)
            body.add_geom(name=o.name + "/inner", type=G.mjGEOM_CYLINDER, size=[s[0] - 0.005, 0.0008, 0],
                          pos=[0, 0, s[1] - 0.0005], rgba=[0.5 * c for c in o.color] + [1.0],
                          contype=0, conaffinity=0, group=0, mass=0)
        if o.extra.get("neck"):
            body.add_geom(name=o.name + "/neck", type=G.mjGEOM_CYLINDER, size=[0.016, 0.015, 0],
                          pos=[0, 0, s[1] + 0.015], mass=0.005, **common)
        if o.kind == "can":
            body.add_geom(name=o.name + "/lid", type=G.mjGEOM_CYLINDER, size=[s[0] - 0.002, 0.003, 0],
                          pos=[0, 0, s[1] - 0.002], rgba=[0.8, 0.8, 0.82, 1], contype=0, conaffinity=0, mass=0)
    elif o.shape == "box":
        body.add_geom(name=o.name + "/g0", type=G.mjGEOM_BOX, size=list(s), mass=o.mass, **common)
        if o.kind == "milk":
            body.add_geom(name=o.name + "/band", type=G.mjGEOM_BOX, size=[s[0] + 0.0005, s[1] + 0.0005, 0.015],
                          pos=[0, 0, 0.02], rgba=[0.15, 0.35, 0.85, 1], contype=0, conaffinity=0, mass=0)
        if o.kind == "cereal":
            body.add_geom(name=o.name + "/label", type=G.mjGEOM_BOX, size=[s[0] + 0.0005, s[1] * 0.6, s[2] * 0.4],
                          pos=[0, 0, 0.01], rgba=[0.85, 0.2, 0.1, 1], contype=0, conaffinity=0, mass=0)
    elif o.shape == "capsule_x":
        body.add_geom(name=o.name + "/g0", type=G.mjGEOM_CAPSULE, size=[s[0], s[1], 0],
                      quat=[0.70710678, 0, 0.70710678, 0], mass=o.mass, **common)
    elif o.shape == "sphere":
        body.add_geom(name=o.name + "/g0", type=G.mjGEOM_SPHERE, size=[s[0], 0, 0], mass=o.mass, **common)
    elif o.shape == "bin":
        hx, hy, hz = s                  # outer half extents; body origin at the box centre
        t = 0.006
        body.add_geom(name=o.name + "/floor", type=G.mjGEOM_BOX, size=[hx, hy, t / 2], pos=[0, 0, -hz + t / 2],
                      mass=o.mass * 0.4, **common)
        for k, (px, py, sx, sy) in enumerate(((hx - t / 2, 0, t / 2, hy), (-hx + t / 2, 0, t / 2, hy),
                                              (0, hy - t / 2, hx, t / 2), (0, -hy + t / 2, hx, t / 2))):
            body.add_geom(name=f"{o.name}/wall{k}", type=G.mjGEOM_BOX, size=[sx, sy, hz], pos=[px, py, 0],
                          mass=o.mass * 0.15, **common)
    else:
        raise ValueError(o.shape)


def build_spec(shadows: bool = False) -> mujoco.MjSpec:
    s = _arm_spec(geometry=True)
    s.modelname = "mockcell"
    s.option.timestep = TIMESTEP
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    s.option.impratio = 10.0
    g = _gripper_spec()
    s.attach(g, prefix="gripper/", site=s.site("attachment_site"))
    s.visual.global_.offwidth = 1280
    s.visual.global_.offheight = 960
    s.visual.quality.shadowsize = 2048
    s.visual.headlight.ambient = [0.28, 0.28, 0.28]
    s.visual.headlight.diffuse = [0.22, 0.22, 0.22]
    s.visual.headlight.specular = [0.05, 0.05, 0.05]

    w = s.worldbody
    G = mujoco.mjtGeom
    s.add_texture(name="floor_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                  rgb1=[0.30, 0.31, 0.33], rgb2=[0.24, 0.25, 0.27], width=256, height=256)
    s.add_material(name="floor_mat", textures=["", "floor_tex"], texrepeat=[6, 6], reflectance=0.0)
    w.add_geom(name="floor", type=G.mjGEOM_PLANE, size=[0, 0, 0.05], pos=[0, 0, TABLE_TOP - 0.75],
               material="floor_mat")
    tx, ty = TABLE_CENTER
    hx, hy = TABLE_HALF
    w.add_geom(name="table", type=G.mjGEOM_BOX, size=[hx, hy, 0.02], pos=[tx, ty, TABLE_TOP - 0.02],
               rgba=[0.62, 0.58, 0.52, 1], friction=[1.0, 0.005, 0.0001], condim=4)
    for i, (lx, ly) in enumerate(((tx - hx + 0.05, -hy + 0.05), (tx - hx + 0.05, hy - 0.05),
                                  (tx + hx - 0.05, -hy + 0.05), (tx + hx - 0.05, hy - 0.05))):
        w.add_geom(name=f"table_leg{i}", type=G.mjGEOM_BOX, size=[0.03, 0.03, 0.365], pos=[lx, ly, TABLE_TOP - 0.405],
                   rgba=[0.35, 0.33, 0.30, 1], contype=0, conaffinity=0)

    # riser plate under the robot base
    w.add_geom(name="riser", type=G.mjGEOM_CYLINDER, size=[0.11, -TABLE_TOP / 2, 0], pos=[0, 0, TABLE_TOP / 2],
               rgba=[0.25, 0.25, 0.27, 1], contype=0, conaffinity=0)
    w.add_light(name="key", pos=[0.9, 0.3, 2.2], dir=[-0.05, -0.12, -1.0], diffuse=[0.55, 0.55, 0.55],
                specular=[0.2, 0.2, 0.2], castshadow=shadows, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    w.add_light(name="fill", pos=[1.8, -0.8, 1.5], dir=[-0.6, 0.4, -0.7], diffuse=[0.25, 0.25, 0.25],
                specular=[0.0, 0.0, 0.0], castshadow=False)

    for name, (pos, tgt, up, fovy) in CAMERA_DEFS.items():
        w.add_camera(name=name, pos=list(pos), quat=look_at_quat(pos, tgt, up).tolist(), fovy=fovy)

    for i, o in enumerate(OBJECTS):
        _add_object(w, o, i)
    # a real bracket is designed not to hit the wrist: no gripper <-> wrist self-contacts
    # (the HOME_Q wrist with the engine's angle mount also brings the forearm alongside the bracket on
    # low, near grasps; the menagerie capsules are fatter than the real links, so drop those pairs too)
    for gb in [b.name for b in s.bodies if b.name.startswith("gripper/")]:
        for wb in ("forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link"):
            s.add_exclude(bodyname1=gb, bodyname2=wb)
    s.add_exclude(bodyname1="forearm_link", bodyname2="wrist_3_link")
    s.add_exclude(bodyname1="forearm_link", bodyname2="wrist_2_link")
    return s


def build_model(shadows: bool = False, decimate: bool = True) -> mujoco.MjModel:
    """Compiled MockCell. decimate=True swaps the heavy render meshes for 3 mm-clustered copies
    (~4x fewer triangles, ~35% faster renders); collision geometry is unchanged."""
    import warnings
    spec = build_spec(shadows)
    if decimate:
        from rc.sim.decimate import decimate_spec_meshes
        decimate_spec_meshes(spec, {"": UR_XML.parent / "assets", "gripper/": GRIPPER_XML.parent / "assets"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return spec.compile()


def tcp_in_wrist3(full: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """Pose (pos, wxyz) of the gripper TCP site in the wrist_3_link frame (rigid, so any q works)."""
    d = mujoco.MjData(full)
    mujoco.mj_kinematics(full, d)
    b = full.body("wrist_3_link").id
    s = full.site("gripper/tcp").id
    Rb = d.xmat[b].reshape(3, 3)
    pos = Rb.T @ (d.site_xpos[s] - d.xpos[b])
    R = Rb.T @ d.site_xmat[s].reshape(3, 3)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    return pos, q


def build_kinematics_model(full: mujoco.MjModel | None = None) -> mujoco.MjModel:
    """Geometry-free arm with exactly the MockCell TCP site (for IK)."""
    full = full if full is not None else build_model()
    pos, quat = tcp_in_wrist3(full)
    s = _arm_spec(geometry=False)
    for b in s.bodies:
        if b.name != "world":
            b.gravcomp = 0.0
    s.body("wrist_3_link").add_site(name="tcp", pos=pos.tolist(), quat=quat.tolist())
    return s.compile()
