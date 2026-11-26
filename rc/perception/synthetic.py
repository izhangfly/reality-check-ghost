"""Synthetic multi-view table scenes for perception tests and the bench (no MuJoCo needed).

Objects live on a table in a shared 3D frame and are projected into overhead/left/right/wrist pinhole
cameras, so masks are consistent across views. A crude UR-like arm + 2-finger gripper is drawn on top.
Each scene comes with GT masks (Privileged.masks, plus "goal_overhead" for the goal render), a goal
image, a TaskSpec and a scripted episode (approach, grasp, carry, place, release) for propagation tests.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from rc.common.types import ObjectState, Privileged, Proprio, TaskSpec

W, H, F = 640, 480, 520.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
TABLE = (0.25, 0.85, -0.40, 0.40)          # x0, x1, y0, y1 (m), top at z=0
HOME_EE = np.array([0.30, 0.0, 0.45])

PALETTE = {
    "red": (200, 35, 35), "green": (40, 160, 60), "blue": (35, 70, 200), "yellow": (230, 200, 40),
    "white": (235, 235, 230), "black": (35, 35, 35), "orange": (235, 125, 30), "pink": (235, 120, 175),
    "purple": (120, 55, 160),
}

# kind, dims (m)
KINDS = {
    "cup": ("cyl", (0.035, 0.09)), "plate": ("cyl", (0.09, 0.012)), "can": ("cyl", (0.033, 0.12)),
    "bottle": ("cyl", (0.03, 0.20)), "bowl": ("cyl", (0.07, 0.05)), "coaster": ("cyl", (0.05, 0.006)),
    "cube": ("box", (0.045, 0.045, 0.045)), "milk carton": ("box", (0.065, 0.065, 0.16)),
    "cereal box": ("box", (0.06, 0.16, 0.22)), "bread": ("box", (0.12, 0.07, 0.06)),
    "bin": ("bin", (0.16, 0.16, 0.08)),
}


def look_at(C, target, up):
    C, target, up = (np.asarray(v, float) for v in (C, target, up))
    f = target - C
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    T = np.eye(4)
    T[:3, :3] = R.T
    T[:3, 3] = C
    return R, C, T          # world->cam rotation, centre, T_world_cam


CAMS = {
    "overhead": look_at((0.55, 0.0, 1.10), (0.55, 0.0, 0.0), (1, 0, 0)),
    "left": look_at((0.60, 0.78, 0.55), (0.55, 0.0, 0.03), (0, 0, 1)),
    "right": look_at((0.60, -0.78, 0.55), (0.55, 0.0, 0.03), (0, 0, 1)),
}


def project(R, C, P):
    Pc = (np.asarray(P, float) - C) @ R.T
    z = np.maximum(Pc[..., 2], 1e-3)
    u = F * Pc[..., 0] / z + W / 2
    v = F * Pc[..., 1] / z + H / 2
    return np.stack([u, v], -1), z


@dataclass
class Obj:
    name: str
    noun: str
    color: str
    pos: np.ndarray           # (x, y, z_base)
    tipped: bool = False
    yaw: float = 0.0

    @property
    def kind(self):
        return KINDS[self.noun][0]

    @property
    def dims(self):
        return KINDS[self.noun][1]

    def height(self):
        d = self.dims
        if self.tipped and self.kind == "cyl":
            return 2 * d[0]
        return d[1] if self.kind == "cyl" else d[2]

    def width(self):
        d = self.dims
        return 2 * d[0] if self.kind == "cyl" else min(d[0], d[1])

    def center(self):
        return self.pos + np.array([0, 0, self.height() / 2])


def _cyl_points(o: Obj, n=40):
    r, h = o.dims
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    if not o.tipped:
        ring = np.stack([r * np.cos(t), r * np.sin(t), np.zeros(n)], -1)
        bot = o.pos + ring
        top = bot + np.array([0, 0, h])
        return bot, top
    # axis horizontal along yaw direction, lying on the table
    ax = np.array([np.cos(o.yaw), np.sin(o.yaw), 0.0])
    perp = np.array([-np.sin(o.yaw), np.cos(o.yaw), 0.0])
    zc = o.pos + np.array([0, 0, r])
    ring = np.cos(t)[:, None] * perp * r + np.sin(t)[:, None] * np.array([0, 0, r])
    a = zc - ax * h / 2 + ring
    b = zc + ax * h / 2 + ring
    return a, b


def _box_points(o: Obj):
    sx, sy, sz = o.dims
    c, s = np.cos(o.yaw), np.sin(o.yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    xs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * np.array([sx / 2, sy / 2])
    bot = np.c_[xs, np.zeros(4)] @ Rz.T + o.pos
    top = bot + np.array([0, 0, sz])
    return bot, top


def _poly(pts):
    return np.round(pts).astype(np.int32).reshape(-1, 1, 2)


def _draw_obj(img, ids, idx, o: Obj, R, C):
    col = np.array(PALETTE[o.color], float)
    shade = lambda k: tuple(int(v) for v in np.clip(col * k, 0, 255))
    if o.kind in ("cyl",):
        a, b = _cyl_points(o)
        pa, _ = project(R, C, a)
        pb, _ = project(R, C, b)
        hull = cv2.convexHull(np.concatenate([pa, pb]).astype(np.float32))
        cv2.fillPoly(img, [_poly(hull)], shade(0.72))
        cv2.fillPoly(ids, [_poly(hull)], idx)
        # cap facing the camera: the one closer to it
        za = np.linalg.norm(a.mean(0) - C)
        zb = np.linalg.norm(b.mean(0) - C)
        cap, capp = (b, pb) if zb < za else (a, pa)
        cv2.fillPoly(img, [_poly(capp)], shade(1.0))
        if o.noun in ("cup", "bowl", "bottle", "can"):
            inner = cap.mean(0) + (cap - cap.mean(0)) * (0.8 if o.noun in ("cup", "bowl") else 0.35)
            pi, _ = project(R, C, inner)
            cv2.fillPoly(img, [_poly(pi)], shade(0.45 if o.noun in ("cup", "bowl") else 1.25))
        if o.noun == "plate":
            inner = cap.mean(0) + (cap - cap.mean(0)) * 0.7
            pi, _ = project(R, C, inner)
            cv2.polylines(img, [_poly(pi)], True, shade(0.85), 1, cv2.LINE_AA)
    else:
        bot, top = _box_points(o)
        pb, _ = project(R, C, bot)
        pt, _ = project(R, C, top)
        hull = cv2.convexHull(np.concatenate([pb, pt]).astype(np.float32))
        cv2.fillPoly(img, [_poly(hull)], shade(0.7))
        cv2.fillPoly(ids, [_poly(hull)], idx)
        # the side face closest to the camera, lighter
        cv2.fillPoly(img, [_poly(pt)], shade(1.0))
        if o.kind == "bin":
            inner = top.mean(0) + (top - top.mean(0)) * 0.82
            pi, _ = project(R, C, inner - np.array([0, 0, 0.0]))
            cv2.fillPoly(img, [_poly(pi)], shade(0.42))


def _ur_joints(ee):
    """Crude 2-link elbow-up arm in the vertical plane through the base."""
    shoulder = np.array([0.0, 0.0, 0.20])
    wrist = ee + np.array([0, 0, 0.16])
    d = wrist - shoulder
    L = np.linalg.norm(d)
    L1 = L2 = 0.42
    L = min(L, L1 + L2 - 1e-3)
    a = np.arccos(np.clip(L / (2 * L1), -1, 1))
    horiz = np.array([d[0], d[1], 0.0])
    hn = np.linalg.norm(horiz) + 1e-9
    el_dir_plane = np.arctan2(d[2], hn) + a
    elbow = shoulder + L1 * np.array([np.cos(el_dir_plane) * d[0] / hn, np.cos(el_dir_plane) * d[1] / hn,
                                      np.sin(el_dir_plane)])
    return [np.array([0, 0, 0.0]), shoulder, elbow, wrist, ee + np.array([0, 0, 0.06])]


def _draw_robot(img, mask, ee, grip, R, C):
    pts = _ur_joints(ee)
    radii = [0.065, 0.06, 0.05, 0.04]
    for (p0, p1), rad in zip(zip(pts[:-1], pts[1:]), radii):
        (q0, q1), z = project(R, C, np.stack([p0, p1]))
        th = int(max(3, 2 * F * rad / max(z.mean(), 0.2)))
        for canvas, col in ((img, (185, 188, 195)), (mask, 1)):
            cv2.line(canvas, tuple(np.round(q0).astype(int)), tuple(np.round(q1).astype(int)), col, th, cv2.LINE_AA
                     if canvas is img else cv2.LINE_8)
        for q, zz in ((q0, z[0]), (q1, z[1])):
            rr = int(max(3, F * rad * 1.1 / max(zz, 0.2)))
            cv2.circle(img, tuple(np.round(q).astype(int)), rr, (55, 65, 90), -1)
            cv2.circle(mask, tuple(np.round(q).astype(int)), rr, 1, -1)
    # gripper body + fingers (fingers along world y)
    half = 0.5 * grip * 0.085 + 0.008
    segs = [(ee + [0, 0, 0.06], ee + [0, 0, 0.025], 0.03, (60, 60, 65))]
    for s in (-1, 1):
        segs.append((ee + [0, s * half, 0.03], ee + [0, s * half, -0.025], 0.009, (35, 35, 38)))
    segs.append((ee + [0, -half, 0.03], ee + [0, half, 0.03], 0.01, (60, 60, 65)))
    for p0, p1, rad, col in segs:
        (q0, q1), z = project(R, C, np.stack([np.asarray(p0, float), np.asarray(p1, float)]))
        th = int(max(2, 2 * F * rad / max(z.mean(), 0.2)))
        cv2.line(img, tuple(np.round(q0).astype(int)), tuple(np.round(q1).astype(int)), col, th)
        cv2.line(mask, tuple(np.round(q0).astype(int)), tuple(np.round(q1).astype(int)), 1, th)


def _background(R, C, rng_seed: int):
    rng = np.random.default_rng(rng_seed)
    img = np.empty((H, W, 3), np.float32)
    img[:] = (70, 72, 78)                    # floor
    corners = np.array([[TABLE[0], TABLE[2], 0], [TABLE[1], TABLE[2], 0], [TABLE[1], TABLE[3], 0],
                        [TABLE[0], TABLE[3], 0]])
    pc, z = project(R, C, corners)
    tab = np.zeros((H, W), np.uint8)
    cv2.fillPoly(tab, [_poly(pc)], 1)
    noise = cv2.resize(rng.normal(0, 1, (12, 16)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    table = np.array((168, 140, 108), np.float32) * (1 + 0.05 * noise[..., None])
    img[tab.astype(bool)] = table[tab.astype(bool)]
    return img


def render(objs: list[Obj], ee, grip, cam: str, seed: int = 0, noise: float = 2.0,
           robot: bool = True) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    if cam == "wrist":
        R, C, _ = look_at(np.asarray(ee) + [0, 0, 0.10], np.asarray(ee) - [0, 0, 1], (1, 0, 0))
    else:
        R, C, _ = CAMS[cam]
    img = _background(R, C, seed // 1000)
    ids = np.zeros((H, W), np.int32)
    def depth(i):
        d = np.linalg.norm(objs[i].center() - C)
        if cam == "overhead":      # open bins: whatever is inside is drawn after the bin
            o = objs[i]
            for b in objs:
                if b.kind == "bin" and b is not o and np.all(np.abs(o.pos[:2] - b.pos[:2]) < np.array(b.dims[:2]) / 2):
                    d -= 10.0
        return -d
    order = sorted(range(len(objs)), key=depth)
    canvas = img.astype(np.uint8).copy()
    for i in order:
        _draw_obj(canvas, ids, i + 1, objs[i], R, C)
    rmask = np.zeros((H, W), np.uint8)
    if robot and cam != "wrist":
        _draw_robot(canvas, rmask, np.asarray(ee, float), grip, R, C)
    out = canvas.astype(np.float32)
    # soft lighting gradient + sensor noise
    yy, xx = np.mgrid[0:H, 0:W]
    out *= (1.0 - 0.12 * ((xx - W / 2) ** 2 + (yy - H / 2) ** 2) / (W * W / 4))[..., None]
    if noise > 0:
        out += np.random.default_rng(seed + 7).normal(0, noise, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    masks = {o.name: (ids == i + 1) & ~rmask.astype(bool) for i, o in enumerate(objs)}
    masks["robot"] = rmask.astype(bool)
    return out, masks


# ----------------------------------------------------------------------------- tasks
TASKS = {
    # task_id: (instruction, family, target (color, noun), destination (color, noun) or None, distractors)
    "cup_place_v0": ("put the red cup on the blue plate", "place", ("red", "cup"), ("blue", "plate"),
                     [("green", "cup")]),
    "cup_stack_v0": ("stack the green cup on the red one", "stack", ("green", "cup"), ("red", "cup"),
                     [("blue", "cup")]),
    "cup_tip_v0": ("tip over the blue cup", "tip", ("blue", "cup"), None, [("red", "cup")]),
    "cup_lift_v0": ("lift the red cup", "lift", ("red", "cup"), None, [("green", "cup")]),
    "cup_pick_red_v0": ("pick up the red cup", "pick", ("red", "cup"), None, [("blue", "cup"), ("green", "cup")]),
    "bench_lift_milk_v0": ("lift the milk", "lift", ("white", "milk carton"), None, [("red", "can")]),
    "cube_bin_v0": ("move the cube into the green bin", "bin", ("orange", "cube"), ("green", "bin"),
                    [("blue", "cube")]),
}


@dataclass
class Frame:
    step: int
    images: dict[str, np.ndarray]
    proprio: Proprio
    privileged: Privileged


@dataclass
class Scene:
    task_id: str
    seed: int
    instruction: str
    spec: TaskSpec
    goal_images: dict[str, np.ndarray]
    frames: list[Frame] = field(default_factory=list)

    @property
    def first(self) -> Frame:
        return self.frames[0]


def _layout(task_id, seed):
    instr, fam, tgt, dst, distr = TASKS[task_id]
    rng = np.random.default_rng(seed)
    objs: list[Obj] = []
    taken: list[tuple[np.ndarray, float]] = []

    def place(color, noun):
        r = 0.5 * max(KINDS[noun][1][:2]) + 0.03 if KINDS[noun][0] != "cyl" else KINDS[noun][1][0] + 0.03
        for _ in range(200):
            p = np.array([rng.uniform(0.40, 0.72), rng.uniform(-0.25, 0.25), 0.0])
            if all(np.linalg.norm(p[:2] - q[:2]) > r + rq for q, rq in taken):
                taken.append((p, r))
                return Obj(f"{color}_{noun.replace(' ', '_')}", noun, color, p)
        raise RuntimeError("layout failed")

    if dst is not None:
        objs.append(place(*dst))
    objs.append(place(*tgt))
    for d in distr:
        objs.append(place(*d))
    target = objs[1] if dst is not None else objs[0]
    dest = objs[0] if dst is not None else None
    return instr, fam, objs, target, dest


def _goal_pose(fam, target: Obj, dest: Obj | None) -> Obj:
    g = Obj(target.name, target.noun, target.color, target.pos.copy(), target.tipped, target.yaw)
    if fam in ("place", "bin") and dest is not None:
        g.pos = np.array([dest.pos[0], dest.pos[1], dest.height() if fam == "place" else 0.012])
    elif fam == "stack" and dest is not None:
        g.pos = np.array([dest.pos[0], dest.pos[1], dest.height()])
    elif fam in ("lift", "pick"):
        g.pos = target.pos + np.array([0, 0, 0.15])
    elif fam == "tip":
        g.tipped = True
        g.yaw = np.pi / 2
        g.pos = target.pos + np.array([0, 0.05, 0])
    return g


def _privileged(spec, objs, masks, goal_masks, stage, goal_obj) -> Privileged:
    states = {o.name: ObjectState(o.name, o.center(), np.array([1.0, 0, 0, 0]), None,
                                  tuple(v / 255 for v in PALETTE[o.color])) for o in objs}
    m = dict(masks)
    m["goal_overhead"] = goal_masks
    cams = {c: {"K": K.copy(), "T_world_cam": CAMS[c][2].copy(), "w": W, "h": H} for c in CAMS}
    gp = {goal_obj.name: ObjectState(goal_obj.name, goal_obj.center(), np.array([1.0, 0, 0, 0]))}
    return Privileged(states, spec, stage, 0, m, gp, cams)


def make_scene(task_id: str = "cup_place_v0", seed: int = 0, episode: bool = False,
               cams: tuple[str, ...] = ("overhead", "left", "right", "wrist")) -> Scene:
    instr, fam, objs, target, dest = _layout(task_id, seed)
    spec = TaskSpec(task_id, fam, target.name, dest.name if dest else None, instr)
    goal_obj = _goal_pose(fam, target, dest)
    goal_objs = [goal_obj if o is target else o for o in objs]
    goal_images, goal_masks = {}, {}
    for c in cams:
        if c == "wrist":
            continue
        gi, gm = render(goal_objs, HOME_EE, 1.0, c, seed=seed * 1000 + 999)
        goal_images[c] = gi
        if c == "overhead":
            goal_masks = gm

    # scripted episode: list of (ee, grip, attached)
    th = target.height()
    grasp_z = 0.5 * th if not target.tipped else target.dims[0]
    wps: list[tuple[np.ndarray, float, bool]] = []

    def go(to, grip, att, speed=0.015):
        cur = wps[-1][0] if wps else HOME_EE.copy()
        n = max(1, int(np.ceil(np.linalg.norm(to - cur) / speed)))
        for k in range(1, n + 1):
            wps.append((cur + (to - cur) * k / n, grip, att))

    def grip_to(g0, g1, att, n=6):
        cur = wps[-1][0]
        for k in range(1, n + 1):
            wps.append((cur.copy(), g0 + (g1 - g0) * k / n, att))

    wps.append((HOME_EE.copy(), 1.0, False))
    if episode:
        tp = target.pos
        g_closed = float(np.clip(target.width() / 0.085, 0.1, 0.95)) - 0.05
        go(np.array([tp[0], tp[1], 0.30]), 1.0, False)
        go(np.array([tp[0], tp[1], grasp_z]), 1.0, False)
        grip_to(1.0, g_closed, False)
        wps[-1] = (wps[-1][0], g_closed, True)
        if fam in ("place", "stack", "bin") and dest is not None:
            go(np.array([tp[0], tp[1], 0.30]), g_closed, True)
            gz = goal_obj.pos[2] + grasp_z + 0.005
            go(np.array([dest.pos[0], dest.pos[1], 0.30]), g_closed, True)
            go(np.array([dest.pos[0], dest.pos[1], gz]), g_closed, True)
            grip_to(g_closed, 1.0, False)
            go(np.array([dest.pos[0], dest.pos[1], 0.35]), 1.0, False)
        else:
            go(np.array([tp[0], tp[1], grasp_z + 0.15]), g_closed, True)
            for _ in range(10):
                wps.append((wps[-1][0].copy(), g_closed, True))

    frames = []
    attach_off = None
    for step, (ee, grip, att) in enumerate(wps):
        cur_objs = []
        for o in objs:
            if o is target and att:
                if attach_off is None:
                    attach_off = o.pos - ee
                cur_objs.append(Obj(o.name, o.noun, o.color, ee + attach_off, o.tipped, o.yaw))
            elif o is target and attach_off is not None and not att:
                # released: stays where it was let go (at the goal for place/stack)
                cur_objs.append(Obj(o.name, o.noun, o.color, goal_obj.pos.copy(), o.tipped, o.yaw))
            else:
                cur_objs.append(o)
        images, masks = {}, {}
        for c in cams:
            img, m = render(cur_objs, ee, grip, c, seed=seed * 1000 + step)
            images[c] = img
            if c != "wrist":
                masks[c] = m
        proprio = Proprio(np.zeros(6), np.zeros(6), float(grip), np.asarray(ee, float), np.array([1.0, 0, 0, 0]))
        stage = "grasped" if att else "start"
        frames.append(Frame(step, images, proprio, _privileged(spec, cur_objs, masks, goal_masks, stage, goal_obj)))
    return Scene(task_id, seed, instr, spec, goal_images, frames)
