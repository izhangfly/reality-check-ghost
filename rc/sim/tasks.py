"""Task families, layouts, instructions, goal poses and DR parameter sampling for MockCell."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from rc.common.types import TASK_IDS, DRConfig, TaskSpec
from rc.oracle.progress import FAMILY_STAGES
from rc.sim import scene

CUP_COLORS = ("red", "green", "blue")
BENCH = ("can", "cereal", "bread", "milk", "bottle")
BENCH_NOUN = {"can": "can", "cereal": "cereal box", "bread": "bread", "milk": "milk carton", "bottle": "bottle"}


def family_of(task_id: str) -> str:
    if task_id.startswith("bench_lift_") or task_id == "cup_lift_v0":
        return "lift"
    return {"cup_pick_red_v0": "pick", "cup_place_v0": "place", "cup_stack_v0": "stack",
            "cup_tip_v0": "tip", "cube_bin_v0": "bin"}.get(task_id, "unknown")


def noun(name: str) -> str:
    if name in BENCH_NOUN:
        return BENCH_NOUN[name]
    return name.replace("_", " ")


INSTRUCTIONS = {
    "lift": ("lift the {t}", "pick up the {t} and lift it", "raise the {t} off the table"),
    "pick": ("pick up the {t}", "pick the {t} and lift it up", "grab the {t} and lift it"),
    "place": ("put the {t} on the {d}", "place the {t} on the {d}", "move the {t} onto the {d}"),
    "stack": ("stack the {t} on the {d}", "put the {t} on top of the {d}", "place the {t} on the {d}"),
    "tip": ("tip over the {t}", "knock over the {t}", "push the {t} over"),
    "bin": ("put the {t} in the {d}", "drop the {t} into the {d}", "place the {t} in the {d}"),
}


@dataclass
class Episode:
    task_id: str
    spec: TaskSpec
    active: list[str]                                  # objects on the table (task + distractors)
    poses: dict[str, tuple[list[float], list[float]]]  # name -> (pos, quat) initial
    goal: dict[str, tuple[list[float], list[float]]]   # name -> (pos, quat) goal (moved objects only)
    tip_dir: list[float] | None
    dr: dict                                           # DRConfig as dict
    params: dict                                       # sampled DR parameters
    slip_armed: bool = False
    slip_height: float = 0.05
    table_z: float = 0.0

    def to_json(self) -> dict:
        d = asdict(self)
        d["spec"] = asdict(self.spec)
        return d


def _yaw_quat(yaw: float) -> list[float]:
    return [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]


def _quat_mul(a, b) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _axis_angle_quat(axis, angle) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    return np.array([np.cos(angle / 2), *(np.sin(angle / 2) * axis)])


SLOTS = ((0.74, -0.17), (0.74, 0.17), (0.93, -0.19), (0.93, 0.19), (0.84, 0.0), (0.70, 0.0), (0.98, 0.0),
         (0.70, -0.28), (0.70, 0.28), (0.98, -0.28), (0.98, 0.28), (0.84, -0.28), (0.84, 0.28))


def _layout(names: list[str], important: set[str], rng: np.random.Generator, s: float) -> dict[str, tuple[float, float, float]]:
    (x0, x1), (y0, y1) = scene.WORKSPACE
    fp = {n: scene.OBJ_BY_NAME[n].footprint for n in names}
    order = sorted(names, key=lambda n: -fp[n])
    for attempt in range(400):
        slack = 0.04 if attempt < 250 else 0.02
        slots = list(SLOTS)
        if s > 0:
            perm = rng.permutation(len(slots))
            slots = [slots[i] for i in perm]
        out: dict[str, tuple[float, float, float]] = {}
        ok = True
        for i, n in enumerate(order):
            placed = False
            for _ in range(60):
                cx, cy = slots[i % len(slots)]
                rx, ry = rng.uniform(x0 + fp[n] * 0.5, x1 - fp[n] * 0.5), rng.uniform(y0 + fp[n] * 0.5, y1 - fp[n] * 0.5)
                x, y = (1 - s) * cx + s * rx, (1 - s) * cy + s * ry
                yaw = float(s * rng.uniform(-np.pi, np.pi))
                good = True
                for m, (mx, my, _) in out.items():
                    need = fp[n] + fp[m] + slack
                    if n in important or m in important:
                        need += 0.03           # finger clearance around task objects
                        tall = max(scene.OBJ_BY_NAME[n].half_height, scene.OBJ_BY_NAME[m].half_height)
                        if "bin" in n or "bin" in m or tall > 0.05:
                            need += 0.04       # the low wrist passes over neighbours of the target
                    if (x - mx) ** 2 + (y - my) ** 2 < need * need:
                        good = False
                        break
                if good:
                    out[n] = (float(x), float(y), yaw)
                    placed = True
                    break
                if s == 0:
                    break
            if not placed:
                ok = False
                break
        if ok:
            return out
        if s == 0:
            s = 0.3                            # canonical slots collide: fall back to a little randomness
    raise RuntimeError(f"could not lay out {names}")


def sample_dr_params(dr: DRConfig, rng: np.random.Generator) -> dict:
    p: dict = {}
    L = dr.light
    p["light_scale"] = float(rng.uniform(1 - 0.4 * L, 1 + 0.4 * L))
    p["light_tint"] = rng.uniform(1 - 0.12 * L, 1 + 0.12 * L, 3).tolist()
    p["light_dir"] = rng.normal(0, 0.35 * L, 2).tolist()
    p["ambient_scale"] = float(rng.uniform(1 - 0.35 * L, 1 + 0.35 * L))
    T = dr.texture
    p["table_rgb"] = rng.uniform(-0.10 * T, 0.10 * T, 3).tolist()
    p["object_rgb"] = {o.name: rng.uniform(-0.07 * T, 0.07 * T, 3).tolist() for o in scene.OBJECTS}
    C = dr.camera_pose
    p["cam"] = {}
    for c in ("overhead", "left", "right", "wrist"):
        k = 0.5 if c == "wrist" else 1.0
        p["cam"][c] = {
            "dpos": (rng.uniform(-0.02, 0.02, 3) * C * k).tolist(),
            "axis": rng.normal(0, 1, 3).tolist(),
            "angle": float(np.radians(rng.uniform(-3.0, 3.0)) * C * k),
            "fov": float(rng.uniform(1 - 0.05 * dr.camera_fov, 1 + 0.05 * dr.camera_fov)),
        }
    F = dr.friction
    p["friction"] = {o.name: float(rng.uniform(1 - 0.3 * F, 1 + 0.3 * F)) for o in scene.OBJECTS}
    p["table_friction"] = float(rng.uniform(1 - 0.3 * F, 1 + 0.3 * F))
    p["table_dz"] = float(rng.uniform(-0.01, 0.01) * dr.table_height)
    p["noise_std"] = float(6.0 * dr.image_noise)
    return p


def make_episode(task_id: str, seed: int, dr: DRConfig, slip_prob: float = 0.0) -> tuple[Episode, np.random.Generator]:
    if task_id not in TASK_IDS:
        raise ValueError(f"unknown task {task_id!r}; known: {TASK_IDS}")
    rng = np.random.default_rng([int(seed), int(dr.seed), TASK_IDS.index(task_id)])
    fam = family_of(task_id)
    dest = None
    tip_dir = None
    if task_id.startswith("bench_lift_"):
        target = task_id[len("bench_lift_"):-len("_v0")]
        others = [b for b in BENCH if b != target]
        active = [target, str(rng.choice(others))]
    elif task_id == "cube_bin_v0":
        target, dest = "red_cube", "green_bin"
        active = [target, "green_bin", "blue_bin"]
    else:
        cups = [f"{c}_cup" for c in CUP_COLORS]
        active = list(cups)
        target = "red_cup" if fam == "pick" else str(rng.choice(cups))
        if fam == "place":
            plates = [f"{c}_plate" for c in CUP_COLORS]
            dest = str(rng.choice(plates))
            other = str(rng.choice([p for p in plates if p != dest]))
            active += [dest, other]
        elif fam == "stack":
            dest = str(rng.choice([c for c in cups if c != target]))
    n_d = int(min(max(dr.distractors, 0), len(scene.DISTRACTORS)))
    if n_d:
        active += [str(x) for x in rng.choice(scene.DISTRACTORS, size=n_d, replace=False)]

    important = {target} | ({dest} if dest else set())
    lay = _layout(active, important, rng, float(np.clip(dr.object_pose, 0.0, 1.0)))
    params = sample_dr_params(dr, rng)
    tz = scene.TABLE_TOP + params["table_dz"]
    poses = {}
    for n in active:
        x, y, yaw = lay[n]
        o = scene.OBJ_BY_NAME[n]
        poses[n] = ([x, y, tz + o.half_height], _yaw_quat(yaw))

    # goal poses
    goal = {}
    tp, tq = poses[target]
    to = scene.OBJ_BY_NAME[target]
    if fam in ("lift", "pick"):
        goal[target] = ([tp[0], tp[1], tp[2] + 0.15], tq)
    elif fam == "place":
        dp, _ = poses[dest]
        goal[target] = ([dp[0], dp[1], dp[2] + scene.OBJ_BY_NAME[dest].half_height + to.half_height], tq)
    elif fam == "stack":
        dp, _ = poses[dest]
        goal[target] = ([dp[0], dp[1], dp[2] + scene.OBJ_BY_NAME[dest].half_height + to.half_height], tq)
    elif fam == "bin":
        dp, _ = poses[dest]
        floor = dp[2] - scene.OBJ_BY_NAME[dest].half_height + 0.006
        goal[target] = ([dp[0], dp[1], floor + to.half_height], tq)
    elif fam == "tip":
        y = tp[1]
        tip_dir = [0.0, -1.0 if y > 0 else 1.0, 0.0]
        d = np.array(tip_dir)
        r, h = to.size[0], to.size[1]
        axis = np.cross([0.0, 0.0, 1.0], d)
        q = _quat_mul(_axis_angle_quat(axis, np.pi / 2), tq)
        c = np.array(tp[:2]) + d[:2] * h
        goal[target] = ([float(c[0]), float(c[1]), tz + r], q.tolist())

    tmpl = INSTRUCTIONS[fam][int(rng.integers(len(INSTRUCTIONS[fam])))]
    instruction = tmpl.format(t=noun(target), d=noun(dest) if dest else "")
    spec = TaskSpec(task_id=task_id, family=fam, target=target, destination=dest, instruction=instruction,
                    stages=FAMILY_STAGES[fam])
    slip_armed = bool(rng.random() < slip_prob) and fam != "tip"
    slip_height = float(rng.uniform(0.03, 0.07))
    ep = Episode(task_id=task_id, spec=spec, active=active, poses=poses, goal=goal, tip_dir=tip_dir,
                 dr=asdict(dr), params=params, slip_armed=slip_armed, slip_height=slip_height, table_z=tz)
    return ep, rng
