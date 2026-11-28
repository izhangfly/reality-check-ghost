"""(Mode `scene` of the det-states family: tools/gen_det_states.py covers place / roll; this file the B4 scene mode.)

Hard part-state detector data (YOLO-pose, the det_real_v3 schema) and a frozen detector benchmark, on Modal.

Mode `scene` (det_hardpose_v1): every scene is a generated one-off engine task (public kit only, built from the public
task rules: at most 4 task parts + up to 4 nut/washer clutter), reset by the engine on an engine-maxima variation
profile, then edited in place before rendering. Contents, all mixed per scene (recipes `edge`, `upright`, `sets`):

  * 1-3 nuts on edge (M12-M36), half on a side flat (the engine's `on_edge`), half rolled 10-30 deg off the flat
    onto a corner (and tilted up to 15 deg), any yaw; flat nuts of the adjacent sizes moved right next to them;
  * standing head-down bolts M16/M24/M30 over the legal spawn region, oversampling the right-tripod corner
    (x 0.80-0.93, y -0.55 to -0.20); truncated boxes are kept (labels come from the masks);
  * bolts leaning on the fixture block face, 3-8 deg past tip-over (the engine's `leaning`);
  * same-shape side-by-side sets: M16x50 + M24x70 + M30x100 lying parallel; nuts M16/M20/M24 and M30/M36;
    washers M12/M16/M20 (1-20 mm apart);
  * sizes drawn class-balanced over the kit, with nut_m16/m20 and washer_m16/m20 oversampled.

Variation at the engine maxima (variation.Profile bounds): fixture +-6 cm / +-35 deg, tripod jitter +-5 cm / +-3-5 deg,
3-4 touching clutter, all four rooms, light 4300-7300 K, tints and shades about 2x public. Views: both tripods and the
wrist at home at step 0, then the wrist 0.14 / 0.22 / 0.35 m over each hard part (side views at those arm poses kept
with p 0.2, for arm occlusion). Photometric degradation as in the detector sweep (clean p 0.75, else a degraded copy;
an extra degraded copy p 0.4).

Labels: tools/gen_det_data.py's own label code (`_label_rows`, `_keypoints_world`; team bolt keypoint convention),
so the set drops into the sweep's `_assemble` (shards data/<name>/shards/*.tar: images|labels|meta/<split>/<stem>.*,
split val = seed % 10 == 0). Every frame also gets a meta JSON (scene recipe, profile, view, wrist height, camera,
and per object: class, state, corner / set flags, mask px, truncation, true keypoints, and for a leaning bolt the
keypoints it would have standing upright) that tools/eval_det_bench.py reads.

Mode `bench` (det_bench_v1): one frame per seed, all states and recipes plus plain public-like scenes, half on the
public profile and half on the engine-maxima one, 25 % photometrically degraded; split val only; read-only (never
train on it).

    RC_DET_VOLUME=alex-det MODAL_PROFILE=jellyfishbound modal run tools/gen_det_hardpose.py::scene \
        --name det_hardpose_v1 --seeds 970000-971799 --gpus 3
    RC_DET_VOLUME=alex-det MODAL_PROFILE=jellyfishbound modal run tools/gen_det_hardpose.py::bench \
        --name det_bench_v1 --seeds 990500-990999
    python tools/gen_det_hardpose.py local --mode scene --seeds 970000-970002 --out /tmp/hp   # one-box smoke test
"""
from __future__ import annotations

import io
import json
import math
import os
import random
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAMS = ("left", "right", "wrist")
WRIST_H = (0.14, 0.22, 0.35)
CORNER = ((0.80, 0.93), (-0.55, -0.20))          # world xy box: the right-tripod corner of the spawn region
_W: dict = {}

BOLTS = ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100")
NUTS = ("nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30", "nut_m36")
WASHERS = ("washer_m12", "washer_m16", "washer_m20", "washer_m33")
# class-balanced draw weights (uniform, adjacent-size trouble classes x2)
W_NUT = {"nut_m12": 1, "nut_m16": 2, "nut_m20": 2, "nut_m24": 1, "nut_m30": 1.5, "nut_m36": 1}
W_WASHER = {"washer_m12": 1, "washer_m16": 2, "washer_m20": 2, "washer_m33": 1}
W_BOLT_UP = {"bolt_m16x50": 1, "bolt_m24x70": 1, "bolt_m30x100": 1.6}
NUT_SETS = (("nut_m16", "nut_m20", "nut_m24"), ("nut_m30", "nut_m36"))
WASHER_SET = ("washer_m12", "washer_m16", "washer_m20")


def _wchoice(rng: random.Random, w: dict) -> str:
    return rng.choices(list(w), weights=list(w.values()))[0]


def _adjacent(rng: random.Random, nut: str) -> str:
    i = NUTS.index(nut)
    return NUTS[min(max(i + rng.choice((-1, 1)), 0), len(NUTS) - 1)] if 0 < i < len(NUTS) - 1 else NUTS[1 if i == 0 else -2]


# ------------------------------------------------------------------------------------------- scene plans

def _profile_doc(rng: random.Random, kind: str) -> dict:
    """`eval` profile at the engine maxima (variation.Profile bounds), redrawn per scene."""
    return {"profile": "eval",
            "light": {"azimuth_deg": 60, "elevation_deg": [42, 84], "intensity": [0.7, 1.3], "kelvin": [4300, 7300],
                      "ambient": [0.8, 1.2]},
            "table_tint": 0.12, "fixture_shade": 0.12, "part_shade": 0.08,
            "camera_jitter": {"pos_m": 0.05, "rot_deg": round(rng.uniform(3.0, 5.0), 2)},
            "sky_rotation": True, "rooms": ["workshop", "office", "industrial_bay", "real_cell"],
            "fixture_pose": {"xy_m": 0.06, "yaw_deg": 35},
            "clutter": {"max": rng.choice((3, 4)), "touching": True},
            "notes": f"gen_det_hardpose engine-maxima profile ({kind})"}


def plan_scene(seed: int, bench: bool = False) -> dict:
    """The task JSON (engine pack format, reference layout) and the in-place edits for one scene."""
    rng = random.Random(seed * 7919 + 17)
    if bench and rng.random() < 0.2:
        recipe = "plain"
    else:
        recipe = rng.choices(("edge", "upright", "sets"), weights=(0.36, 0.34, 0.30))[0]
    parts: list[dict] = []          # {id, part, pose, corner?, wrist?}
    groups: list[list[str]] = []    # side-by-side sets / adjacent pairs: anchor first
    clutter: list[str] = []
    if recipe == "edge":
        k = rng.choice((1, 2, 2, 3))
        for i in range(k):
            parts.append({"id": f"edge{i}", "part": _wchoice(rng, W_NUT), "pose": "on_edge",
                          "corner": rng.random() < 0.5, "wrist": True})
        for i in range(4 - k):
            anchor = parts[i % k]
            pid = f"flat{i}"
            parts.append({"id": pid, "part": _adjacent(rng, anchor["part"]), "pose": "lying"})
            groups.append([anchor["id"], pid])
        clutter = [_wchoice(rng, W_NUT), _wchoice(rng, W_WASHER), _wchoice(rng, W_WASHER), _wchoice(rng, W_NUT)]
    elif recipe == "upright":
        nb = rng.choice((1, 1, 2))
        for i in range(nb):
            parts.append({"id": f"stand{i}", "part": _wchoice(rng, W_BOLT_UP), "pose": "standing",
                          "corner": i == 0 and rng.random() < 0.6, "wrist": True})
        if rng.random() < 0.7:
            parts.append({"id": "lean", "part": _wchoice(rng, W_BOLT_UP), "pose": "leaning", "wrist": True})
        while len(parts) < 4:
            if rng.random() < 0.5:
                parts.append({"id": f"edge{len(parts)}", "part": _wchoice(rng, W_NUT), "pose": "on_edge",
                              "corner": rng.random() < 0.5, "wrist": rng.random() < 0.5})
            else:
                parts.append({"id": f"wash{len(parts)}", "part": _wchoice(rng, W_WASHER), "pose": "lying"})
        clutter = [_wchoice(rng, W_WASHER), _wchoice(rng, W_NUT), _wchoice(rng, W_WASHER), _wchoice(rng, W_NUT)]
    elif recipe == "sets":
        which = rng.choices(("bolts", "nuts", "washers"), weights=(0.4, 0.35, 0.25))[0]
        if which == "bolts":
            members = list(BOLTS)
            rng.shuffle(members)
            pose = "lying"
        elif which == "nuts":
            members = list(rng.choice(NUT_SETS))
            pose = "lying"
        else:
            members = list(WASHER_SET)
            pose = "lying"
        ids = []
        for i, m in enumerate(members):
            parts.append({"id": f"set{i}", "part": m, "pose": pose, "wrist": i == 0})
            ids.append(f"set{i}")
        groups.append(ids)
        while len(parts) < 4:
            r = rng.random()
            if r < 0.45:
                parts.append({"id": f"edge{len(parts)}", "part": _wchoice(rng, W_NUT), "pose": "on_edge",
                              "corner": rng.random() < 0.5, "wrist": True})
            elif r < 0.7:
                parts.append({"id": f"stand{len(parts)}", "part": _wchoice(rng, W_BOLT_UP), "pose": "standing",
                              "corner": rng.random() < 0.4, "wrist": True})
            else:
                parts.append({"id": f"wash{len(parts)}", "part": _wchoice(rng, W_WASHER), "pose": "lying"})
        # the other set kinds as clutter (moved next to each other when the engine puts them on the table)
        clutter = list(WASHER_SET) if which != "washers" else list(rng.choice(NUT_SETS))
        clutter = (clutter + [_wchoice(rng, W_NUT)])[:4]
    else:  # plain: public-like (1-3 parts, mostly lying), for the benchmark's regression slice
        n = rng.choice((1, 2, 3))
        for i in range(n):
            kind = rng.choice(("bolt", "nut", "washer"))
            if kind == "bolt":
                parts.append({"id": f"p{i}", "part": rng.choice(BOLTS),
                              "pose": rng.choices(("lying", "standing", "leaning"), (0.7, 0.15, 0.15))[0]})
            elif kind == "nut":
                parts.append({"id": f"p{i}", "part": rng.choice(NUTS), "pose": rng.choices(("lying", "on_edge"), (0.75, 0.25))[0]})
            else:
                parts.append({"id": f"p{i}", "part": rng.choice(WASHERS), "pose": "lying"})
        clutter = [rng.choice(NUTS), rng.choice(WASHERS)]
    if sum(p["pose"] == "leaning" for p in parts) > 1:      # one block face: keep one leaning bolt
        for p in parts[1:]:
            if p["pose"] == "leaning":
                p["pose"] = "standing"
    profile = "public" if bench and rng.random() < 0.5 else "eval"
    return {"seed": seed, "recipe": recipe, "parts": parts, "groups": groups, "clutter": clutter,
            "profile": profile, "profile_doc": _profile_doc(rng, recipe) if profile == "eval" else None,
            "bench": bench}


def _layout(plan: dict, rng: random.Random, T) -> list[tuple[float, float]] | None:
    """World xy pads for the task parts that pass the engine's spawn checks (region, reach, fixture, spacing)."""
    jit = 0.004
    fx, fy = T.FOOTPRINT_X, T.FOOTPRINT_Y
    pads: list[tuple[float, float, float]] = []
    for p in plan["parts"]:
        part = T.KIT[p["part"]]
        fp = part.footprint
        for _ in range(400):
            if p.get("corner"):
                x, y = rng.uniform(*CORNER[0]), rng.uniform(*CORNER[1])
            else:
                x, y = rng.uniform(T.SPAWN_X[0] + 0.02, T.SPAWN_X[1] - 0.01), rng.uniform(T.SPAWN_Y[0] + 0.01, -0.14)
            if not (T.SPAWN_X[0] <= x - jit and x + jit <= T.SPAWN_X[1] and T.SPAWN_Y[0] <= y - jit
                    and y + jit <= T.SPAWN_Y[1]):
                continue
            if math.hypot(abs(x) + jit, abs(y) + jit) > T.SPAWN_REACH - 0.002:
                continue
            m = fp + 0.015 + 0.005
            if fx[0] - m < x + jit and x - jit < fx[1] + m and fy[0] - m < y + jit and y - jit < fy[1] + m:
                continue
            if all(math.hypot(x - a, y - b) >= fp + f2 + 2 * math.hypot(jit, jit) + 0.016 for a, b, f2 in pads):
                pads.append((x, y, fp))
                break
        else:
            return None
    return [(a, b) for a, b, _ in pads]


def task_json(plan: dict, T) -> dict | None:
    rng = random.Random(plan["seed"] * 31 + 5)
    pads = _layout(plan, rng, T)
    if pads is None:
        return None
    sx, sy = T.LAYOUT_SHIFT
    parts = []
    for p, (x, y) in zip(plan["parts"], pads):
        parts.append({"id": p["id"], "part": p["part"],
                      "spawn": {"xy": [round(x - sx, 4), round(y - sy, 4)], "jitter": [0.004, 0.004],
                                "yaw_deg": round(rng.uniform(-180, 180), 1), "yaw_jitter_deg": 0.0,
                                "pose": p["pose"]}})
    first = plan["parts"][0]["id"]
    return {"task_id": f"hp{plan['seed']}", "kind": "tabletop", "visibility": "public",
            "instruction": "Put the part in the tray.", "parts": parts,
            "goals": [{"part": first, "seat": "tray"}], "clutter": [{"part": c} for c in plan["clutter"]],
            "notes": "gen_det_states scene (detector data only; not a stand-in task)"}


# ------------------------------------------------------------------------------------------- in-place edits

def _quat_from_mat(R):
    import mujoco
    import numpy as np
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def _rot_axis(axis, ang):
    import numpy as np
    a = np.asarray(axis, float)
    a = a / max(np.linalg.norm(a), 1e-12)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def _active(e) -> list[str]:
    return [n for n in e.part_body if e.part_pose(n)[0][2] > -0.1]


def _shape(e, n, pos=None, R=None):
    import numpy as np
    from rc_engine.tasks import variation
    p, Rm = e.part_pose(n)
    return variation.shape_at(e._parts[n].part, np.asarray(p if pos is None else pos, float),
                              np.asarray(Rm if R is None else R, float).reshape(3, 3))


def _fits(e, n, pos, R, others, min_gap) -> bool:
    from rc_engine.tasks import tabletop as T
    from rc_engine.tasks import variation
    s = _shape(e, n, pos, R)
    if not e._fixture_clear(s, e.episode.fixture):
        return False
    for a, b, r in s.caps:
        for q in (a, b):
            if not (T.SPAWN_X[0] - 0.02 + r <= q[0] <= T.SPAWN_X[1] + 0.02 - r and -0.60 + r <= q[1] <= 0.28 - r):
                return False
    return all(variation.gap(s, _shape(e, o)) >= min_gap for o in others if o != n)


def _move_next_to(e, anchor: str, n: str, rng: random.Random, parallel: bool) -> bool:
    """Put part `n` 1-20 mm from `anchor` (bolts: parallel, side by side); keeps its height and tilt."""
    import numpy as np
    from rc_engine.tasks import variation
    pa, Ra = (np.asarray(v, float) for v in e.part_pose(anchor))
    Ra = Ra.reshape(3, 3)
    pn, Rn = (np.asarray(v, float) for v in e.part_pose(n))
    Rn = Rn.reshape(3, 3)
    target_gap = rng.uniform(0.001, 0.02)
    others = _active(e)
    for _ in range(24):
        if parallel:
            ax = Ra[:2, 0] / max(np.linalg.norm(Ra[:2, 0]), 1e-9)
            ya = math.atan2(ax[1], ax[0]) + (0 if rng.random() < 0.6 else math.pi) + math.radians(rng.uniform(-4, 4))
            yn = math.atan2(Rn[1, 0], Rn[0, 0])
            Rnew = _rot_axis((0, 0, 1), ya - yn) @ Rn
            d = np.array([-ax[1], ax[0]]) * rng.choice((-1, 1))
            slide = ax * rng.uniform(-0.02, 0.02)
        else:
            th = rng.uniform(-math.pi, math.pi)
            Rnew = _rot_axis((0, 0, 1), rng.uniform(-math.pi, math.pi)) @ Rn
            d = np.array([math.cos(th), math.sin(th)])
            slide = np.zeros(2)
        sa = _shape(e, anchor)
        for dist in np.arange(0.004, 0.16, 0.0015):
            xy = pa[:2] + d * dist + slide
            pos = np.array([xy[0], xy[1], pn[2]])
            if variation.gap(sa, _shape(e, n, pos, Rnew)) >= target_gap:
                if _fits(e, n, pos, Rnew, others, 0.001):
                    e._set_part(e.data, n, pos, _quat_from_mat(Rnew))
                    return True
                break
    return False


def _corner_nut(e, n: str, rng: random.Random) -> dict:
    """An on-edge nut rolled off its flat onto a corner (10-30 deg) and tilted up to 15 deg; lowest vertex on the
    table. Rendered as set (not stepped)."""
    import numpy as np
    part = e._parts[n].part
    p, R = (np.asarray(v, float) for v in e.part_pose(n))
    R = R.reshape(3, 3)
    roll = math.radians(rng.uniform(10, 30)) * rng.choice((-1, 1))
    tilt = math.radians(rng.uniform(0, 15)) * rng.choice((-1, 1))
    axis = R[:, 2]
    side = np.cross(axis, (0, 0, 1.0))
    Rn = _rot_axis(side, tilt) @ _rot_axis(axis, roll) @ R
    rc = part.across_flats / math.sqrt(3.0)
    t = 0.5 * part.thickness
    verts = np.array([[rc * math.cos(math.radians(30 + 60 * k)), rc * math.sin(math.radians(30 + 60 * k)), s * t]
                      for k in range(6) for s in (-1, 1)])
    zmin = float((verts @ Rn.T)[:, 2].min())
    pos = np.array([p[0], p[1], -zmin + 0.0003])
    if _fits(e, n, pos, Rn, _active(e), 0.0005):
        e._set_part(e.data, n, pos, _quat_from_mat(Rn))
        return {"roll_deg": round(math.degrees(roll), 1), "tilt_deg": round(math.degrees(tilt), 1)}
    return {}


def edit_scene(e, plan: dict, rng: random.Random) -> dict:
    """Side-by-side sets and adjacent pairs, then corner nuts. Returns what was done (meta)."""
    import mujoco
    done = {"moved": [], "corner": {}, "clutter_set": []}
    names = set(e.part_body)
    for g in plan["groups"]:
        bolts = all(e._parts[n].part.shape == "bolt" for n in g if n in names)
        for prev, n in zip(g, g[1:]):
            if _move_next_to(e, prev if bolts else g[0] if rng.random() < 0.5 else prev, n, rng, parallel=bolts):
                done["moved"].append(n)
    act_cl = [n for n in _active(e) if n.startswith("clutter")]
    if plan["recipe"] == "sets" and len(act_cl) >= 2:           # the clutter set side by side too
        for prev, n in zip(act_cl, act_cl[1:]):
            if _move_next_to(e, prev, n, rng, parallel=False):
                done["clutter_set"] += [m for m in (prev, n) if m not in done["clutter_set"]]
    if done["moved"] or done["clutter_set"]:
        mujoco.mj_forward(e.model, e.data)
        for _ in range(30):
            mujoco.mj_step(e.model, e.data)
    for p in plan["parts"]:
        if p.get("corner") and p["pose"] == "on_edge" and p["id"] in names:
            r = _corner_nut(e, p["id"], rng)
            if r:
                done["corner"][p["id"]] = r
    e.data.qvel[:] = 0
    mujoco.mj_forward(e.model, e.data)
    return done


# ------------------------------------------------------------------------------------------- labels + meta

def _state(e, n: str, corner: dict) -> str:
    import numpy as np
    part = e._parts[n].part
    R = np.asarray(e.part_pose(n)[1], float).reshape(3, 3)
    if part.shape == "bolt":
        az = abs(float(R[2, 0]))
        return "standing" if az > 0.9 else ("lying" if az < 0.25 else "leaning")
    if abs(float(R[2, 2])) > 0.9:
        return "flat"
    return "on_edge_corner" if n in corner else "on_edge_side"


def _standing_alt(e, n: str):
    """World keypoints (3,3) of bolt `n` standing upright head-down with its head where it is now."""
    import numpy as np
    G = _W["G"]
    part = e._parts[n].part
    _, kw = G._keypoints_world(_W["env"], n)
    R = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])     # body +x -> world -z
    head, tip = float(part.head_local_x), float(part.tip_x)
    mid = 0.5 * (head + tip)
    local = np.array([[mid - 0.5 * part.head_height, 0, 0], [head, 0, 0], [tip, 0, 0]])
    pos = np.array([kw[1][0], kw[1][1], 0.5 * (part.length + part.head_height)])
    w = pos + local @ R.T
    w[:, :2] += (kw[1][:2] - w[1][:2])
    return w


def _objects(env, masks: dict, cam: str, w: int, h: int, plan: dict, done: dict) -> list[dict]:
    import numpy as np
    e = env.env
    G = _W["G"]
    cm = masks[cam]
    out = []
    groups = {n: gi for gi, g in enumerate(plan["groups"]) for n in g}
    pmeta = {p["id"]: p for p in plan["parts"]}
    for n in e.part_body:
        if n not in cm:
            continue
        ys, xs = np.nonzero(cm[n])
        if len(xs) < 40:
            continue
        kit, kw = G._keypoints_world(env, n)
        uv, front = env.project(cam, kw)
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        pos = np.asarray(e.part_pose(n)[0], float)
        o = {"name": n, "cls": kit, "state": _state(e, n, done["corner"]), "px": int(len(xs)),
             "box": [x0, y0, x1, y1], "trunc": bool(x0 <= 0 or y0 <= 0 or x1 >= w or y1 >= h),
             "corner_region": bool(CORNER[0][0] <= pos[0] <= CORNER[0][1] and CORNER[1][0] <= pos[1] <= CORNER[1][1]),
             "set": groups.get(n, "clutter" if n in done["clutter_set"] else None),
             "kp": [[round(float(u), 2), round(float(v), 2), int(bool(f) and 0 <= u < w and 0 <= v < h)]
                    for (u, v), f in zip(uv, front)], "xyz": [round(float(c), 4) for c in pos]}
        if n in pmeta and pmeta[n]["pose"] == "standing" and o["state"] != "standing":
            o["fell"] = True
        if o["state"] == "leaning":
            au, af = env.project(cam, _standing_alt(e, n))
            o["kp_standing"] = [[round(float(u), 2), round(float(v), 2)] for u, v in au]
        out.append(o)
    ys, xs = np.nonzero(cm["fixture"])
    if len(xs) >= 40:
        seats = e.seats
        kw = np.array([[seats[s].xy[0], seats[s].xy[1], seats[s].top_z] for s in G._W["fixture_kpts"]])
        uv, front = env.project(cam, kw)
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        out.append({"name": "fixture", "cls": "fixture", "state": "fixture", "px": int(len(xs)),
                    "box": [x0, y0, x1, y1], "trunc": bool(x0 <= 0 or y0 <= 0 or x1 >= w or y1 >= h),
                    "corner_region": False, "set": None,
                    "kp": [[round(float(u), 2), round(float(v), 2), int(bool(f) and 0 <= u < w and 0 <= v < h)]
                           for (u, v), f in zip(uv, front)]})
    return out


def _cam_meta(env, cam: str) -> dict:
    c = env._camera(cam)
    return {"K": [[round(float(x), 4) for x in r] for r in c["K"]],
            "T_world_cam": [[round(float(x), 5) for x in r] for r in c["T_world_cam"]]}


# ------------------------------------------------------------------------------------------- rendering

def init_worker(classes_path: str) -> None:
    for p in (str(ROOT), str(ROOT / "tools"), os.environ.get("RC_FASTENER", str(ROOT / "submission" / "fastener_v3"))):
        if p not in sys.path:
            sys.path.insert(0, p)
    import gen_det_data as G
    from eval_fastener import limit_threads
    limit_threads()
    from rc.sim.tabletop_env import TabletopCell
    spec = json.loads(Path(classes_path).read_text())
    env = TabletopCell()
    env.max_envs = 1
    G._W["env"] = env
    G._W["name_to_id"] = spec["name_to_id"]
    G._W["fixture_kpts"] = spec["keypoints"]["fixture"]
    _W.update(G=G, env=env)


def _wrist_q(target, h: float, rng: random.Random):
    import numpy as np
    from vlm_local.classical.kinematics import HOME_Q, BoundedDampedIK, down_mat  # type: ignore
    ik = _W.setdefault("ik", BoundedDampedIK())
    p = np.array([target[0] + rng.uniform(-0.015, 0.015), target[1] + rng.uniform(-0.015, 0.015), target[2] + h])
    return np.asarray(ik.solve(p, down_mat(rng.uniform(-math.pi, math.pi)), np.asarray(HOME_Q, float)).q, float)


def render_scene(seed: int, bench: bool, sink) -> dict:
    """Plan, reset, edit and render one scene; `sink(stem, split, img, label_rows, meta)` stores each frame."""
    import mujoco
    import numpy as np
    from rc_engine.tasks import tabletop as T
    from rc_engine.tasks import variation
    G, env = _W["G"], _W["env"]
    plan = plan_scene(seed, bench)
    entry = task_json(plan, T)
    if entry is None:
        return {"seed": seed, "images": 0, "error": "layout"}
    task = T.TableTask.from_pack(entry, None)
    for old in [k for k in T.TASKS if k.startswith("hp") and k != task.task_id]:
        T.TASKS.pop(old, None)
    T.TASKS[task.task_id] = task
    if plan["profile_doc"]:
        variation._EVAL = variation.Profile.from_json(plan["profile_doc"])
    eng = env._get(task.task_id)
    eng.profile = plan["profile"]
    env.reset(task.task_id, seed)
    e = env.env
    rng = random.Random(seed * 13 + 1)
    done = edit_scene(e, plan, rng)
    split = "val" if (bench or seed % 10 == 0) else "train"
    names = set(e.part_body)
    hard = [p["id"] for p in plan["parts"] if p.get("wrist") and p["id"] in names]
    if bench:   # one frame per seed: a side view or one wrist close-up, at step 0
        r = rng.random()
        views = [(None, "left" if r < 0.35 else "right")] if r < 0.7 else []
        if not views:
            tgt = rng.choice(hard or [p["id"] for p in plan["parts"] if p["id"] in names])
            views = [((tgt, rng.choice(WRIST_H)), "wrist")]
    else:
        views = [(None, c) for c in CAMS]
        for n in hard[:4]:
            for hgt in WRIST_H:
                views.append(((n, hgt), "wrist"))
                if rng.random() < 0.2:
                    views.append(((n, hgt), rng.choice(("left", "right"))))
    base_q = np.array(e.data.qpos[:6])
    n_img, cache = 0, {}
    for vi, (arm, cam) in enumerate(views):
        if arm is None:
            q = base_q
        else:
            if arm not in cache:
                cache[arm] = _wrist_q(np.asarray(e.part_pose(arm[0])[0], float), arm[1], rng)
            q = cache[arm]
        e.data.qpos[:6] = q
        mujoco.mj_forward(e.model, e.data)
        img = np.asarray(e._obs().images[cam])
        masks = env.masks()
        h, w = img.shape[:2]
        rows = G._label_rows(env, masks, cam, w, h, 40)
        objs = _objects(env, masks, cam, w, h, plan, done)
        if arm is not None and cam == "wrist" and not any(o["name"] == arm[0] for o in objs):
            continue                                         # IK did not bring the target into view
        meta = {"seed": seed, "recipe": plan["recipe"], "profile": plan["profile"], "view": cam,
                "step0": arm is None, "wrist_h": arm[1] if arm else None, "target": arm[0] if arm else None,
                "cam": _cam_meta(env, cam), "edits": done, "objects": objs, "img_hw": [h, w],
                "room": getattr(e.episode, "room", "")}
        sink(f"hp_{seed}_{vi}_{cam}", split, img, rows, meta)
        n_img += 1
    e.data.qpos[:6] = base_q
    return {"seed": seed, "images": n_img, "recipe": plan["recipe"], "edits": {k: len(v) for k, v in done.items()}}


def degrade(img, rng: random.Random):
    """One random photometric degradation (labels unchanged), the detector sweep's recipe (tools/gen_det_hard.py)."""
    import cv2
    import numpy as np
    x = img.astype(np.float32)
    ops = [o for o in ("blur", "noise", "color", "exposure", "jpeg") if rng.random() < 0.5] or ["noise"]
    if "blur" in ops:
        if rng.random() < 0.5:
            x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.5, 2.8))
        else:
            n = rng.choice([3, 5, 7, 9, 11])
            k = np.zeros((n, n), np.float32)
            k[n // 2, :] = 1.0 / n
            M = cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), rng.uniform(0, 180), 1.0)
            k = cv2.warpAffine(k, M, (n, n))
            x = cv2.filter2D(x, -1, k / max(k.sum(), 1e-6))
    if "exposure" in ops:
        x = 255.0 * np.power(np.clip(x * rng.uniform(0.7, 1.3) / 255.0, 0, 1), rng.uniform(0.6, 1.4))
    if "color" in ops:
        x = x * np.array([rng.uniform(0.85, 1.15) for _ in range(3)], np.float32)[None, None, :]
    if "noise" in ops:
        nr = np.random.default_rng(rng.randrange(1 << 30))
        x = x + nr.normal(0.0, rng.uniform(2.0, 14.0), x.shape).astype(np.float32)
    x = np.clip(x, 0, 255).astype(np.uint8)
    q = int(rng.uniform(35, 90)) if "jpeg" in ops else 90
    return x, q, ops


class TarSink:
    """Frames into one tar shard (images|labels|meta/<split>/<stem>), with the sweep's photometric degradation."""

    def __init__(self, path: str, seed: int, bench: bool):
        self.tar = tarfile.open(path, "w")
        self.rng = random.Random(seed)
        self.bench = bench
        self.n = 0

    def _add(self, name: str, data: bytes) -> None:
        ti = tarfile.TarInfo(name)
        ti.size = len(data)
        self.tar.addfile(ti, io.BytesIO(data))

    def __call__(self, stem, split, img, rows, meta) -> None:
        from PIL import Image
        lab = ("\n".join(rows) + ("\n" if rows else "")).encode()
        if self.bench:
            outs = [("", img, 90, [])] if self.rng.random() >= 0.25 else [("_d", *degrade(img, self.rng))]
        else:
            outs = [("", img, 90, [])] if self.rng.random() < 0.75 else [("_d", *degrade(img, self.rng))]
            if self.rng.random() < 0.4:
                outs.append(("_a", *degrade(img, self.rng)))
        for suf, im, q, ops in outs:
            buf = io.BytesIO()
            Image.fromarray(im).save(buf, format="JPEG", quality=q, subsampling=0 if q >= 90 else 2)
            s = stem + suf
            self._add(f"images/{split}/{s}.jpg", buf.getvalue())
            self._add(f"labels/{split}/{s}.txt", lab)
            self._add(f"meta/{split}/{s}.json", json.dumps({**meta, "degraded": ops}).encode())
            self.n += 1

    def close(self):
        self.tar.close()


def render_group(args: tuple) -> dict:
    """Worker: a list of seeds into one local tar."""
    seeds, bench, path = args
    sink = TarSink(path, seeds[0], bench)
    out = {"path": path, "images": 0, "scenes": 0, "errors": [], "recipes": {}}
    t0 = time.time()
    for s in seeds:
        try:
            r = render_scene(int(s), bench, sink)
            if r.get("error"):
                out["errors"].append(r)
            else:
                out["scenes"] += 1
                out["recipes"][r["recipe"]] = out["recipes"].get(r["recipe"], 0) + 1
        except Exception as exc:  # noqa: BLE001
            import traceback
            out["errors"].append({"seed": s, "error": repr(exc), "tb": traceback.format_exc()[-600:]})
    sink.close()
    out["images"] = sink.n
    out["seconds"] = round(time.time() - t0)
    return out


def _seed_list(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


# ------------------------------------------------------------------------------------------- Modal

try:
    import modal
except ImportError:  # local mode only
    modal = None

if modal is not None:
    ENGINE = Path(os.environ.get("RC_ENGINE", "/home/deploy/team/pack-60b22ac/x/reality-check-practice/engine"))
    CLASSES = Path(os.environ.get("RC_CLASSES",
                                  "/home/deploy/team/weights-det-real-v3/det_real_v3/perception/classes.json"))
    IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4", "notes"]
    VOL = modal.Volume.from_name(os.environ.get("RC_DET_VOLUME", "alex-det"), create_if_missing=True)
    BASE = "/vol/team-det"
    # fallback order; RC_MODAL_GPU=cpu renders with OSMesa on CPU containers (RC_PROCS=3 per container)
    _gpus = [g for g in os.environ.get("RC_MODAL_GPU", "L40S,A10G,L4").split(",") if g and g != "cpu"]
    GPU = (_gpus if len(_gpus) > 1 else _gpus[0]) if _gpus else None
    PROCS = int(os.environ.get("RC_PROCS", "10"))
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
        .pip_install("torch==2.15.0", "torchvision==0.29.2", index_url="https://download.pytorch.org/whl/cpu")
        .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                     "scipy==1.18.1", "pyyaml==6.0.4")
        .env({"RC_ENGINE": "/engine", "RC_STORE": "/tmp/rc", "OMP_NUM_THREADS": "1",
              "MUJOCO_GL": "egl" if GPU else "osmesa", "PYOPENGL_PLATFORM": "egl" if GPU else "osmesa",
              "RC_FASTENER": "/repo/submission/fastener_v3", "RC_CLASSES": "/classes.json"})
        .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
        .add_local_file(str(CLASSES), "/classes.json")
        .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
    )
    app = modal.App(os.environ.get("RC_APP_NAME", "alex-det-states"))

    @app.function(image=image, gpu=GPU, cpu=float(PROCS + 2), memory=3072 * PROCS + 3072, timeout=3 * 3600,
                  volumes={"/vol": VOL}, max_containers=int(os.environ.get("RC_MAX_CONTAINERS", "3")), retries=1)
    def render_call(name: str, groups: list, bench: bool, call_id: str) -> dict:
        """One container: `groups` (seed lists) over PROCS spawn processes, one shard per group, to the volume."""
        import shutil
        import tempfile
        from multiprocessing import get_context
        os.chdir("/repo")
        sys.path[:0] = ["/repo", "/repo/tools"]
        tmp = Path(tempfile.mkdtemp())
        out_dir = Path(f"{BASE}/data/{name}/shards")
        out_dir.mkdir(parents=True, exist_ok=True)
        jobs = [(g, bench, str(tmp / f"{'bn' if bench else 'hp'}_{g[0]}_{g[-1]}.tar")) for g in groups]
        res = []
        with get_context("spawn").Pool(PROCS, initializer=init_worker, initargs=("/classes.json",),
                                       maxtasksperchild=4) as pool:
            for r in pool.imap_unordered(render_group, jobs):
                shutil.copy2(r["path"], out_dir / Path(r["path"]).name)
                Path(r["path"]).unlink()
                VOL.commit()
                r["errors"] = r["errors"][:3] + [{"n_more": len(r["errors"]) - 3}] * (len(r["errors"]) > 3)
                res.append(r)
                print(f"[{call_id}] shard {Path(r['path']).name}: {r['images']} imgs {r['scenes']} scenes "
                      f"{len(r['errors'])} err {r['seconds']}s", flush=True)
        return {"call": call_id, "shards": res}

    def _launch(name: str, seeds: list[int], bench: bool, calls: int, group: int) -> None:
        groups = [seeds[i:i + group] for i in range(0, len(seeds), group)]
        per = math.ceil(len(groups) / calls)
        args = [(name, groups[i:i + per], bench, f"c{k:02d}") for k, i in enumerate(range(0, len(groups), per))]
        print(f"[gen_det_hardpose] {len(seeds)} seeds, {len(groups)} shards, {len(args)} calls -> "
              f"{os.environ.get('RC_DET_VOLUME', 'alex-det')}:/team-det/data/{name}/shards gpu={GPU}", flush=True)
        t0, n, scenes, errs, recipes = time.time(), 0, 0, [], {}
        for r in render_call.starmap(args, order_outputs=False, return_exceptions=True):
            if isinstance(r, Exception):
                print(f"[gen_det_hardpose] call error {r!r}", flush=True)
                continue
            for s in r["shards"]:
                n += s["images"]
                scenes += s["scenes"]
                errs += s["errors"]
                for k, v in s["recipes"].items():
                    recipes[k] = recipes.get(k, 0) + v
            print(f"[gen_det_hardpose] {r['call']} done: total {n} images {scenes} scenes {time.time() - t0:.0f}s",
                  flush=True)
        summary = {"name": name, "seeds": [seeds[0], seeds[-1]], "scenes": scenes, "images": n, "recipes": recipes,
                   "errors": len(errs), "error_samples": errs[:5], "seconds": round(time.time() - t0), "gpu": GPU}
        print(json.dumps(summary, indent=1, default=str))
        Path(os.environ.get("RC_SUMMARY", f"/tmp/gen_det_hardpose_{name}.json")).write_text(json.dumps(summary, default=str))

    @app.local_entrypoint()
    def scene(name: str = "det_hardpose_v1", seeds: str = "970000-972199", gpus: int = 3, group: int = 12,
              calls: int = 0):
        _launch(name, _seed_list(seeds), False, calls or max(gpus, 1) * 2, group)

    @app.local_entrypoint()
    def bench(name: str = "det_bench_v1", seeds: str = "990500-990999", group: int = 25):
        _launch(name, _seed_list(seeds), True, 2, group)


def _local(argv: list[str]) -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="scene", choices=("scene", "bench"))
    ap.add_argument("--seeds", default="970000-970002")
    ap.add_argument("--out", required=True)
    ap.add_argument("--classes", default=os.environ.get(
        "RC_CLASSES", "/home/deploy/team/weights-det-real-v3/det_real_v3/perception/classes.json"))
    a = ap.parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    init_worker(a.classes)
    r = render_group((_seed_list(a.seeds), a.mode == "bench", str(Path(a.out) / "local.tar")))
    print(json.dumps(r, indent=1, default=str))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "local":
    _local(sys.argv[2:])
