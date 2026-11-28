"""Build the planner stress set: instructions with ground-truth engine goals, over every goal form the engine
schema allows. Pure Python (no engine import): the seat table and the kit are copied below from the event pack's
`rc_engine.tasks.tabletop` (identical in 8eda78f and f864e36).

    python tools/gen_planner_stress.py --out configs/planner_stress/stress_v1.jsonl \
        [--pack DIR ...]        # engine task JSONs (instructions / variants / when / decoys / clutter), e.g.
                                # configs/fastener_tasks_v3 or another hidden-like TRAIN pack

Sources (`source` field):
  pack:<name>   every phrasing of every task in the given engine-format task folders, on scenes drawn from the
                task's own spawn regions (+ shift, jitter, pose weights, 0-2 clutter, fixture pose jitter); phrasings
                with a `when` condition only on scenes where the condition holds (3 cm margin, like the engine).
  gen           independently written phrasings over every goal form: tray, standing in tray, own hole, own pocket,
                washer over a hole, washer on a standing bolt, bolt through a washer, 2-3 goal combinations,
                collectives, decoys, size-only, size-rank, M-size / mm / words, position (tray / robot), pose refs,
                'the other', ordered joins (incl. 'B after you A'), British/American spelling, typos, casing.

Held-out split (`half`): A = the half used while fixing the planner, B = held out. Generated cases draw every
vocabulary list (verbs, nouns, seat refs, joins, perturbations) from bank A or bank B, alternating entries, so B's
wording never appears in A. Pack cases are split by task id.

Case: {id, source, half, tier, factors{...}, instruction, parts[{kit, shape, pos, pose, material, confidence}],
       seats{id: [x, y, top_z]}, want[[part index, seat, on index | -1, pose]], ordered}
`want` is the engine's goal list in the GoalState form the judged policy hands the teacher (see
rc/perception/fastener_source.py `_plan`): seat "" for a washer on a bolt, on = the base part index.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from pathlib import Path

# ---------------------------------------------------------------- engine constants (f864e36 == 8eda78f)
FIXTURE = (0.594, 0.009, -math.pi / 2)
LAYOUT_SHIFT = (-0.066, -0.141)
SEATS0 = {"tray": (0.594, 0.0825, 0.022), "bore_m24": (0.680, 0.0018, 0.115), "bore_m16": (0.5975, 0.0018, 0.115),
          "bore_m30": (0.5115, 0.0018, 0.115), "hex_m30": (0.6715, -0.06835, 0.115),
          "hex_m36": (0.589, -0.06835, 0.115), "hex_m24": (0.5115, -0.06835, 0.115)}
KIT = {"bolt_m16x50": "bolt", "bolt_m24x70": "bolt", "bolt_m30x100": "bolt", "nut_m24": "nut", "nut_m30": "nut",
       "nut_m36": "nut", "washer_m33": "washer", "nut_m12": "nut", "nut_m16": "nut", "nut_m20": "nut",
       "washer_m12": "washer", "washer_m16": "washer", "washer_m20": "washer"}
CLUTTER = ("nut_m12", "nut_m16", "nut_m20", "washer_m12", "washer_m16", "washer_m20")
NEAREST_MARGIN = 0.03
POSE_CLS = {"lying": "lying", "standing": "standing", "leaning": "tilted", "on_edge": "on_edge"}
HOLE_RANK = ["bore_m16", "bore_m24", "bore_m30"]
POCKET_RANK = ["hex_m24", "hex_m30", "hex_m36"]


def size(kit: str) -> int:
    return int(re.search(r"_m(\d+)", kit).group(1))


def stable_hash(s: str) -> int:
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------- scenes
def jitter_seats(rng: random.Random) -> dict:
    """The fixture moves +-4 cm and turns +-15 deg about its origin (scene variation in RULES.md)."""
    dx, dy, dyaw = rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04), math.radians(rng.uniform(-15, 15))
    c, s = math.cos(dyaw), math.sin(dyaw)
    out = {}
    for k, (x, y, z) in SEATS0.items():
        rx, ry = x - FIXTURE[0], y - FIXTURE[1]
        out[k] = [round(FIXTURE[0] + dx + c * rx - s * ry, 4), round(FIXTURE[1] + dy + s * rx + c * ry, 4), z]
    return out


def part_dict(kit: str, xy, pose: str) -> dict:
    shape = KIT[kit]
    cls = POSE_CLS.get(pose, pose) if shape == "bolt" else ("on_edge" if pose == "on_edge" else "flat")
    z = {"lying": 0.012, "standing": 0.05, "tilted": 0.04, "on_edge": 0.02}.get(cls, 0.006)
    return {"kit": kit, "shape": shape, "pos": [round(xy[0], 4), round(xy[1], 4), z], "pose": cls,
            "material": None, "confidence": 0.9}


def far_enough(xy, others, d=0.06) -> bool:
    return all(math.dist(xy, o) >= d for o in others)


def add_clutter(rng: random.Random, parts: list[dict], pool, n: int) -> None:
    pool = list(pool)
    rng.shuffle(pool)
    for kit in pool[:n]:
        for _ in range(50):
            xy = (rng.uniform(0.42, 0.98), rng.uniform(-0.46, -0.12))
            if far_enough(xy, [p["pos"][:2] for p in parts]):
                parts.append(part_dict(kit, xy, "lying"))
                break


def nearest_ok(parts: list[dict], i: int, ref) -> bool:
    mine = math.dist(parts[i]["pos"][:2], ref)
    rivals = [math.dist(p["pos"][:2], ref) for j, p in enumerate(parts) if j != i and p["shape"] == parts[i]["shape"]]
    return bool(rivals) and all(r >= mine + NEAREST_MARGIN for r in rivals)


def farthest_ok(parts: list[dict], i: int, ref) -> bool:
    mine = math.dist(parts[i]["pos"][:2], ref)
    rivals = [math.dist(p["pos"][:2], ref) for j, p in enumerate(parts) if j != i and p["shape"] == parts[i]["shape"]]
    return bool(rivals) and all(r <= mine - NEAREST_MARGIN for r in rivals)


# ---------------------------------------------------------------- source: engine-format task packs
def pack_cases(pack_dir: Path, rng: random.Random, reps: int = 1, half: str = "") -> list[dict]:
    """half: force every case of this pack into one half (e.g. 'dev' / 'test'); default: split by task id."""
    out = []
    name = pack_dir.name if pack_dir.name != "pack" else f"{pack_dir.parent.name}_{pack_dir.name}"
    for f in sorted(pack_dir.glob("*.json")):
        try:
            task = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        if not isinstance(task, dict) or "task_id" not in task:
            continue
        variants = task.get("variants") or [task]
        for vi, var in enumerate(variants):
            pool = var.get("instructions") or task.get("instructions") or [task.get("instruction", "")]
            parts_spec = var.get("parts") or task["parts"]
            goals = var.get("goals") or task["goals"]
            decoys = var.get("decoys", task.get("decoys", [])) or []
            clutter_pool = [c["part"] for c in task.get("clutter", [])] or []
            for pi, entry in enumerate(pool):
                text, when = (entry, []) if isinstance(entry, str) else (entry["text"], entry.get("when", []))
                for rep in range(reps):
                    case = _pack_scene(rng, task, parts_spec, goals, decoys, clutter_pool, text, when)
                    if case is None:
                        continue
                    case.update(id=f"{name}/{task['task_id']}/v{vi}/p{pi}/r{rep}", source=f"pack:{name}",
                                half=half or ("A" if stable_hash(task["task_id"]) % 2 == 0 else "B"), tier="pack",
                                gen={"when": bool(when)})
                    out.append(case)
    return out


def _pack_scene(rng, task, parts_spec, goals, decoys, clutter_pool, text, when):
    for _ in range(80):
        seats = jitter_seats(rng)
        parts, ids = [], []
        swap = task.get("spawn_swap") and rng.random() < 0.5
        specs = list(parts_spec)
        xys = [p["spawn"]["xy"] for p in specs]
        jit = [p["spawn"].get("jitter", [0.01, 0.01]) for p in specs]
        if swap and len(specs) >= 2:
            xys[0], xys[1] = xys[1], xys[0]
            jit[0], jit[1] = jit[1], jit[0]
        for p, xy, j in zip(specs, xys, jit):
            pose = p["spawn"].get("pose", "lying")
            if isinstance(pose, dict):
                pose = rng.choices(list(pose), weights=list(pose.values()))[0]
            wxy = (xy[0] + LAYOUT_SHIFT[0] + rng.uniform(-j[0], j[0]), xy[1] + LAYOUT_SHIFT[1] + rng.uniform(-j[1], j[1]))
            parts.append(part_dict(p["part"], wxy, pose))
            ids.append(p["id"])
        add_clutter(rng, parts, clutter_pool, rng.choice([0, 1, 1, 2]) if clutter_pool else 0)
        ok = True
        for cond in when:
            kind, pid, ref = cond.split(":")
            refxy = seats["tray"][:2] if ref == "tray" else (0.0, 0.0)
            # the engine checks the task parts and the clutter alike (variation.check_conditions on the scene)
            ok &= kind == "nearest" and pid in ids and nearest_ok(parts, ids.index(pid), refxy)
        if not ok:
            continue
        want = [[ids.index(g["part"]), g.get("seat", ""), ids.index(g["on"]) if g.get("on") else -1, g.get("pose", "")]
                for g in goals]
        return {"instruction": text, "parts": parts, "seats": seats, "want": want, "ordered": bool(task.get("ordered")),
                "decoy": bool(decoys)}
    return None


# ---------------------------------------------------------------- source: generated phrasings
# Every list is split by alternation into bank A (even entries) and bank B (odd entries).
V = {
    "tray": ["Put {p} in {T}", "Place {p} in {T}", "Move {p} to {T}", "Drop {p} into {T}", "Set {p} down in {T}",
             "Pick up {p} and place it in {T}", "Transfer {p} to {T}", "Carry {p} over to {T}", "Lay {p} in {T}",
             "Deposit {p} in {T}", "Get {p} into {T}", "Bring {p} over to {T}", "Grab {p} and drop it in {T}",
             "Pop {p} into {T}", "Take {p} and put it into {T}", "Leave {p} in {T}", "Pick {p} up and set it in {T}",
             "Tidy {p} away into {T}", "Relocate {p} to {T}", "Put {p} into {T}"],
    "tray_noun": ["the tray", "the fixture tray", "the tray", "the tray on the fixture", "the tray", "the parts tray",
                  "the fixture's tray", "the shallow tray", "the tray", "the tray of the fixture"],
    "stand": ["Stand {p} on its head in {T}", "Put {p} in {T} standing on its head", "Place {p} upright in {T}",
              "Stand {p} upright in {T}", "Set {p} head-down in {T}", "Put {p} in {T} so it stands on its head",
              "Stand {p} up in {T}", "Place {p} in {T}, standing upright", "Stand {p} vertically in {T}",
              "Put {p} into {T} head down", "Make {p} stand on its head inside {T}",
              "Place {p} in {T} and leave it standing on its head", "Stand {p} on its head inside {T}",
              "Set {p} upright in {T}, resting on its head"],
    "bore": ["Insert {p} into {H}", "Put {p} in {H}", "Seat {p} in {H}", "Place {p} in {H}", "Stand {p} in {H}",
             "Drop {p} into {H}", "Slide {p} into {H}", "Fit {p} into {H}", "Push {p} into {H}", "Lower {p} into {H}",
             "Slot {p} into {H}", "Stand {p} head up in {H}", "Insert {p} head up into {H}", "Put {p} into {H}, head up",
             "Mount {p} in {H}", "Plug {p} into {H}", "Set {p} into {H}", "Stick {p} in {H}"],
    "hole_noun": ["hole", "hole", "bore", "hole", "opening", "hole", "round hole", "hole", "vertical hole", "hole"],
    "hole_own": ["its {h}", "its matching {h}", "the {h} that matches its size", "the {h} that fits it",
                 "the correct {h}", "the right-sized {h}", "the matching {h}", "the {h} of the same size",
                 "its own {h}", "the {h} sized for it", "the {h} made for it", "the {h} that suits it",
                 "the {h} that matches it", "the proper {h}"],
    "pocket": ["Seat {p} in {K}", "Put {p} in {K}", "Place {p} flat in {K}", "Press {p} flat into {K}",
               "Set {p} into {K}", "Drop {p} into {K}", "Fit {p} into {K}", "Lay {p} flat in {K}",
               "Push {p} down into {K}", "Slot {p} into {K}", "Nest {p} in {K}", "Lower {p} into {K}",
               "Insert {p} into {K}", "Put {p} flat into {K}", "Settle {p} into {K}", "Place {p} in {K}"],
    "pocket_noun": ["hex pocket", "hexagonal pocket", "hex pocket", "hex recess", "hex pocket", "hex-shaped pocket",
                    "hex slot", "hexagon pocket", "hex pocket", "nut pocket", "hex cavity", "hexagonal recess",
                    "hex pocket", "six-sided pocket"],
    "pocket_own": ["its {k}", "its matching {k}", "the {k} that matches its size", "the {k} that fits it",
                   "the correct {k}", "the matching {k}", "the {k} of the same size", "its own {k}",
                   "the right-sized {k}", "the {k} that suits it", "the {k} made for it", "the {k} sized for it"],
    "over": ["Lay {p} flat over {H}", "Place {p} over {H}", "Put {p} on top of {H}", "Centre {p} over {H}",
             "Center {p} over {H}", "Lay {p} on the fixture over {H}", "Cover {H} with {p}", "Put {p} down over {H}",
             "Set {p} flat on top of {H}", "Place {p} so that it covers {H}", "Rest {p} over the mouth of {H}",
             "Lay {p} across {H}", "Put {p} flat over {H}", "Position {p} over {H}"],
    "onbolt": ["Slide {p} onto {B}", "Put {p} on {B}", "Drop {p} over {B}", "Thread {p} onto {B}",
               "Place {p} over the shank of {B}", "Fit {p} around {B}", "Lower {p} onto {B}", "Put {p} on top of {B}",
               "Slip {p} down over {B}", "Stack {p} on {B}", "Put {p} onto {B}", "Place {p} on {B}"],
    "through1": ["Put {p} through {W} into {H}", "Insert {p} into {H} through {W}", "Pass {p} through {W} and into {H}",
                 "Push {p} through {W} into {H}", "Slide {p} through {W} down into {H}",
                 "Insert {p} through {W} into {H}", "Drop {p} through {W} into {H}", "Seat {p} in {H} through {W}"],
    "through2": ["insert {p} through it", "push {p} through the washer into the same hole", "put {p} through it",
                 "slide {p} down through the washer", "insert {p} into that hole through the washer",
                 "drop {p} through the washer", "push {p} through it into the hole", "pass {p} through the washer"],
    "join_u": [" and ", ", and ", ". Also, ", "; ", ", and also ", ". ", " and also ", ", plus "],
    "join_o": [", then ", " and then ", ". Then ", ". After that, ", "; then ", ". Next, ", ", and after that ",
               ". Afterwards, ", ", then ", "; after that, ", ". Once that is done, ", ", and then "],
    "join_o_wrap": ["First {a}, then {b}", "{a}. When you are done, {b}", "1) {a}. 2) {b}",
                    "Start with this: {a}. Then {b}", "Step one: {a}. Step two: {b}", "{a} first, and then {b}"],
    "after_rev": ["{B} after you {a}", "{B}, but only after you {a}", "{B} once you {a}", "{B} after you have {a_pp}"],
    "collect": ["Put {all} in {their}", "Place {all} in {their}", "Move {all} into {their}", "Sort {all} into {their}",
                "Seat {all} in {their}", "Insert {all} into {their}", "Put {all} into {their}", "Fit {all} into {their}"],
    "smallw": ["smaller", "shorter", "smaller", "little", "smaller", "thinner"],
    "largew": ["larger", "bigger", "larger", "longer", "larger", "thicker"],
    "smallestw": ["smallest", "shortest", "smallest", "littlest", "smallest", "thinnest"],
    "largestw": ["largest", "biggest", "largest", "longest", "largest", "thickest"],
    "midw": ["middle-sized", "medium-sized", "middle", "mid-sized", "medium", "middle-size"],
    "holebig": ["largest", "biggest", "widest", "big", "largest", "large"],
    "holesmall": ["smallest", "narrowest", "small", "smallest", "tiniest", "little"],
    "holemid": ["medium-sized", "middle", "mid-sized", "middle-sized", "medium", "middle-size"],
}
NUM_WORDS = {12: "twelve", 16: "sixteen", 20: "twenty", 24: "twenty-four", 30: "thirty", 33: "thirty-three",
             36: "thirty-six"}
LENGTHS = {16: 50, 24: 70, 30: 100}


def bank(key: str, half: str) -> list:
    items = V[key]
    return items[0::2] if half == "A" else items[1::2]


def pick(rng, key, half):
    return rng.choice(bank(key, half))


def size_abs_text(rng, kit, half) -> tuple[str, str]:
    """('M16', style) in many spellings."""
    m = size(kit)
    styles_a = [("M{m}", "M"), ("m{m}", "m_lower"), ("{m} mm", "mm"), ("{m}-millimetre", "mm_word_gb"),
                ("M{m}x{L}", "MxL"), ("{w}-millimetre", "num_word"), ("M {m}", "M_space")]
    styles_b = [("M{m}", "M"), ("{m}mm", "mm_nospace"), ("{m}-mm", "mm_dash"), ("{m}-millimeter", "mm_word_us"),
                ("M{m} × {L}", "MxL_unicode"), ("M-{m}", "M_dash"), ("{w} millimeter", "num_word")]
    styles = styles_a if half == "A" else styles_b
    if KIT[kit] != "bolt":
        styles = [s for s in styles if "{L}" not in s[0]]
    fmt, style = rng.choice(styles)
    return fmt.format(m=m, L=LENGTHS.get(m, ""), w=NUM_WORDS.get(m, str(m))), style


class Scene:
    def __init__(self, rng: random.Random, kits: list[str], poses: list[str] | None = None, n_clutter: int = 0,
                 clutter_shapes: tuple = ("nut", "washer")):
        self.seats = jitter_seats(rng)
        self.parts: list[dict] = []
        for k, kit in enumerate(kits):
            pose = poses[k] if poses and poses[k] else self._pose(rng, KIT[kit])
            for _ in range(80):
                xy = (rng.uniform(0.40, 0.98), rng.uniform(-0.46, -0.10))
                if far_enough(xy, [p["pos"][:2] for p in self.parts]):
                    break
            self.parts.append(part_dict(kit, xy, pose))
        self.n_task = len(self.parts)
        add_clutter(rng, self.parts, [c for c in CLUTTER if KIT[c] in clutter_shapes], n_clutter)

    @staticmethod
    def _pose(rng, shape):
        if shape == "bolt":
            return rng.choices(["lying", "standing", "leaning"], weights=[2, 1, 1])[0]
        if shape == "nut":
            return rng.choices(["lying", "on_edge"], weights=[7, 3])[0]
        return "lying"

    def same(self, i):
        return [j for j, p in enumerate(self.parts) if p["shape"] == self.parts[i]["shape"]]


def part_ref(rng, sc: Scene, i: int, half: str, style: str | None = None) -> tuple[str, str] | None:
    """A reference that picks out part i alone among the visible parts (clutter included)."""
    p = sc.parts[i]
    kind = p["shape"]
    same = sc.same(i)
    sizes = sorted({size(sc.parts[j]["kit"]) for j in same})
    my = size(p["kit"])
    uniq_size = sum(size(sc.parts[j]["kit"]) == my for j in same) == 1
    opts = []
    if len(same) == 1:
        opts += ["shape"] * 3
    if uniq_size:
        opts += ["size_abs"] * 2
        if len(sizes) == len(same) and len(same) in (2, 3):     # "middle" only means something with three
            opts += ["size_rank"] * 2
    tray = tuple(sc.seats["tray"][:2])
    if len(same) >= 2:
        if nearest_ok(sc.parts, i, tray):
            opts.append("near_tray")
        if nearest_ok(sc.parts, i, (0.0, 0.0)):
            opts.append("near_robot")
        if len(same) == 2 and farthest_ok(sc.parts, i, tray):
            opts.append("far_tray")
        poses = [sc.parts[j]["pose"] for j in same]
        if poses.count(p["pose"]) == 1:
            opts.append("pose")
        ys = [sc.parts[j]["pos"][1] for j in same if j != i]
        if len(same) == 2 and all(abs(p["pos"][1] - y) > 0.05 for y in ys):
            opts.append("left_right")
    if style is not None:
        if style not in opts:
            return None
        s = style
    else:
        if not opts:
            return None
        s = rng.choice(opts)
    if s == "shape":
        return rng.choice([f"the {kind}", f"the {kind}", f"the {kind}"] + ([f"the hex {kind}"] if kind == "nut" and half == "B" else [])
                          + ([f"the flat {kind}"] if kind == "washer" and half == "A" else [])), s
    if s == "size_abs":
        t, st = size_abs_text(rng, p["kit"], half)
        if rng.random() < 0.15:
            return (f"the {kind} marked {t}" if half == "A" else f"the {t}-size {kind}"), "size_abs:" + st
        return f"the {t} {kind}", "size_abs:" + st
    if s == "size_rank":
        if len(sizes) == 2:
            w = pick(rng, "smallw" if my == sizes[0] else "largew", half)
            if kind != "bolt" and w in ("shorter", "longer", "thinner", "thicker"):
                w = "smaller" if my == sizes[0] else "larger"
            if rng.random() < 0.3:
                return f"the {w} of the two {kind}s", "size_rank:partitive"
            return f"the {w} {kind}", "size_rank:2"
        key = "smallestw" if my == sizes[0] else ("largestw" if my == sizes[-1] else "midw")
        w = pick(rng, key, half)
        if kind != "bolt" and w in ("shortest", "longest", "thinnest", "thickest"):
            w = {"smallestw": "smallest", "largestw": "largest"}.get(key, w)
        if rng.random() < 0.25 and key != "midw":
            return f"the {w} of the {kind}s", "size_rank:partitive3"
        return f"the {w} {kind}", f"size_rank:{len(sizes)}"
    if s == "near_tray":
        return rng.choice([f"the {kind} nearer the tray", f"the {kind} closest to the tray", f"the {kind} nearest the tray"]
                          if half == "A" else [f"the {kind} nearest to the tray", f"the {kind} closer to the tray",
                                               f"the {kind} that is nearest the tray"]), s
    if s == "near_robot":
        return rng.choice([f"the {kind} nearest the robot", f"the {kind} closest to the robot"]
                          if half == "A" else [f"the {kind} closer to the robot", f"the {kind} nearest to the robot"]), s
    if s == "far_tray":
        return rng.choice([f"the {kind} farther from the tray"] if half == "A" else [f"the {kind} further from the tray"]), s
    if s == "pose":
        cls = p["pose"]
        words = {"lying": ["lying", "the {k} lying on its side"], "standing": ["standing", "upright"],
                 "tilted": ["leaning", "the {k} leaning against the fixture"],
                 "on_edge": ["the {k} standing on its edge", "the {k} on its edge"], "flat": ["flat", "the {k} lying flat"]}
        w = words.get(cls, [cls])[0 if half == "A" else -1]
        return (w.format(k=kind) if w.startswith("the ") else f"the {w} {kind}"), "pose:" + cls
    if s == "left_right":
        others = [sc.parts[j]["pos"][1] for j in same if j != i]
        left = p["pos"][1] > max(others)            # the robot looks along +x: +y is its left
        return f"the {kind} on the {'left' if left else 'right'}", s
    return None


def seat_ref(rng, kind: str, seat: str, part_kit: str | None, half: str, allow_own=True) -> tuple[str, str]:
    """Text for a hole / pocket. kind: 'hole' | 'pocket'. Own-size refs only when the part's own seat."""
    noun = pick(rng, "hole_noun" if kind == "hole" else "pocket_noun", half)
    rank = HOLE_RANK if kind == "hole" else POCKET_RANK
    own = part_kit is not None and f"{'bore' if kind == 'hole' else 'hex'}_m{size(part_kit)}" == seat
    opts = (["own"] * 3 if own and allow_own else []) + ["abs", "rank"]
    s = rng.choice(opts)
    m = size(seat)
    if s == "own":
        t = pick(rng, "hole_own" if kind == "hole" else "pocket_own", half)
        return t.format(h=noun, k=noun), "own"
    if s == "abs":
        if kind == "hole" and rng.random() < 0.2:
            return (f"the {noun} for the M{m} bolt" if half == "A" else f"the M{m} bolt's {noun}"), "abs:for_bolt"
        if kind == "pocket" and rng.random() < 0.2:
            return (f"the {noun} for the M{m} nut" if half == "A" else f"the M{m} nut's {noun}"), "abs:for_nut"
        mm = rng.random() < 0.15
        return (f"the {m} mm {noun}" if mm else f"the M{m} {noun}"), "abs:mm" if mm else "abs:M"
    idx = rank.index(seat)
    key = ["holesmall", "holemid", "holebig"][idx]
    w = pick(rng, key, half)
    return f"the {w} {noun}", "rank"


def cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def clause(rng, sc: Scene, goal, half, refstyle=None) -> tuple[str, dict] | None:
    """One goal -> (clause, tags). goal: (i, seat, on, pose)."""
    i, seat, on, pose = goal
    r = part_ref(rng, sc, i, half, refstyle)
    if r is None:
        return None
    p, pst = r
    kit = sc.parts[i]["kit"]
    tags = {"part_ref": pst.split(":")[0], "part_ref_detail": pst}
    if seat == "tray":
        T = pick(rng, "tray_noun", half)
        t = pick(rng, "stand" if pose == "standing" else "tray", half)
        return t.format(p=p, T=T), {**tags, "seat_ref": "tray"}
    if seat.startswith("hex_"):
        K, sst = seat_ref(rng, "pocket", seat, kit, half)
        return pick(rng, "pocket", half).format(p=p, K=K), {**tags, "seat_ref": sst}
    if seat.startswith("bore_") and sc.parts[i]["shape"] == "washer":
        H, sst = seat_ref(rng, "hole", seat, None, half)
        return pick(rng, "over", half).format(p=p, H=H), {**tags, "seat_ref": sst}
    if seat.startswith("bore_") and on < 0:
        H, sst = seat_ref(rng, "hole", seat, kit, half)
        return pick(rng, "bore", half).format(p=p, H=H), {**tags, "seat_ref": sst}
    if seat == "" and on >= 0:
        rb = part_ref(rng, sc, on, half)
        if rb is None:
            return None
        return pick(rng, "onbolt", half).format(p=p, B=rb[0]), {**tags, "seat_ref": "on_bolt:" + rb[1]}
    return None


NEG_A = [" Leave {d} where it is.", " Do not move {d}.", " Ignore {d}.", ", but not {d}.", " Avoid {d}.",
         " Keep {d} out of the fixture.", " {D} is a decoy: leave it alone.", ", leaving {d} on the table."]
NEG_B = [" Don't touch {d}.", " {D} stays where it is.", " Leave {d} alone.", ", not {d}.",
         " Do not put {d} anywhere.", " Make sure {d} does not go into any hole.", " {D} is a distractor.",
         ", and leave {d} untouched."]


def lower_first(s: str) -> str:
    return s[:1].lower() + s[1:] if not s[:2].isupper() else s


PP = {"Put": "put", "Place": "placed", "Insert": "inserted", "Seat": "seated", "Lay": "laid", "Drop": "dropped",
      "Set": "set", "Move": "moved", "Slide": "slid", "Press": "pressed", "Fit": "fitted", "Stand": "stood",
      "Push": "pushed", "Lower": "lowered", "Slot": "slotted", "Centre": "centred", "Center": "centered"}


def perturb(rng, text: str, half: str) -> tuple[str, str]:
    kinds_a = ["none"] * 10 + ["lower", "nodot", "typo_other", "typo_key", "please", "caps", "spaces"]
    kinds_b = ["none"] * 10 + ["lower", "nodot", "typo_other", "typo_key", "robot_prefix", "trailing", "exclaim"]
    k = rng.choice(kinds_a if half == "A" else kinds_b)
    if k == "none":
        return text, k
    if k == "lower":
        return text.lower(), k
    if k == "nodot":
        return text.rstrip("."), k
    if k == "caps":
        return text.upper(), k
    if k == "spaces":
        return re.sub(" ", "  ", text, count=2), k
    if k == "please":
        return "Please " + lower_first(text), k
    if k == "robot_prefix":
        return "Robot, " + lower_first(text), k
    if k == "trailing":
        return text.rstrip(".") + ", thanks.", k
    if k == "exclaim":
        return text.rstrip(".") + "!", k
    words = text.split(" ")
    key = re.compile(r"^(bolts?|nuts?|washers?|tray|holes?|pockets?)([.,;]?)$", re.I)
    if k == "typo_key":
        idx = [j for j, w in enumerate(words) if key.match(w) and len(key.match(w).group(1)) >= 4]
        if idx:
            j = rng.choice(idx)
            m = key.match(words[j])
            w = m.group(1)
            a = rng.randrange(1, len(w) - 1)
            w2 = w[:a] + w[a + 1] + w[a] + w[a + 2:] if a + 1 < len(w) else w[:-1]
            words[j] = w2 + m.group(2)
            return " ".join(words), k
        k = "typo_other"
    idx = [j for j, w in enumerate(words) if len(w) >= 6 and w.isalpha() and not key.match(w)]
    if not idx:
        return text, "none"
    j = rng.choice(idx)
    w = words[j]
    a = rng.randrange(1, len(w) - 2)
    words[j] = w[:a] + w[a + 1] + w[a] + w[a + 2:]
    return " ".join(words), "typo_other"


def join_clauses(rng, cls: list[str], ordered: bool, half: str) -> tuple[str, str]:
    if len(cls) == 1:
        return cap(cls[0]) + ".", "single"
    if ordered:
        r = rng.random()
        if r < 0.2 and len(cls) == 2:
            t = pick(rng, "join_o_wrap", half)
            return cap(t.format(a=lower_first(cls[0]), b=lower_first(cls[1]))) + ".", "o_wrap"
        if r < 0.32 and len(cls) == 2:
            t = pick(rng, "after_rev", half)
            a = lower_first(cls[0])
            v = a.split(" ")[0]
            a_pp = " ".join([PP.get(cap(v), v + "ed")] + a.split(" ")[1:])
            return cap(t.format(B=cls[1], a=a, a_pp=a_pp)) + ".", "o_after_rev"
        out = cap(cls[0])
        for c in cls[1:]:
            j = pick(rng, "join_o", half)
            out += j + (cap(c) if j.endswith(". ") or j.endswith(": ") else lower_first(c))
        return out + ".", "o_join"
    out = cap(cls[0])
    for k, c in enumerate(cls[1:]):
        j = pick(rng, "join_u", half)
        if len(cls) == 3 and k == 0 and j in (" and ", ", and "):
            j = ", "
        out += j + (cap(c) if j.endswith(". ") else lower_first(c))
    return out + ".", "u_join"


def gen_cases(rng: random.Random, n_per_form: int) -> list[dict]:
    out = []
    forms = ["tray", "tray_standing", "bore", "pocket", "washer_hole", "washer_on_bolt", "bolt_through",
             "multi2", "multi3", "collective", "tray_distractor"]
    for form in forms:
        made, tries = 0, 0
        while made < n_per_form and tries < n_per_form * 40:
            tries += 1
            half = "AB"[made % 2]
            c = _gen_one(rng, form, half)
            if c is None:
                continue
            c.update(id=f"gen/{form}/{made:04d}", source="gen", half=half)
            out.append(c)
            made += 1
    return out


BOLTS = ["bolt_m16x50", "bolt_m24x70", "bolt_m30x100"]
NUTS = ["nut_m24", "nut_m30", "nut_m36"]


def _own(kit):
    return ("bore_m" if KIT[kit] == "bolt" else "hex_m") + str(size(kit))


def _gen_one(rng, form, half):
    tags = {}
    ordered = False
    decoy = False
    neg = ""
    n_clutter = rng.choice([0, 0, 1, 2])
    if form in ("tray", "tray_standing", "bore", "pocket", "tray_distractor"):
        if form == "tray":
            kit = rng.choice(BOLTS + NUTS + ["washer_m33"] * 2 + ["nut_m16", "washer_m20"])
        elif form in ("tray_standing",):
            kit = rng.choice(BOLTS)
        elif form == "bore":
            kit = rng.choice(BOLTS)
        elif form == "pocket":
            kit = rng.choice(NUTS)
        else:
            kit = rng.choice(BOLTS + NUTS)
        kits = [kit]
        n_dec = rng.choice([0, 1, 1, 2]) if form != "tray_distractor" else rng.choice([1, 2])
        same_pool = [k for k in (BOLTS if KIT[kit] == "bolt" else NUTS if KIT[kit] == "nut" else []) if k != kit]
        other_pool = [k for k in BOLTS + NUTS + ["washer_m33"] if KIT[k] != KIT[kit]]
        for _ in range(n_dec):
            if same_pool and rng.random() < 0.6:
                k2 = rng.choice(same_pool)
                same_pool.remove(k2)
            else:
                k2 = rng.choice(other_pool)
            if k2 not in kits:
                kits.append(k2)
        decoy = len(kits) > 1
        sc = Scene(rng, kits, n_clutter=n_clutter)
        seat = "tray" if form in ("tray", "tray_standing", "tray_distractor") else _own(kit)
        if form == "bore" and kit == "bolt_m24x70" and rng.random() < 0.25:
            seat = "bore_m30"                     # the M24 fits the M30 hole too (engine _check_fit)
        goals = [(0, seat, -1, "standing" if form == "tray_standing" else "")]
    elif form == "washer_hole":
        seat = rng.choice(HOLE_RANK)
        kits = ["washer_m33"] + ([rng.choice(BOLTS + NUTS)] if rng.random() < 0.4 else [])
        decoy = len(kits) > 1
        sc = Scene(rng, kits, n_clutter=n_clutter, clutter_shapes=("nut",))
        goals = [(0, seat, -1, "")]
    elif form == "washer_on_bolt":
        b = rng.choice(["bolt_m30x100", "bolt_m30x100", "bolt_m24x70"])
        kits = ["washer_m33", b] + ([rng.choice([k for k in BOLTS if k != b])] if rng.random() < 0.4 else [])
        poses = ["lying", "standing"] + (["lying"] if len(kits) > 2 else [])
        sc = Scene(rng, kits, poses, n_clutter=n_clutter, clutter_shapes=("nut",))
        goals = [(0, "", 1, "")]
    elif form == "bolt_through":
        b = rng.choice(["bolt_m30x100", "bolt_m30x100", "bolt_m24x70"])
        seat = "bore_m30" if b == "bolt_m30x100" else rng.choice(["bore_m24", "bore_m24", "bore_m30"])
        kits = ["washer_m33", b] + ([rng.choice([k for k in BOLTS if k != b])] if rng.random() < 0.3 else [])
        decoy = len(kits) > 2
        sc = Scene(rng, kits, n_clutter=n_clutter, clutter_shapes=("nut",))
        goals = [(0, seat, -1, ""), (1, seat, 0, "")]
        ordered = rng.random() < 0.5
        tags["through_style"] = ""
    elif form in ("multi2", "multi3"):
        n = 2 if form == "multi2" else 3
        pool = []
        for k in BOLTS:
            pool.append((k, _own(k)))
            pool.append((k, "tray"))
        for k in NUTS:
            pool.append((k, _own(k)))
            pool.append((k, "tray"))
        pool.append(("washer_m33", "tray"))
        for s in HOLE_RANK:
            pool.append(("washer_m33", s))
        for _ in range(30):
            sel = rng.sample(pool, n)
            ks = [k for k, _ in sel]
            seats = [s for _, s in sel if s != "tray"]
            if len(set(ks)) == n and len(set(seats)) == len(seats):
                break
        else:
            return None
        kits = ks[:]
        if rng.random() < 0.4 and len(kits) < 4:
            extra = [k for k in BOLTS + NUTS if k not in kits]
            kits.append(rng.choice(extra))
            decoy = True
        sc = Scene(rng, kits, n_clutter=rng.choice([0, 1]))
        goals = [(j, s, -1, "") for j, (_, s) in enumerate(sel)]
        ordered = rng.random() < 0.35
    elif form == "collective":
        shape = rng.choice(["bolt", "nut"])
        allk = BOLTS if shape == "bolt" else NUTS
        n = rng.choice([2, 2, 3])
        kits = rng.sample(allk, n)
        dest = rng.choice(["own", "own", "tray"])
        sc = Scene(rng, kits, n_clutter=n_clutter, clutter_shapes=("washer",) if shape == "nut" else ("nut", "washer"))
        goals = [(j, _own(k) if dest == "own" else "tray", -1, "") for j, k in enumerate(kits)]
        q = {2: ["both {s}s", "the two {s}s", "each {s}", "the {s}s", "both of the {s}s", "the pair of {s}s"],
             3: ["all three {s}s", "every {s}", "the three {s}s", "each {s}", "all the {s}s", "all of the {s}s"]}[n]
        qa = q[0::2] if half == "A" else q[1::2]
        allp = rng.choice(qa).format(s=shape)
        if dest == "tray":
            text = cap(pick(rng, "tray", half).format(p=allp, T=pick(rng, "tray_noun", half))) + "."
            sref = "tray"
        else:
            noun = pick(rng, "hole_noun" if shape == "bolt" else "pocket_noun", half)
            sing = allp.startswith(("each", "every"))
            their = rng.choice([f"its matching {noun}", f"the {noun} that fits it", f"its own {noun}"] if sing else
                               [f"their matching {noun}s", f"the {noun}s that fit them", f"their own {noun}s",
                                f"their {noun}s", f"the matching {noun}s"])
            text = cap(pick(rng, "collect", half).format(all=allp, their=their)) + "."
            sref = "own_collective"
        text, pt = perturb(rng, text, half)
        return _case(sc, goals, False, text, {"part_ref": "collective", "part_ref_detail": allp, "seat_ref": sref,
                                               "join": "collective", "perturb": pt}, decoy=False, tier="paraphrase")
    else:
        return None
    # ---- render clauses
    cls, ctags = [], []
    if form == "bolt_through":
        rw = part_ref(rng, sc, 0, half)
        rb = part_ref(rng, sc, 1, half)
        if rw is None or rb is None:
            return None
        H, sst = seat_ref(rng, "hole", goals[0][1], sc.parts[1]["kit"], half, allow_own=True)
        style = rng.choice(["two_clause", "one_clause"])
        if style == "one_clause":
            text = cap(pick(rng, "through1", half).format(p=rb[0], W=rw[0], H=H)) + "."
            jt = "through1"
        else:
            Hw, _ = seat_ref(rng, "hole", goals[0][1], None, half)
            c1 = pick(rng, "over", half).format(p=rw[0], H=Hw)
            c2 = pick(rng, "through2", half).format(p=rb[0])
            j = pick(rng, "join_o", half)
            text = cap(c1) + j + (cap(c2) if j.endswith(". ") else c2) + "."
            jt = "through2"
        ctags = [{"part_ref": rb[1].split(":")[0], "part_ref_detail": rb[1] + "|" + rw[1], "seat_ref": sst}]
        join = jt
    else:
        order = list(range(len(goals)))
        if not ordered and rng.random() < 0.5:
            rng.shuffle(order)                   # unordered: mention the goals in any order
        for gi in order:
            r = clause(rng, sc, goals[gi], half)
            if r is None:
                return None
            cls.append(r[0])
            ctags.append(r[1])
        text, join = join_clauses(rng, cls, ordered, half)
        if ordered and join == "o_after_rev":
            pass                                  # "B after you A": the goal order stays A, B
        if decoy and rng.random() < 0.45:
            dec = [j for j in range(sc.n_task) if j not in {g[0] for g in goals} | {g[2] for g in goals}]
            if dec:
                rd = part_ref(rng, sc, dec[0], half)
                if rd is not None:
                    # avoid / decoy cues: the named part must get no goal
                    neg = rng.choice(NEG_A if half == "A" else NEG_B).format(d=rd[0], D=cap(rd[0]))
                    text = text.rstrip(".") + neg if neg.startswith(",") else text + neg
    text, pt = perturb(rng, text, half)
    pr = sorted({t["part_ref"] for t in ctags})
    tags.update(part_ref="+".join(pr), part_ref_detail="|".join(t["part_ref_detail"] for t in ctags),
                seat_ref="+".join(sorted({t["seat_ref"].split(":")[0] for t in ctags})), join=join, perturb=pt,
                negation=bool(neg))
    tier = "paraphrase"
    if "left_right" in pr or pt in ("caps", "typo_key"):
        tier = "adversarial"
    return _case(sc, goals, ordered, text, tags, decoy=decoy, tier=tier)


def _case(sc, goals, ordered, text, tags, decoy, tier):
    return {"instruction": text, "parts": sc.parts, "seats": sc.seats, "want": [list(g) for g in goals],
            "ordered": ordered, "decoy": decoy, "tier": tier, "gen": tags}


# ---------------------------------------------------------------- factors (same tagger for every source)
def goal_form(case, g) -> str:
    i, seat, on, pose = g
    shape = case["parts"][i]["shape"]
    if seat == "tray":
        return "tray_standing" if pose == "standing" else "tray"
    if seat == "" and on >= 0:
        return "washer_on_bolt"
    if seat.startswith("hex_"):
        return "pocket"
    if shape == "washer":
        return "washer_hole"
    return "bolt_through" if on >= 0 else "bore"


def factors(case) -> dict:
    t = " " + case["instruction"].lower() + " "
    forms = sorted({goal_form(case, g) for g in case["want"]})
    if "bolt_through" in forms:
        forms = [f for f in forms if f != "washer_hole"]
    n_task = sum(1 for p in case["parts"] if p["kit"] not in CLUTTER or any(g[0] == case["parts"].index(p) for g in case["want"]))
    goal_parts = {g[0] for g in case["want"]} | {g[2] for g in case["want"] if g[2] >= 0}
    f = {
        "form": "+".join(forms),
        "n_goals": len(case["want"]),
        "ordered": case["ordered"],
        "decoy": bool(case.get("decoy")),
        "clutter": sum(1 for j, p in enumerate(case["parts"]) if p["kit"] in CLUTTER and j not in goal_parts),
        "size_abs": bool(re.search(r"\bm-?\s?\d{2}\b|\d{2}\s*-?\s*mm\b|millimet|\bm\d{2}x", t)),
        "size_rank": bool(re.search(r"\b(small|smaller|smallest|large|larger|largest|big|bigger|biggest|short|shorter|"
                                    r"shortest|long|longer|longest|middle|medium|mid|little|thinner|thicker|widest|"
                                    r"narrowest|tiniest|littlest|thinnest|thickest)", t)),
        "position_ref": bool(re.search(r"\b(near|nearer|nearest|closer|closest|farther|further|furthest|farthest|"
                                       r"left|right)\b", t)),
        "pose_ref": bool(re.search(r"\b(standing|upright|lying|leaning|tilted|on its edge|on its side|flat nut)\b", t)),
    }
    f["n_parts_visible"] = len(case["parts"])
    _ = n_task
    return f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="configs/planner_stress/stress_v1.jsonl")
    ap.add_argument("--pack", action="append", default=[],
                    help="engine-format task folder, DIR or DIR:HALF to put the whole pack in one half (repeatable)")
    ap.add_argument("--pack-reps", type=int, default=1, help="scenes per pack phrasing")
    ap.add_argument("--gen-per-form", type=int, default=90, help="0 = pack cases only")
    ap.add_argument("--seed", type=int, default=20261128)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    cases = []
    for d in a.pack:
        d, _, half = d.partition(":")
        cases += pack_cases(Path(d), rng, a.pack_reps, half)
    cases += gen_cases(rng, a.gen_per_form)
    for c in cases:
        c["factors"] = {**factors(c), **{k: v for k, v in (c.pop("gen", {}) or {}).items()}}
        c.pop("decoy", None)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for c in cases:
            fh.write(json.dumps({k: c[k] for k in ("id", "source", "half", "tier", "factors", "instruction", "parts",
                                                    "seats", "want", "ordered")}) + "\n")
    by = {}
    for c in cases:
        by.setdefault((c["source"], c["half"]), 0)
        by[(c["source"], c["half"])] += 1
    print(f"{len(cases)} cases -> {out}")
    for k, v in sorted(by.items()):
        print(f"  {k[0]:28s} half {k[1]}: {v}")


if __name__ == "__main__":
    main()
