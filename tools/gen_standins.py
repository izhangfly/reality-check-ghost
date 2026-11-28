"""Procedural hidden-task stand-ins (v4): sample plausible fastener tasks from the public parts package and the
public task schema, with several instruction phrasings each, and write them as engine task JSON.

    python tools/gen_standins.py                        # seed 0 -> configs/fastener_tasks_v4/ (+ feasibility check)
    python tools/gen_standins.py --seed 3 --out /tmp/pack --no-check
    python tools/gen_standins.py --list                 # print the tasks of an existing pack

Built ONLY from public material: RULES.md (parts, seats, phrasing style, judged variation), the public task JSON
format (engine `TableTask.from_json`), and the parts package dimensions. Never from organiser hidden-task content.

What it covers (see notes/HIDDEN_STANDINS_V4.md):
* every one of the 13 kit parts as a goal part (bolts M16x50/M24x70/M30x100, nuts M12-M36, washers M12-M33);
* every seat type: tray (lying, or a bolt standing on its head), holes, hex pockets, a washer over a hole, a bolt
  through a washer into a hole, a washer over the shank of a standing bolt;
* 1-3 goals, ordered and unordered; decoys (a wrong-size part of the same kind, kept out of every seat it fits
  and every goal seat); size-only references ("the smaller nut", "the middle-sized washer", "the 30 mm nut",
  "the shortest bolt"); position references only as conditional phrasings (`when: nearest:...`), which the
  engine uses only when they pick out exactly one part;
* start poses lying / standing / leaning / on edge; clutter (nuts or washers of a kind no phrasing names);
* spawn regions with wider jitter than the public tasks; `profiles/eval.json` in the pack is OUR wider scene
  profile (fixture +-6 cm / +-20 deg, tripods +-2.5 cm / +-2.5 deg, up to 3 clutter parts, some touching), used by
  `tools/eval_teacher_submission.py --profile wide`. It is our invention, not an organiser profile.

Feasibility (--check, default on): every task is loaded by the engine's own validator, then for seeds 0-1 the
episode is reset, every goal part is put in its seated pose and settled, and the engine's evaluation must call it
a success. A task that fails is dropped and its family re-sampled.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "configs" / "fastener_tasks_v4"

# ------------------------------------------------------------------ the public parts package
# kit id -> (shape, nominal M size, absolute names). Sizes order parts of one kind (bolt length grows with M).
KIT = {
    "bolt_m16x50": ("bolt", 16, ["the M16 bolt", "the M16x50 bolt", "the 16 mm bolt"]),
    "bolt_m24x70": ("bolt", 24, ["the M24 bolt", "the M24x70 bolt", "the 24 mm bolt"]),
    "bolt_m30x100": ("bolt", 30, ["the M30 bolt", "the M30x100 bolt", "the 30 mm bolt"]),
    "nut_m12": ("nut", 12, ["the M12 nut", "the 12 mm nut"]),
    "nut_m16": ("nut", 16, ["the M16 nut", "the 16 mm nut"]),
    "nut_m20": ("nut", 20, ["the M20 nut", "the 20 mm nut"]),
    "nut_m24": ("nut", 24, ["the M24 nut", "the 24 mm nut"]),
    "nut_m30": ("nut", 30, ["the M30 nut", "the 30 mm nut"]),
    "nut_m36": ("nut", 36, ["the M36 nut", "the 36 mm nut"]),
    "washer_m12": ("washer", 12, ["the M12 washer", "the 12 mm washer"]),
    "washer_m16": ("washer", 16, ["the M16 washer", "the 16 mm washer"]),
    "washer_m20": ("washer", 20, ["the M20 washer", "the 20 mm washer"]),
    "washer_m33": ("washer", 33, ["the M33 washer", "the 33 mm washer"]),
}
BY_SHAPE = {s: sorted([k for k, v in KIT.items() if v[0] == s], key=lambda k: KIT[k][1]) for s in ("bolt", "nut", "washer")}
BORE_OF = {"bolt_m16x50": "bore_m16", "bolt_m24x70": "bore_m24", "bolt_m30x100": "bore_m30"}
HEX_OF = {"nut_m24": "hex_m24", "nut_m30": "hex_m30", "nut_m36": "hex_m36"}
BORES, HEXES = list(BORE_OF.values()), list(HEX_OF.values())
# washer over a hole: the washer's OD must span the hole's mouth (engine _check_fit)
WASHER_OVER = {"washer_m33": ["bore_m16", "bore_m24", "bore_m30"], "washer_m20": ["bore_m16"]}
# bolt through a washer lying over its own hole (washer bore between shank and head)
THROUGH = [("bolt_m16x50", "washer_m20"), ("bolt_m24x70", "washer_m33"), ("bolt_m30x100", "washer_m33")]
# washer around the shank of a bolt standing on its head
ON_BOLT = [("washer_m16", "bolt_m16x50"), ("washer_m20", "bolt_m16x50"), ("washer_m33", "bolt_m30x100")]
HOLE_NAMES = {
    "bore_m16": ["the smallest hole", "the hole for the M16 bolt", "the 20 mm hole"],
    "bore_m24": ["the middle-sized hole", "the hole for the M24 bolt", "the 28 mm hole"],
    "bore_m30": ["the largest hole", "the hole for the M30 bolt", "the 35 mm hole"],
}
START = {"bolt": ["lying", "standing", "leaning"], "nut": ["lying", "on_edge"], "washer": ["lying"]}

# ------------------------------------------------------------------ phrasing (public-pool style)
CLAUSES = {
    "tray": ["put {X} in the tray", "place {X} in the tray", "move {X} to the tray", "drop {X} into the tray",
             "set {X} down in the tray", "pick up {X} and place it in the tray", "carry {X} over to the tray",
             "pick up {X} and put it in the tray"],
    "tray_standing": ["stand {X} on its head in the tray", "place {X} upright in the tray, head down",
                      "put {X} in the tray standing on its head", "set {X} head-down and upright in the tray"],
    "bore": ["insert {X} into the hole that matches its size", "put {X} in the hole that matches its size",
             "seat {X} in its matching hole", "insert {X} into its hole", "stand {X} head-up in its matching hole",
             "place {X} in the hole that fits it"],
    "hex": ["seat {X} in the hex pocket that matches its size", "put {X} in its matching hex pocket",
            "seat {X} in its hex pocket", "place {X} flat in the hex pocket that fits it",
            "put {X} in the hex pocket that matches its size"],
    "washer_bore": ["lay {X} flat over {H}", "place {X} over {H}", "centre {X} on {H}", "put {X} flat on top of {H}"],
    "through": ["lay {W} over {H}, then insert {B} through it into the hole",
                "put {W} over {H} and push {B} through the washer into the hole",
                "place {W} flat over {H}, then seat {B} in that hole through the washer",
                "cover {H} with {W} and insert {B} through it"],
    "on_bolt": ["slide {W} over the shank of {B}", "put {W} onto {B}, around its shank", "drop {W} over {B}",
                "thread {W} onto {B} so it rests on the head"],
}
JOIN_UNORDERED = {2: ["{a} and {b}.", "{a}, and {b}.", "{b} and {a}.", "{a} and {b}, in either order."],
                  3: ["{a}, {b} and {c}.", "{c}, {a} and {b}.", "{a}, {b}, and {c}, in any order."]}
JOIN_ORDERED = {2: ["First {a}, then {b}.", "{a}, then {b}.", "{a}. After that, {b}."],
                3: ["First {a}, then {b}, and finally {c}.", "{a}, then {b}, then {c}.",
                    "{a}. Next, {b}. Last, {c}."]}
PLURAL = {"bolt": "bolts", "nut": "nuts", "washer": "washers"}


def _gerund(clause: str) -> str:
    verb, _, rest = clause.partition(" ")
    g = {"put": "putting", "place": "placing", "move": "moving", "drop": "dropping", "set": "setting",
         "pick": "picking", "carry": "carrying", "stand": "standing", "insert": "inserting", "seat": "seating",
         "lay": "laying", "centre": "centring", "slide": "sliding", "thread": "threading", "cover": "covering"}
    return f"{g.get(verb, verb + 'ing')} {rest}"


def _cap(s: str) -> str:
    return s[0].upper() + s[1:]


class Scene:
    """One task under construction: parts (kit ids), goals, decoys, references."""

    def __init__(self, rng: random.Random, family: str) -> None:
        self.rng, self.family = rng, family
        self.parts: list[str] = []           # kit ids (one of each at most: duplicates could not be told apart)
        self.poses: dict[str, dict] = {}     # kit -> pose weights
        self.goals: list[dict] = []          # {part, seat[, on, pose]} with part = kit id
        self.kind: list[str] = []            # clause kind per goal
        self.ordered = False
        self.ref_style = "auto"

    def add(self, kit: str, pose: dict | None = None) -> str:
        if kit not in self.parts:
            self.parts.append(kit)
        if pose is not None:
            self.poses[kit] = pose
        return kit

    # ---- references
    def same_shape(self, kit: str) -> list[str]:
        return sorted([p for p in self.parts if KIT[p][0] == KIT[kit][0]], key=lambda k: KIT[k][1])

    def refs(self, kit: str) -> tuple[list[str], list[str], list[tuple[str, list[str]]]]:
        """(kind-only names, size names (relative + absolute), position names with conditions)."""
        shape = KIT[kit][0]
        peers = self.same_shape(kit)
        n, i = len(peers), peers.index(kit)
        kind = [f"the {shape}"] if n == 1 else []
        rel: list[str] = []
        if n == 2:
            rel = [f"the {'smaller' if i == 0 else 'larger'} {shape}",
                   f"the {'smaller' if i == 0 else 'larger'} of the two {PLURAL[shape]}"]
            if shape == "bolt":
                rel.append(f"the {'shorter' if i == 0 else 'longer'} bolt")
        elif n == 3:
            rel = [[f"the smallest {shape}", f"the middle-sized {shape}", f"the largest {shape}"][i]]
            rel.append([f"the smallest of the three {PLURAL[shape]}", f"the medium {shape}",
                        f"the largest of the three {PLURAL[shape]}"][i])
            if shape == "bolt":
                rel.append(["the shortest bolt", "the bolt of middle length", "the longest bolt"][i])
        absolute = list(KIT[kit][2])
        pos: list[tuple[str, list[str]]] = []
        if n >= 2:
            near = "nearer" if n == 2 else "nearest"
            pos += [(f"the {shape} {near} the tray", [f"nearest:{kit}:tray"]),
                    (f"the {shape} {'closer' if n == 2 else 'closest'} to the robot", [f"nearest:{kit}:robot"])]
            if n == 2:
                other = peers[1 - i]
                pos += [(f"the {shape} farther from the tray", [f"nearest:{other}:tray"])]
        return kind, rel + absolute, pos

    def primary(self, kit: str) -> list[str]:
        kind, size, _ = self.refs(kit)
        if self.ref_style == "absolute":
            return [s for s in size if "M" in s or " mm " in s] + kind
        if self.ref_style == "relative":
            return [s for s in size if not ("M" in s.split()[1] or " mm " in s)] + kind or size
        return kind + size

    # ---- phrasings
    def clause(self, gi: int, ref: dict[str, str], variant: int) -> str:
        g, kind = self.goals[gi], self.kind[gi]
        temps = CLAUSES[kind]
        t = temps[variant % len(temps)]
        if kind == "through":
            return t.format(W=ref[g["on"]], B=ref[g["part"]], H=self.rng.choice(HOLE_NAMES[g["seat"]]))
        if kind == "on_bolt":
            return t.format(W=ref[g["part"]], B=ref[g["on"]])
        if kind == "washer_bore":
            return t.format(X=ref[g["part"]], H=self.rng.choice(HOLE_NAMES[g["seat"]]))
        return t.format(X=ref[g["part"]])

    def units(self) -> list[list[int]]:
        """Goal indices grouped into instruction clauses (a through-washer pair is one clause)."""
        out, skip = [], set()
        for gi, g in enumerate(self.goals):
            if gi in skip:
                continue
            if self.kind[gi] == "through_washer":
                continue
            out.append([gi])
        return out

    def phrasings(self, count: int) -> list:
        rng = self.rng
        named = [g["part"] for g in self.goals] + [g["on"] for g in self.goals if g.get("on")]
        named = list(dict.fromkeys(named))
        units = [gi for gi, k in enumerate(self.kind) if k != "through_washer"]
        prim = {k: self.primary(k) for k in named}
        out: list = []
        seen: set[str] = set()
        tries = 0
        while len(out) < count and tries < 400:
            tries += 1
            ref, when = {}, []
            use_pos = len(out) > 0 and rng.random() < 0.3
            for k in named:
                _, size, pos = self.refs(k)
                if use_pos and pos and not when and rng.random() < 0.7:
                    text, cond = rng.choice(pos)
                    ref[k], when = text, cond
                else:
                    pool = prim[k] if len(out) == 0 or rng.random() < 0.6 else (prim[k] + size)
                    ref[k] = rng.choice(pool)
            cl = [self.clause(gi, ref, rng.randrange(10)) for gi in units]
            if len(cl) == 1:
                text = _cap(cl[0]) + "."
            else:
                joins = (JOIN_ORDERED if self.ordered else JOIN_UNORDERED)[len(cl)]
                j = rng.choice(joins)
                text = j.format(a=cl[0], b=cl[1], c=cl[2] if len(cl) > 2 else "", ag=_gerund(cl[0]))
                text = _cap(text)
            if text in seen or "{" in text:
                continue
            seen.add(text)
            out.append({"text": text, "when": when} if when else text)
        return out


# ------------------------------------------------------------------ spawn sampling
# Task-file coordinates (the engine's reference layout, fixture at (0.66, 0.15)); the parts' side of the fixture is
# -y, in view of both tripods (the public regions are (0.70,-0.15), (0.70,-0.34), (0.87,-0.07), (0.72,-0.22)).
REGION_X, REGION_Y = (0.50, 0.98), (-0.40, -0.04)


def sample_spawns(sc: Scene, rng: random.Random, tabletop) -> list[dict] | None:
    """Spawn regions for every part, wider jitter than public, accepted by the engine's own layout check."""
    for _ in range(400):
        parts = []
        for kit in sc.parts:
            shape = KIT[kit][0]
            jx, jy = rng.uniform(0.03, 0.055), rng.uniform(0.02, 0.05)
            x = rng.uniform(REGION_X[0] + jx, REGION_X[1] - jx)
            y = rng.uniform(REGION_Y[0] + jy, REGION_Y[1] - jy)
            pose = sc.poses.get(kit)
            if pose is None:
                pose = {"lying": 1}
            if "leaning" in pose:   # a leaning bolt goes against the block's -y face: spawn it near that face
                y = rng.uniform(-0.16, -0.08)
            sp = {"xy": [round(x, 3), round(y, 3)], "jitter": [round(jx, 3), round(jy, 3)],
                  "yaw_deg": rng.choice([0, 45, 90, 135, 180, -45, -90, -135]),
                  "yaw_jitter_deg": rng.choice([30, 60, 90, 180]) if shape != "washer" else 180}
            if list(pose) != ["lying"]:
                sp["pose"] = pose
            parts.append({"id": kit, "part": kit, "spawn": sp})
        try:
            tabletop.TableTask.from_json({"task_id": "probe", "instruction": "probe", "parts": parts,
                                          "goals": [{"part": parts[0]["id"], "seat": "tray"}]},
                                         default_visibility="public")
        except ValueError:
            continue
        return parts
    return None


# ------------------------------------------------------------------ task families
def pose_for(kit: str, rng: random.Random, prefer: str = "") -> dict:
    shape = KIT[kit][0]
    if prefer:
        return {prefer: 1}
    if shape == "bolt":
        return rng.choice([{"lying": 1}, {"lying": 2, "leaning": 1}, {"lying": 2, "standing": 1, "leaning": 1},
                           {"standing": 1}, {"lying": 1, "standing": 1}])
    if shape == "nut":
        return rng.choice([{"lying": 1}, {"lying": 7, "on_edge": 3}, {"lying": 1, "on_edge": 1}, {"on_edge": 1}])
    return {"lying": 1}


def other_sizes(kit: str, rng: random.Random, n: int, allowed: list[str] | None = None) -> list[str]:
    pool = [k for k in (allowed or BY_SHAPE[KIT[kit][0]]) if k != kit and KIT[k][0] == KIT[kit][0]]
    rng.shuffle(pool)
    return pool[:n]


def fam_single_tray(sc: Scene, rng: random.Random, kit: str) -> None:
    sc.add(kit, pose_for(kit, rng))
    sc.goals.append({"part": kit, "seat": "tray"})
    sc.kind.append("tray")
    # half the time: a same-kind decoy of another size, so only size tells them apart
    if rng.random() < 0.6:
        for d in other_sizes(kit, rng, rng.choice([1, 1, 2])):
            sc.add(d, pose_for(d, rng))


def fam_bore(sc: Scene, rng: random.Random, kit: str) -> None:
    sc.add(kit, pose_for(kit, rng))
    sc.goals.append({"part": kit, "seat": BORE_OF[kit]})
    sc.kind.append("bore")
    if rng.random() < 0.6:
        for d in other_sizes(kit, rng, rng.choice([1, 2])):
            sc.add(d, pose_for(d, rng))


def fam_hex(sc: Scene, rng: random.Random, kit: str) -> None:
    sc.add(kit, pose_for(kit, rng))
    sc.goals.append({"part": kit, "seat": HEX_OF[kit]})
    sc.kind.append("hex")
    if rng.random() < 0.6:
        for d in other_sizes(kit, rng, rng.choice([1, 2])):
            sc.add(d, pose_for(d, rng))


def fam_washer_bore(sc: Scene, rng: random.Random, kit: str, bore: str) -> None:
    sc.add(kit)
    sc.goals.append({"part": kit, "seat": bore})
    sc.kind.append("washer_bore")
    if rng.random() < 0.5:
        for d in other_sizes(kit, rng, 1):
            sc.add(d)


def fam_through(sc: Scene, rng: random.Random, bolt: str, washer: str) -> None:
    sc.add(washer)
    sc.add(bolt, pose_for(bolt, rng))
    sc.goals.append({"part": washer, "seat": BORE_OF[bolt]})
    sc.kind.append("through_washer")
    sc.goals.append({"part": bolt, "seat": BORE_OF[bolt], "on": washer})
    sc.kind.append("through")
    sc.ordered = True


def fam_on_bolt(sc: Scene, rng: random.Random, washer: str, bolt: str) -> None:
    sc.add(bolt, {"standing": 1})
    sc.add(washer)
    sc.goals.append({"part": washer, "on": bolt})
    sc.kind.append("on_bolt")
    if rng.random() < 0.5:
        for d in other_sizes(washer, rng, 1):
            sc.add(d)


def fam_tray_standing(sc: Scene, rng: random.Random, kit: str) -> None:
    sc.add(kit, pose_for(kit, rng))
    sc.goals.append({"part": kit, "seat": "tray", "pose": "standing"})
    sc.kind.append("tray_standing")
    if rng.random() < 0.5:
        for d in other_sizes(kit, rng, 1):
            sc.add(d, pose_for(d, rng))


def _goal_for(sc: Scene, rng: random.Random, kit: str, used: set[str]) -> bool:
    """A natural seat for `kit` not yet used by another goal (tray is shared)."""
    shape = KIT[kit][0]
    opts = []
    if shape == "bolt" and BORE_OF[kit] not in used:
        opts += [("bore", BORE_OF[kit])] * 3
    if shape == "nut" and kit in HEX_OF and HEX_OF[kit] not in used:
        opts += [("hex", HEX_OF[kit])] * 3
    if shape == "washer" and kit in WASHER_OVER:
        opts += [("washer_bore", b) for b in WASHER_OVER[kit] if b not in used]
    opts += [("tray", "tray")]
    kind, seat = rng.choice(opts)
    sc.goals.append({"part": kit, "seat": seat})
    sc.kind.append(kind)
    if seat != "tray":
        used.add(seat)
    return True


def fam_multi(sc: Scene, rng: random.Random, n_goals: int, ordered: bool, decoy: bool) -> None:
    kits = list(KIT)
    rng.shuffle(kits)
    chosen: list[str] = []
    for k in kits:
        if len(chosen) == n_goals:
            break
        chosen.append(k)
    used: set[str] = set()
    for k in chosen:
        sc.add(k, pose_for(k, rng))
        _goal_for(sc, rng, k, used)
    if decoy and len(sc.parts) < 4:
        k = rng.choice(chosen)
        for d in other_sizes(k, rng, 1):
            if d not in sc.parts:
                sc.add(d, pose_for(d, rng))
    sc.ordered = ordered


def fam_sort(sc: Scene, rng: random.Random, shape: str) -> None:
    """Every part of one kind to its own seat (three bolts to their holes, three nuts to their pockets)."""
    kits = list(BORE_OF) if shape == "bolt" else list(HEX_OF)
    for k in kits:
        sc.add(k, pose_for(k, rng))
        sc.goals.append({"part": k, "seat": BORE_OF[k] if shape == "bolt" else HEX_OF[k]})
        sc.kind.append("bore" if shape == "bolt" else "hex")
    sc.ordered = rng.random() < 0.4


def fam_size_pick(sc: Scene, rng: random.Random, shape: str) -> None:
    """Three of one kind; the goal is picked by size only (often the middle one)."""
    kits = BY_SHAPE[shape][:]
    if shape == "nut":
        kits = rng.choice([["nut_m12", "nut_m16", "nut_m20"], ["nut_m24", "nut_m30", "nut_m36"],
                           ["nut_m16", "nut_m24", "nut_m36"], ["nut_m12", "nut_m20", "nut_m30"]])
    elif shape == "washer":
        kits = rng.choice([["washer_m12", "washer_m16", "washer_m20"], ["washer_m16", "washer_m20", "washer_m33"]])
    target = rng.choice([kits[1], kits[1], kits[0], kits[2]])
    for k in kits:
        sc.add(k, pose_for(k, rng))
    seat, kind = "tray", "tray"
    if shape == "bolt":
        seat, kind = BORE_OF[target], "bore"
    elif target in HEX_OF and rng.random() < 0.7:
        seat, kind = HEX_OF[target], "hex"
    sc.goals.append({"part": target, "seat": seat})
    sc.kind.append(kind)
    sc.ref_style = "relative"


def build_families(rng: random.Random) -> list[tuple[str, callable]]:
    F: list[tuple[str, callable]] = []
    for k in KIT:                                   # every part as a goal part: to the tray
        F.append((f"tray_{k}", lambda sc, r, k=k: fam_single_tray(sc, r, k)))
    for k in BORE_OF:
        F.append((f"bore_{k}", lambda sc, r, k=k: fam_bore(sc, r, k)))
    for k in HEX_OF:
        F.append((f"hex_{k}", lambda sc, r, k=k: fam_hex(sc, r, k)))
    for w, bores in WASHER_OVER.items():
        for b in bores:
            F.append((f"over_{w}_{b}", lambda sc, r, w=w, b=b: fam_washer_bore(sc, r, w, b)))
    for b, w in THROUGH:
        F.append((f"through_{b}_{w}", lambda sc, r, b=b, w=w: fam_through(sc, r, b, w)))
    for w, b in ON_BOLT:
        F.append((f"onbolt_{w}_{b}", lambda sc, r, w=w, b=b: fam_on_bolt(sc, r, w, b)))
    for k in ("bolt_m16x50", "bolt_m30x100"):
        F.append((f"stand_{k}", lambda sc, r, k=k: fam_tray_standing(sc, r, k)))
    for s in ("bolt", "nut"):
        F.append((f"sort_{s}s", lambda sc, r, s=s: fam_sort(sc, r, s)))
    for s in ("bolt", "nut", "nut", "washer"):
        F.append((f"size_{s}", lambda sc, r, s=s: fam_size_pick(sc, r, s)))
    for i in range(7):
        F.append((f"multi2_{i}", lambda sc, r, i=i: fam_multi(sc, r, 2, ordered=False, decoy=i % 2 == 0)))
    for i in range(5):
        F.append((f"multi2o_{i}", lambda sc, r, i=i: fam_multi(sc, r, 2, ordered=True, decoy=i % 2 == 1)))
    for i in range(3):
        F.append((f"multi3_{i}", lambda sc, r, i=i: fam_multi(sc, r, 3, ordered=False, decoy=i == 0)))
    for i in range(2):
        F.append((f"multi3o_{i}", lambda sc, r, i=i: fam_multi(sc, r, 3, ordered=True, decoy=False)))
    return F


# ------------------------------------------------------------------ assembly
def task_json(sc: Scene, task_id: str, rng: random.Random, tabletop) -> dict | None:
    if len(sc.parts) > 4:
        return None
    parts = sample_spawns(sc, rng, tabletop)
    if parts is None:
        return None
    goal_parts = {g["part"] for g in sc.goals} | {g.get("on") for g in sc.goals if g.get("on")}
    goal_seats = sorted({g["seat"] for g in sc.goals if g.get("seat")})
    decoys = []
    for k in sc.parts:
        if k in goal_parts:
            continue
        shape = KIT[k][0]
        fits = BORES if shape == "bolt" else HEXES if shape == "nut" else WASHER_OVER.get(k, [])
        not_in = sorted(set(goal_seats) | set(fits))
        if not_in:          # a part that fits no seat and shares none with a goal is plain clutter
            decoys.append({"part": k, "not_in": not_in})
    # clutter: small nuts or washers of a kind no part of the task has (so "the nut" / "the smaller washer" stay
    # unambiguous); never a kit already in the task.
    shapes = {KIT[k][0] for k in sc.parts}
    pool = [k for k in KIT if KIT[k][0] in ("nut", "washer") and KIT[k][0] not in shapes and KIT[k][1] <= 24]
    rng.shuffle(pool)
    clutter = [{"part": k} for k in pool[:rng.choice([0, 2, 3, 4])]]
    phr = sc.phrasings(rng.randint(6, 10))
    desc = describe(sc)
    doc = {"task_id": task_id, "kind": "tabletop", "visibility": "public", "instructions": phr,
           "description": f"Stand-in (v4, generated): {desc}", "parts": parts,
           "goals": [dict(g) for g in sc.goals], "ordered": sc.ordered}
    if decoys:
        doc["decoys"] = decoys
    if clutter:
        doc["clutter"] = clutter
    doc["notes"] = ("Our own stand-in hidden task (not organiser content), generated by tools/gen_standins.py from "
                    f"the public parts package and task schema. Family: {sc.family}.")
    return doc


def describe(sc: Scene) -> str:
    bits = []
    for g in sc.goals:
        where = g.get("seat") or ""
        if g.get("on"):
            where = f"{where} through {g['on']}" if where else f"on standing {g['on']}"
        if g.get("pose"):
            where += f" ({g['pose']})"
        bits.append(f"{g['part']} -> {where}")
    others = [k for k in sc.parts if k not in {g['part'] for g in sc.goals} | {g.get('on') for g in sc.goals}]
    s = "; ".join(bits) + (" (in order)" if sc.ordered else "")
    if others:
        s += f"; decoys {', '.join(others)}"
    poses = {k: v for k, v in sc.poses.items() if list(v) != ["lying"]}
    if poses:
        s += "; start " + ", ".join(f"{k} {'/'.join(v)}" for k, v in poses.items())
    return s


def check_feasible(doc: dict, tabletop, seeds=(0, 1)) -> str:
    """'' when the engine accepts the task and its seated goal scene is a success on every seed; else why not."""
    import mujoco
    try:
        task = tabletop.TableTask.from_json(doc, default_visibility="public")
    except ValueError as exc:
        return f"invalid: {exc}"
    try:
        env = tabletop.TabletopEnv(task)
        env.render = False
        for seed in seeds:
            env.reset(seed)
            env._seat_goals(env.data)
            env.data.qvel[:] = 0
            mujoco.mj_forward(env.model, env.data)
            env._settle(300)
            ev = env.evaluate()
            if not ev.success_now:
                bad = [(g.goal.part, g.pose_ok, g.at_rest, g.wrong_seat) for g in ev.goals if not g.met]
                return f"seed {seed}: seated scene not a success {bad} {ev.violations}"
    except Exception as exc:  # noqa: BLE001
        return f"engine error: {type(exc).__name__}: {exc}"
    return ""


def wide_profile() -> dict:
    """OUR wider-than-public scene profile (RULES: judged scenes 'vary more than the public ranges')."""
    return {
        "profile": "eval",
        "light": {"azimuth_deg": 50, "elevation_deg": [48, 80], "intensity": [0.75, 1.25], "kelvin": [4300, 7200],
                  "ambient": [0.85, 1.15]},
        "table_tint": 0.09, "fixture_shade": 0.09, "part_shade": 0.06,
        "camera_jitter": {"pos_m": 0.025, "rot_deg": 2.5},
        "sky_rotation": True,
        "rooms": ["workshop", "office", "industrial_bay", "real_cell"],
        "fixture_pose": {"xy_m": 0.06, "yaw_deg": 20},
        "clutter": {"max": 3, "touching": True},
        "notes": ("Team stand-in profile (tools/gen_standins.py), NOT the organisers' eval profile: public.json "
                  "ranges widened about 1.5x (fixture +-6 cm / +-20 deg, tripods +-2.5 cm / +-2.5 deg, up to 3 "
                  "clutter parts, some touching a task part). The engine mounts it under the profile name 'eval'."),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--no-check", action="store_true", help="skip the seated-goal feasibility check")
    ap.add_argument("--list", action="store_true", help="print the tasks of --out and exit")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    from tools.fastener_pack import _engine
    tabletop = _engine()
    out = Path(a.out)
    if a.list:
        for p in sorted(out.glob("*.json")):
            d = json.loads(p.read_text())
            first = d["instructions"][0]
            print(f"{d['task_id']:34s} {d['description'][24:]}\n    {first}")
        return
    rng = random.Random(a.seed)
    fams = build_families(rng)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.json"):
        old.unlink()
    written, dropped = 0, []
    for i, (fam, fn) in enumerate(fams):
        doc = None
        for attempt in range(6):
            sc = Scene(rng, fam)
            fn(sc, rng)
            tid = f"v4_{i:02d}_{fam}"[:32].rstrip("_")
            doc = task_json(sc, tid, rng, tabletop)
            if doc is None:
                dropped.append((fam, attempt, "no spawn layout / too many parts"))
                continue
            why = "" if a.no_check else check_feasible(doc, tabletop)
            if why:
                dropped.append((fam, attempt, why))
                doc = None
                continue
            break
        if doc is None:
            print(f"DROP {fam}: no feasible sample")
            continue
        (out / f"{doc['task_id']}.json").write_text(json.dumps(doc, indent=1) + "\n")
        written += 1
        print(f"ok  {doc['task_id']:34s} {doc['description'][24:]}")
    prof = out / "profiles"
    prof.mkdir(exist_ok=True)
    (prof / "eval.json").write_text(json.dumps(wide_profile(), indent=1) + "\n")
    for d in dropped:
        print("resampled:", *d)
    print(f"wrote {written} tasks (+ profiles/eval.json) -> {out}")


if __name__ == "__main__":
    main()
