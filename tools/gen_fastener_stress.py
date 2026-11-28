"""Adversarial fastener scenes for the scripted policy (eval only): the v4 stand-in task families
(tools/gen_standins.py: goals, decoys, phrasings) placed at the EDGES of what the engine's own task validator accepts.

    python tools/gen_fastener_stress.py --seed 0 --tasks 120 --out configs/fastener_stress_v1
    python tools/gen_fastener_stress.py --list --out configs/fastener_stress_v1

Every task gets one stress axis (written to `<out>/index/axes.json`, one row per task, for clustering):

    baseline        the v4 sampler unchanged (control group)
    edge_front      the goal part pinned at the far +x spawn bound (the safety box's front plane x <= 0.95)
    edge_right      the goal part pinned at the -y spawn bound (the right plane y >= -0.60, clipped spawn region)
    edge_reach      the goal part at the far corner, just inside the engine's 1.05 m spawn reach
    near_fixture    the goal part just outside the fixture footprint (the engine's 1.5 cm clearance + its own size)
    decoy_adjacent  a same-kind decoy of another size at the minimum gap the validator allows from the goal part
    dense           three or four parts of one kind packed at minimum gaps, plus a same-kind clutter pool
    pose            every part that can be in a non-lying start state is forced into one (standing / leaning /
                    on edge), small spawn jitter
    yaw             yaw jitter 0 and a fixed extreme yaw (bolt axis radial or tangential to the base)

Only public material is used: RULES.md (parts, seats, start states, phrasing), the public task JSON schema, the
parts package and the engine's own spawn validator (`TableTask.from_json`), which every task must pass. The
seated-goal feasibility check of gen_standins runs on every task (engine says success when the goals are seated).
`profiles/eval.json` is the v4 wide profile with up to four touching clutter parts; it is OUR profile, not the
organisers'. Never built from or aimed at organiser hidden-task content.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import gen_standins as G  # noqa: E402

DEFAULT_OUT = ROOT / "configs" / "fastener_stress_v1"
AXES = ["baseline", "edge_front", "edge_right", "edge_reach", "near_fixture", "decoy_adjacent", "dense", "pose", "yaw"]
CAN_POSE = {"bolt": ["standing", "leaning"], "nut": ["on_edge"], "washer": []}


class Geo:
    """The engine's spawn bounds, fixture footprint and part footprints, in TASK-FILE coordinates."""

    def __init__(self, tabletop) -> None:
        sx, sy = tabletop.LAYOUT_SHIFT
        self.shift = (sx, sy)
        self.X = (tabletop.SPAWN_X[0] - sx, tabletop.SPAWN_X[1] - sx)
        self.Y = (tabletop.SPAWN_Y[0] - sy, tabletop.SPAWN_Y[1] - sy)
        self.FX = (tabletop.FOOTPRINT_X[0] - sx, tabletop.FOOTPRINT_X[1] - sx)
        self.FY = (tabletop.FOOTPRINT_Y[0] - sy, tabletop.FOOTPRINT_Y[1] - sy)
        self.reach = tabletop.SPAWN_REACH
        self.clear = tabletop._SPAWN_FIXTURE_CLEARANCE
        kit = tabletop.KIT
        self.foot = {k: kit[k].footprint for k in G.KIT}

    def need(self, a: str, ja, b: str, jb) -> float:
        """Minimum centre distance the validator accepts between two parts."""
        return self.foot[a] + self.foot[b] + math.hypot(*ja) + math.hypot(*jb) + 0.01


def _spawn(x, y, j, yaw, yj, pose) -> dict:
    sp = {"xy": [round(x, 4), round(y, 4)], "jitter": [round(j[0], 4), round(j[1], 4)], "yaw_deg": yaw,
          "yaw_jitter_deg": yj}
    if pose and list(pose) != ["lying"]:
        sp["pose"] = pose
    return sp


def _valid(tabletop, parts) -> bool:
    try:
        tabletop.TableTask.from_json({"task_id": "probe", "instruction": "probe", "parts": parts,
                                      "goals": [{"part": parts[0]["id"], "seat": "tray"}]}, default_visibility="public")
        return True
    except ValueError:
        return False


def stress_spawns(sc: G.Scene, axis: str, rng: random.Random, tabletop, geo: Geo) -> tuple[list[dict], dict] | None:
    """Spawns for every part with the axis applied to the first goal part; (parts, meta) or None."""
    if axis == "baseline":
        parts = G.sample_spawns(sc, rng, tabletop)
        return (parts, {}) if parts else None
    target = sc.goals[0]["part"]
    for _ in range(600):
        meta: dict = {"target": target}
        placed: dict[str, tuple] = {}
        order = [target] + [k for k in sc.parts if k != target]
        for k in order:
            shape = G.KIT[k][0]
            pose = sc.poses.get(k) or {"lying": 1}
            small = (rng.uniform(0.004, 0.012), rng.uniform(0.004, 0.012))
            j = small if axis != "baseline" else (rng.uniform(0.03, 0.055), rng.uniform(0.02, 0.05))
            f = geo.foot[k]
            if k == target and axis in ("edge_front", "edge_right", "edge_reach", "near_fixture"):
                if axis == "edge_front":
                    x = geo.X[1] - j[0] - rng.uniform(0.0, 0.006)
                    y = rng.uniform(geo.Y[0] + j[1], -0.04)
                elif axis == "edge_right":
                    y = geo.Y[0] + j[1] + rng.uniform(0.0, 0.006)
                    x = rng.uniform(geo.X[0] + 0.12, geo.X[1] - j[0])
                elif axis == "edge_reach":       # far corner: as far from the base as the 1.05 m reach allows
                    y = rng.uniform(geo.Y[0] + j[1], -0.15)
                    by = abs(y + geo.shift[1]) + j[1]
                    bx = math.sqrt(max(geo.reach ** 2 - by ** 2, 0.0)) - j[0] - rng.uniform(0.0, 0.006)
                    x = min(bx - geo.shift[0], geo.X[1] - j[0])
                else:                            # near_fixture: just outside the footprint, parts' side or +x side
                    m = f + geo.clear + 0.001 + rng.uniform(0.0, 0.006)
                    if rng.random() < 0.6:
                        y = geo.FY[0] - m - j[1]
                        x = rng.uniform(geo.FX[0], geo.FX[1])
                    else:
                        x = geo.FX[1] + m + j[0]
                        y = rng.uniform(geo.Y[0] + j[1], geo.FY[1])
                meta.update(x=round(x, 3), y=round(y, 3))
            elif axis == "decoy_adjacent" and k != target and G.KIT[k][0] == G.KIT[target][0] and "near" not in meta:
                tx, ty, tj = placed[target]
                d = geo.need(target, tj, k, j) + rng.uniform(0.0, 0.004)
                a = rng.uniform(-math.pi, math.pi)
                x, y = tx + d * math.cos(a), ty + d * math.sin(a)
                meta["near"] = k
                meta["gap_mm"] = round(1000 * (d - geo.foot[target] - f), 1)
            elif axis == "dense" and k != target:
                an = rng.choice(list(placed))
                ax_, ay_, aj = placed[an]
                d = geo.need(an, aj, k, j) + rng.uniform(0.0, 0.004)
                a = rng.uniform(-math.pi, math.pi)
                x, y = ax_ + d * math.cos(a), ay_ + d * math.sin(a)
            else:
                if "leaning" in pose:
                    y = rng.uniform(-0.16, -0.08)
                    x = rng.uniform(geo.FX[0], geo.FX[1])
                else:
                    x = rng.uniform(0.50 + j[0], 0.98 - j[0])
                    y = rng.uniform(-0.40 + j[1], -0.04 - j[1])
                if k == target and axis == "dense":
                    x = rng.uniform(0.62, 0.86)
                    y = rng.uniform(-0.32, -0.12)
            if axis == "yaw" and shape != "washer":
                # bolt axis radial (pointing at the base) or tangential; nuts at a flat/corner extreme
                bx, by = x + geo.shift[0], y + geo.shift[1]
                radial = math.degrees(math.atan2(by, bx))
                yaw = int(round(radial + rng.choice([0, 90, 180, -90]))) if shape == "bolt" else rng.choice([0, 30])
                yaw = (yaw + 180) % 360 - 180
                meta.setdefault("yaw", {})[k] = yaw
            placed[k] = (x, y, j)
        parts = []
        for k in sc.parts:
            x, y, j = placed[k]
            pose = sc.poses.get(k) or {"lying": 1}
            parts.append({"id": k, "part": k, "spawn": _spawn(x, y, j, 0, 0, pose)})
        # yaws: re-draw per part (kept out of the geometry loop above so retries stay cheap)
        for p in parts:
            k = p["id"]
            shape = G.KIT[k][0]
            if axis == "yaw" and shape != "washer":
                p["spawn"]["yaw_deg"], p["spawn"]["yaw_jitter_deg"] = meta["yaw"][k], 0
            else:
                p["spawn"]["yaw_deg"] = rng.choice([0, 45, 90, 135, 180, -45, -90, -135])
                p["spawn"]["yaw_jitter_deg"] = 180 if shape == "washer" else rng.choice([10, 30, 60])
        if _valid(tabletop, parts):
            return parts, meta
    return None


def build_scene(axis: str, rng: random.Random, fams: list) -> G.Scene:
    if axis == "dense":
        shape = rng.choice(["bolt", "nut", "nut", "washer"])
        fam = rng.choice([f"size_{shape}", f"sort_{shape}s"] if shape != "washer" else ["size_washer"])
        fn = dict(fams)[fam]
    elif axis == "decoy_adjacent":
        # a family that has (or gets) a same-kind decoy
        fam, fn = rng.choice([f for f in fams if f[0].startswith(("tray_", "bore_", "hex_", "size_", "over_"))])
    elif axis in ("pose", "yaw"):
        # families whose goal part can stand, lean or sit on edge, or has a yaw that matters (bolts, nuts)
        fam, fn = rng.choice([f for f in fams if any(s in f[0] for s in ("bolt", "nut", "sort", "multi", "stand"))])
    else:
        fam, fn = rng.choice(fams)
    for _ in range(50):
        sc = G.Scene(rng, fam)
        fn(sc, rng)
        if axis == "decoy_adjacent":
            t = sc.goals[0]["part"]
            if not [k for k in sc.parts if k != t and G.KIT[k][0] == G.KIT[t][0]]:
                extra = G.other_sizes(t, rng, 1)
                if extra and len(sc.parts) < 4:
                    sc.add(extra[0], G.pose_for(extra[0], rng))
            if not [k for k in sc.parts if k != t and G.KIT[k][0] == G.KIT[t][0]]:
                continue
        if axis == "dense" and len(sc.parts) < 4:
            t = sc.goals[0]["part"]
            for k in G.other_sizes(t, rng, 4 - len(sc.parts)):
                if k not in sc.parts:
                    sc.add(k, G.pose_for(k, rng))
        if axis == "pose":
            for k in sc.parts:
                opts = CAN_POSE[G.KIT[k][0]]
                if any(g.get("on") == k for g in sc.goals):       # washer-on-bolt needs the bolt standing
                    continue
                if opts:
                    sc.poses[k] = {rng.choice(opts): 1}
        if len(sc.parts) <= 4:
            return sc
    return sc


def task_doc(sc: G.Scene, axis: str, tid: str, rng: random.Random, tabletop, geo: Geo) -> tuple[dict, dict] | None:
    if len(sc.parts) > 4:
        return None
    got = stress_spawns(sc, axis, rng, tabletop, geo)
    if got is None:
        return None
    parts, meta = got
    base = G.task_json(sc, tid, rng, tabletop)          # goals, decoys, clutter, phrasings from the v4 generator
    if base is None:
        return None
    base["parts"] = parts
    if axis == "dense":         # a same-kind clutter pool (small nuts/washers of the target's kind if it has them)
        t = sc.goals[0]["part"]
        shape = G.KIT[t][0]
        pool = [k for k in G.KIT if G.KIT[k][0] == shape and k not in sc.parts and shape != "bolt"]
        if not pool:
            pool = [k for k in G.KIT if G.KIT[k][0] in ("nut", "washer") and k not in sc.parts and G.KIT[k][1] <= 20]
        rng.shuffle(pool)
        base["clutter"] = [{"part": k} for k in pool[:4]]
    base["description"] = f"Stress (v1, {axis}): " + base["description"].split(": ", 1)[1]
    base["notes"] = ("Our own adversarial stand-in (not organiser content), generated by tools/gen_fastener_stress.py "
                     f"from the public parts package, task schema and engine spawn validator. Axis: {axis}; "
                     f"family: {sc.family}.")
    if axis == "dense" and any(G.KIT[c["part"]][0] in {G.KIT[k][0] for k in sc.parts} for c in base["clutter"]):
        # same-kind clutter: keep only phrasings with an absolute size (M24 / 24 mm), which stay unambiguous
        keep = [ph for ph in base["instructions"]
                if any(ch.isdigit() for ch in (ph["text"] if isinstance(ph, dict) else ph))]
        if not keep:
            return None
        base["instructions"] = keep
    row = {"task": tid, "axis": axis, "family": sc.family, "goals": sc.goals, "parts": sc.parts,
           "poses": {k: list(v) for k, v in sc.poses.items()}, "ordered": sc.ordered, **meta}
    return base, row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks", type=int, default=120, help="tasks to write (spread evenly over the axes)")
    ap.add_argument("--axes", default=",".join(AXES))
    ap.add_argument("--prefix", default="s1")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if a.list:
        rows = json.loads((out / "index" / "axes.json").read_text())
        for r in rows:
            print(f"{r['task']:30s} {r['axis']:15s} {r['family']:24s} {r['goals']}")
        return
    from tools.fastener_pack import _engine
    tabletop = _engine()
    geo = Geo(tabletop)
    rng = random.Random(10_000 + a.seed)
    fams = G.build_families(rng)
    axes = a.axes.split(",")
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.json"):
        old.unlink()
    rows, dropped = [], 0
    for i in range(a.tasks):
        axis = axes[i % len(axes)]
        doc = None
        for attempt in range(8):
            sc = build_scene(axis, rng, fams)
            tid = f"{a.prefix}_{i:03d}_{axis}"[:32]
            got = task_doc(sc, axis, tid, rng, tabletop, geo)
            if got is None:
                dropped += 1
                continue
            doc, row = got
            why = "" if a.no_check else G.check_feasible(doc, tabletop)
            if why:
                dropped += 1
                doc = None
                continue
            break
        if doc is None:
            print(f"DROP {i} {axis}")
            continue
        (out / f"{tid}.json").write_text(json.dumps(doc, indent=1) + "\n")
        rows.append(row)
        print(f"ok  {tid:30s} {doc['description'][9:]}", flush=True)
    (out / "index").mkdir(exist_ok=True)
    (out / "index" / "axes.json").write_text(json.dumps(rows, indent=1) + "\n")
    prof = G.wide_profile()
    prof["clutter"] = {"max": 4, "touching": True}
    prof["notes"] = ("Team stress profile (tools/gen_fastener_stress.py), NOT the organisers' eval profile: the v4 "
                     "wide profile with up to four clutter parts, touching allowed. Mounted under the name 'eval'.")
    (out / "profiles").mkdir(exist_ok=True)
    (out / "profiles" / "eval.json").write_text(json.dumps(prof, indent=1) + "\n")
    print(f"wrote {len(rows)} tasks ({dropped} resamples) -> {out}")


if __name__ == "__main__":
    main()
