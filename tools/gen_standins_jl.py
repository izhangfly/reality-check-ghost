"""Stand-in pack jl1 (configs/fastener_tasks_jl1): about 46 hidden-like tasks that fill the most likely and least
tested cells (mostly M2: two unordered goals), written only from the public rules, the kit and the public task
conventions. Alex-owned; not organiser content. See notes/JUDGED_LIKE_SUITE.md.

    RC_ENGINE=<engine 60b22ac+> python tools/gen_standins_jl.py --out configs/fastener_tasks_jl1

Public conventions every task follows: spawn slots copy the public anchors (0.70,-0.15), (0.70,-0.34), (0.87,-0.07)
(a 4th part at (0.80,-0.25)), jitter about 0.045 x 0.028 (shrunk only as far as the engine's no-touch rule needs),
yaw jitter 30; start poses M16 bolt lying 7 / leaning 3, M24 / M30 bolt lying 2 / leaning 1 / standing 1, nuts lying 7
/ on_edge 3, washers lying, decoys lying; clutter 3-4 nuts or washers (M12-M20, washer_m33) of a kind no task part
has; 8 phrasings by kind / size / position (first unconditional, at most one with an M-number), no material words;
decoys are same-kind parts of another size with not_in covering every hole or pocket; spawn_swap on half the tasks
with a same-kind pair.

Every task is checked before it is written (the generator refuses to write a pack with a failing task):
TableTask.from_pack on the engine, the rule exclusions (n_goals <= 2, no material words, no bolt clutter, no
non-lying washer, size-matched goals only), the public envelope, and 16 seeds x the public profile through the
engine's own episode draw (layout, clutter, instruction conditions). No task is dropped for being hard.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import judged_like as J  # noqa: E402

SLOTS = [(0.70, -0.15), (0.70, -0.34), (0.87, -0.07), (0.80, -0.25)]
JIT = {0: (0.045, 0.028), 1: (0.045, 0.028), 2: (0.03, 0.04), 3: (0.03, 0.028)}
BOLT = {16: "bolt_m16x50", 24: "bolt_m24x70", 30: "bolt_m30x100"}
NUT = {24: "nut_m24", 30: "nut_m30", 36: "nut_m36"}
BORES = ["bore_m16", "bore_m24", "bore_m30"]
HEXES = ["hex_m24", "hex_m30", "hex_m36"]
CLUTTER_POOL = ["washer_m12", "washer_m16", "washer_m20", "washer_m33", "nut_m12", "nut_m16", "nut_m20"]
NUT_MIX = {"public": {"lying": 7, "on_edge": 3}, "edge": {"lying": 5, "on_edge": 5}}
BOLT_MIX = {"public": {"lying": 2, "leaning": 1, "standing": 1}, "flat": {"lying": 1, "leaning": 1, "standing": 1}}


def pose_for(pid: str, mix: str = "public", decoy: bool = False):
    if decoy:
        return None
    k = J.kind(pid)
    if k == "nut":
        return NUT_MIX[mix if mix in NUT_MIX else "public"]
    if k == "bolt":
        return {"lying": 7, "leaning": 3} if pid == "bolt_m16x50" else BOLT_MIX[mix if mix in BOLT_MIX else "public"]
    return None


def P(name: str, pid: str, mix: str = "public", decoy: bool = False, pose=None) -> dict:
    return {"id": name, "part": pid, "_pose": pose if pose is not None else pose_for(pid, mix, decoy)}


def _spawn(p: dict, slot: int, scale: float) -> dict:
    jx, jy = JIT[slot]
    sp = {"xy": list(SLOTS[slot]), "jitter": [round(jx * scale, 4), round(jy * scale, 4)], "yaw_deg": 0,
          "yaw_jitter_deg": 30}
    if p["_pose"]:
        sp["pose"] = p["_pose"]
    return {"id": p["id"], "part": p["part"], "spawn": sp}


LAYOUTS = {2: [[0, 2], [0, 1], [1, 2]], 3: [[0, 1, 2], [0, 1, 3], [0, 2, 3]], 4: [[0, 1, 2, 3]]}


def _fit(entry_parts: list[dict], scene_extra: dict, swap: bool, engine) -> list[dict]:
    """Slots and the largest jitter scale the engine accepts (no-touch, fixture clearance, reach, box)."""
    last = None
    for slots in LAYOUTS[len(entry_parts)]:
        for scale in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4):
            parts = [_spawn(p, s, scale) for p, s in zip(entry_parts, slots)]
            doc = dict(scene_extra, parts=parts, spawn_swap=swap)
            try:
                engine.TableTask.from_json(doc, default_visibility="public")
                return parts
            except ValueError as exc:
                last = exc
    raise ValueError(f"{scene_extra.get('task_id')}: no layout fits ({last})")


def task(tid: str, family: str, parts: list[dict], goals: list[dict], decoys=(), ordered=False, swap=False,
         note: str = "", engine=None) -> dict:
    base = {"task_id": tid, "kind": "tabletop", "visibility": "public", "instruction": "x", "goals": goals,
            "decoys": list(decoys), "ordered": ordered}
    laid = _fit(parts, base, swap, engine)
    doc = {"task_id": tid, "kind": "tabletop", "visibility": "public",
           "description": f"Hidden-like stand-in (not organiser content), family {family}: {note}",
           "parts": laid, "goals": goals, "decoys": list(decoys), "ordered": ordered, "spawn_swap": swap}
    doc["instructions"] = J.phrase_pool(doc, ordered, f"jl1|{tid}", n=8, metric_max=1)
    doc["clutter"] = J.clutter_for(doc, CLUTTER_POOL, cap=4)
    doc["notes"] = ("Built by tools/gen_standins_jl.py from public conventions only (anchors, start-pose weights, "
                    "phrasing rules, decoy rule). Size-matched goals; decoys cover every hole or pocket.")
    return {k: doc[k] for k in ("task_id", "kind", "visibility", "description", "instructions", "parts", "goals",
                                "decoys", "ordered", "spawn_swap", "clutter", "notes") if k in doc}


def variant_task(tid: str, family: str, variants: list[tuple[list[dict], list[dict], list[dict]]], note: str,
                 engine) -> dict:
    vs = []
    for i, (parts, goals, decoys) in enumerate(variants):
        base = {"task_id": tid, "kind": "tabletop", "visibility": "public", "instruction": "x", "goals": goals,
                "decoys": decoys}
        laid = _fit(parts, base, False, engine)
        v = {"parts": laid, "goals": goals, "decoys": decoys}
        v["instructions"] = J.phrase_pool(v, False, f"jl1|{tid}|{i}", n=8, metric_max=1)
        vs.append(v)
    doc = {"task_id": tid, "kind": "tabletop", "visibility": "public",
           "description": f"Hidden-like stand-in (not organiser content), family {family}: {note}",
           "variants": vs, "ordered": False}
    doc["clutter"] = J.clutter_for(doc, CLUTTER_POOL, cap=4)
    doc["notes"] = "Variants by seed parity (seed % 2) swap which bolt is the goal: the P1 mechanic with two goals."
    return doc


def bolt_decoy(pid: str) -> dict:
    return {"part": pid, "not_in": list(BORES)}


def nut_decoy(pid: str) -> dict:
    return {"part": pid, "not_in": list(HEXES)}


def families(engine) -> list[tuple[str, dict]]:
    out = []
    # F1: M2 public-like, bolt->bore + nut->pocket + one same-kind decoy (8 combos x {decoy bolt, decoy nut})
    combos = [(b, n) for b in (16, 24, 30) for n in (24, 30, 36) if (b, n) != (16, 30)]
    other_b = {16: [24, 30], 24: [16, 30], 30: [16, 24]}
    other_n = {24: [30, 36], 30: [24, 36], 36: [24, 30]}
    for i, (b, n) in enumerate(combos):
        db = other_b[b][i % 2]
        tid = f"jl1_f1_b{b}n{n}_db"
        out.append(("F1", task(tid, "F1", [P("bolt", BOLT[b]), P("decoy", BOLT[db], decoy=True), P("nut", NUT[n])],
                               [{"part": "bolt", "seat": f"bore_m{b}"}, {"part": "nut", "seat": f"hex_m{n}"}],
                               [bolt_decoy("decoy")], swap=i % 2 == 0,
                               note=f"M{b} bolt to its hole and M{n} nut to its pocket, an M{db} decoy bolt.",
                               engine=engine)))
        dn = other_n[n][(i + 1) % 2]
        tid = f"jl1_f1_b{b}n{n}_dn"
        out.append(("F1", task(tid, "F1", [P("nut", NUT[n]), P("decoy", NUT[dn], decoy=True), P("bolt", BOLT[b])],
                               [{"part": "bolt", "seat": f"bore_m{b}"}, {"part": "nut", "seat": f"hex_m{n}"}],
                               [nut_decoy("decoy")], swap=i % 2 == 1,
                               note=f"M{b} bolt to its hole and M{n} nut to its pocket, an M{dn} decoy nut.",
                               engine=engine)))
    # F2: M2 seat + tray
    f2 = [("b24_n30t", [P("bolt", BOLT[24]), P("nut", NUT[30])], [{"part": "bolt", "seat": "bore_m24"}, {"part": "nut", "seat": "tray"}]),
          ("b30_n24t", [P("bolt", BOLT[30]), P("nut", NUT[24])], [{"part": "bolt", "seat": "bore_m30"}, {"part": "nut", "seat": "tray"}]),
          ("n30_b24t", [P("bolt", BOLT[24]), P("nut", NUT[30])], [{"part": "nut", "seat": "hex_m30"}, {"part": "bolt", "seat": "tray"}]),
          ("n24_b30t", [P("bolt", BOLT[30]), P("nut", NUT[24])], [{"part": "nut", "seat": "hex_m24"}, {"part": "bolt", "seat": "tray"}]),
          ("n36_b24s", [P("bolt", BOLT[24]), P("nut", NUT[36])], [{"part": "nut", "seat": "hex_m36"}, {"part": "bolt", "seat": "tray", "pose": "standing"}]),
          ("n30_b30s", [P("bolt", BOLT[30]), P("nut", NUT[30])], [{"part": "nut", "seat": "hex_m30"}, {"part": "bolt", "seat": "tray", "pose": "standing"}])]
    for name, parts, goals in f2:
        out.append(("F2", task(f"jl1_f2_{name}", "F2", parts, goals, note="one part to its seat, the other to the tray.",
                               engine=engine)))
    # F3: M2 same-type sort, unordered
    f3 = [("bolt", 16, 24), ("bolt", 24, 30), ("bolt", 16, 30), ("nut", 24, 36), ("nut", 30, 36), ("nut", 24, 30)]
    for i, (k, a, b) in enumerate(f3):
        kit = BOLT if k == "bolt" else NUT
        seat = "bore_m" if k == "bolt" else "hex_m"
        out.append(("F3", task(f"jl1_f3_{k}{a}_{b}", "F3", [P("small", kit[a]), P("large", kit[b])],
                               [{"part": "small", "seat": f"{seat}{a}"}, {"part": "large", "seat": f"{seat}{b}"}],
                               swap=i % 2 == 0, note=f"two {k}s, each to its own seat (M{a}, M{b}).", engine=engine)))
    # F4: O2 ordered, nut first then bolt (two with a decoy bolt)
    f4 = [(36, 24, None), (24, 30, 16), (30, 16, None), (36, 30, 24)]
    for n, b, d in f4:
        parts = [P("bolt", BOLT[b])] + ([P("decoy", BOLT[d], decoy=True)] if d else []) + [P("nut", NUT[n])]
        out.append(("F4", task(f"jl1_f4_n{n}_b{b}" + (f"_d{d}" if d else ""), "F4", parts,
                               [{"part": "nut", "seat": f"hex_m{n}"}, {"part": "bolt", "seat": f"bore_m{b}"}],
                               [bolt_decoy("decoy")] if d else [], ordered=True,
                               note=f"ordered: the M{n} nut first, then the M{b} bolt.", engine=engine)))
    # F5: M2 with seed-parity variants swapping which bolt is the goal
    for a, b, n in ((16, 24, 24), (24, 30, 36)):
        vs = []
        for goal, dec in ((a, b), (b, a)):
            vs.append(([P("bolt", BOLT[goal]), P("decoy", BOLT[dec], decoy=True), P("nut", NUT[n])],
                       [{"part": "bolt", "seat": f"bore_m{goal}"}, {"part": "nut", "seat": f"hex_m{n}"}],
                       [bolt_decoy("decoy")]))
        out.append(("F5", variant_task(f"jl1_f5_b{a}b{b}_n{n}", "F5", vs,
                                       f"M{a} and M{b} bolts and an M{n} nut; the goal bolt swaps by seed parity.",
                                       engine)))
    # F6: S1 unused seats, two pose mixes each
    for mix in ("edge", "public"):
        out.append(("F6", task(f"jl1_f6_n36_d30_{mix}", "F6", [P("nut", NUT[36], mix), P("decoy", NUT[30], decoy=True)],
                               [{"part": "nut", "seat": "hex_m36"}], [nut_decoy("decoy")], swap=mix == "edge",
                               note="the larger nut to the M36 pocket, an M30 decoy nut.", engine=engine)))
        out.append(("F6", task(f"jl1_f6_n24_d30_{mix}", "F6", [P("nut", NUT[24], mix), P("decoy", NUT[30], decoy=True)],
                               [{"part": "nut", "seat": "hex_m24"}], [nut_decoy("decoy")], swap=mix == "public",
                               note="the smaller nut to the M24 pocket, an M30 decoy nut.", engine=engine)))
    for (b, d), mix in (((24, 16), "public"), ((24, 30), "flat"), ((30, 24), "public"), ((30, 16), "flat")):
        out.append(("F6", task(f"jl1_f6_b{b}_d{d}_{mix}", "F6", [P("bolt", BOLT[b], mix), P("decoy", BOLT[d], decoy=True)],
                               [{"part": "bolt", "seat": f"bore_m{b}"}], [bolt_decoy("decoy")], swap=b == 24,
                               note=f"the M{b} bolt to its hole, an M{d} decoy bolt.", engine=engine)))
    # F7: K2 + W1 light top-up
    for b in (30, 24):
        out.append(("F7", task(f"jl1_f7_k2_b{b}w33", "F7", [P("bolt", BOLT[b]), P("washer", "washer_m33")],
                               [{"part": "washer", "seat": f"bore_m{b}"}, {"part": "bolt", "seat": f"bore_m{b}", "on": "washer"}],
                               note=f"the washer over the M{b} hole, the bolt through it into the hole.", engine=engine)))
        out.append(("F7", task(f"jl1_f7_w1_w33on{b}", "F7",
                               [P("bolt", BOLT[b], pose={"standing": 1}), P("washer", "washer_m33")],
                               [{"part": "washer", "on": "bolt"}],
                               note=f"the washer onto a standing M{b} bolt.", engine=engine)))
    return out


def validate(doc: dict, engine, pack_dir: Path, seeds: int = 16) -> list[str]:
    """Rule checks plus the engine's own episode draw on `seeds` seeds (public profile)."""
    errs = []
    try:
        t = engine.TableTask.from_pack(doc, pack_dir)
    except ValueError as exc:
        return [f"engine: {exc}"]
    for sc in J.tag_task(doc):
        ex = J.exclusion(sc)
        if ex:
            errs.append(f"rule: {ex}")
        if sc["n_goals"] > 2:
            errs.append("n_goals > 2")
        if J.off_envelope(sc):
            errs.append("off public envelope")
        if sc["metric_share"] * sc["n_instr"] > 1.01:
            errs.append("more than one M-number phrasing")
    texts = [x for sc in doc.get("variants", [doc]) for x in J._texts(sc["instructions"])]
    if any(J.MAT.search(x) for x in texts):
        errs.append("material word in a phrasing")
    for sc in doc.get("variants", [doc]):
        if not 6 <= len(sc["instructions"]) <= 9:
            errs.append(f"{len(sc['instructions'])} phrasings (want 6-9)")
    try:
        engine.TASKS[t.task_id] = t
        env = engine.TabletopEnv(t.task_id)
        for s in range(seeds):
            env._use_variant(t.variant_index(s))
            env._draw_episode(s, "public")
    except Exception as exc:  # noqa: BLE001
        errs.append(f"episode draw: {type(exc).__name__}: {exc}")
    return errs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "configs" / "fastener_tasks_jl1"))
    ap.add_argument("--seeds", type=int, default=16, help="engine episode draws per task (public profile)")
    a = ap.parse_args()
    from rc.sim.tabletop_env import _import_engine
    _import_engine()
    from rc_engine.tasks import tabletop as engine
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(exist_ok=True)
    tasks = families(engine)
    bad = {}
    for _fam, doc in tasks:
        e = validate(doc, engine, out, a.seeds)
        if e:
            bad[doc["task_id"]] = e
    if bad:
        print(json.dumps(bad, indent=1))
        raise SystemExit(f"refusing to write: {len(bad)} task(s) fail validation")
    for old in out.glob("*.json"):
        old.unlink()
    index = {}
    for fam, doc in tasks:
        (out / f"{doc['task_id']}.json").write_text(json.dumps(doc, indent=1) + "\n")
        scenes = J.tag_task(doc)
        index[doc["task_id"]] = {"family": fam, "scenes": [J.scene_summary(t) for t in scenes]}
    cells = Counter(s["cell"] for v in index.values() for s in v["scenes"][:1])
    meta = {"format": "ghost-jl1-pack-v1", "generator": "tools/gen_standins_jl.py", "n_tasks": len(index),
            "families": dict(Counter(v["family"] for v in index.values())), "cells": dict(cells),
            "validated": {"engine": str(getattr(engine, "__file__", "")), "episode_draw_seeds": a.seeds},
            "tasks": index}
    (out / "meta" / "index.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "tasks"}, indent=1))


if __name__ == "__main__":
    main()
