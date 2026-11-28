"""Skill coverage matrix (G1): one engine task per (goal type x start pose x part size) cell, built with the v4
stand-in machinery (tools/gen_standins.py), so every cell can be run on many seeds.

    python tools/gen_coverage.py                      # -> configs/fastener_coverage_v1/ (+ feasibility check)
    python tools/gen_coverage.py --list
    python tools/eval_teacher_submission.py --state truth --pack configs/fastener_coverage_v1 --tasks all --seeds 0-5
    python tools/coverage_matrix.py RUN.json          # the matrix (cell -> successes / episodes)

Built only from public material (the parts package, the public task schema and start poses). Each task pins ONE
start pose for its goal part(s) (spawn pose weights {pose: 1}), so a cell's seeds vary only position, yaw, the
fixture and the scene, not the pose. Task ids encode the cell: c_<goal>_<pose>_<size>[_<variant>] (tid_of).

Goal types: tray, tray_standing (a bolt on its head in the tray), bore, hex pocket, washer over a hole,
bolt through a washer, washer on a standing bolt, sort (three bolts / three nuts), ordered 3-goal.
Nut on a bolt is not in the public schema (`on` stacks only bolt/washer), so it is not a cell.
Variant decoy (a same-shape part of another size next to it).
Clutter (nuts/washers, up to 4) comes from gen_standins.task_json on every cell; through-washer and on-bolt cells are
the stacked parts.
"""
from __future__ import annotations

import argparse
import json
import random
import zlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import gen_standins as gs  # noqa: E402

DEFAULT_OUT = ROOT / "configs" / "fastener_coverage_v1"
SZ = {k: k[0] + k.split("_m", 1)[1].split("x")[0] for k in gs.KIT}   # bolt_m16x50 -> b16, nut_m24 -> n24
POSE = {"lying": "ly", "standing": "st", "leaning": "le", "on_edge": "oe", "mixed": "mx"}
GOAL = {"tray": "tray", "tray_standing": "stand", "bore": "bore", "hex": "hex", "washer_over": "over",
        "through": "thru", "on_bolt": "onb", "sort": "sort", "ordered3": "ord3", "tray_multi": "traym"}
POSE_NAME = {v: k for k, v in POSE.items()}
GOAL_NAME = {v: k for k, v in GOAL.items()}


def tid_of(goal: str, pose: str, size: str, variant: str = "") -> str:
    """Engine ids are [a-z][a-z0-9_]{0,31}: c_<goal>_<pose>_<size>[_<variant>]."""
    t = f"c_{GOAL[goal]}_{POSE[pose]}_{size}" + (f"_{variant}" if variant else "")
    assert len(t) <= 32, t
    return t


def _with_decoy(sc: gs.Scene, kit: str, pose: str) -> None:
    for d in gs.other_sizes(kit, random.Random(zlib.crc32(kit.encode())), 1):
        sc.add(d, {pose: 1} if pose in gs.START[gs.KIT[d][0]] else {"lying": 1})


def cells() -> list[tuple[str, callable]]:
    """(task id, builder(sc)) for every cell."""
    C: list[tuple[str, callable]] = []

    def one(goal, kit, pose, seat, kind, extra=None, variant=""):
        tid = tid_of(goal, pose, SZ[kit], variant)

        def build(sc, kit=kit, pose=pose, seat=seat, kind=kind, extra=extra):
            sc.add(kit, {pose: 1})
            g = {"part": kit, "seat": seat}
            if goal == "tray_standing":
                g["pose"] = "standing"
            sc.goals.append(g)
            sc.kind.append(kind)
            if extra:
                extra(sc)
        C.append((tid, build))

    for kit, (shape, _, _) in gs.KIT.items():
        for pose in gs.START[shape]:
            one("tray", kit, pose, "tray", "tray")
    for kit in gs.BORE_OF:
        for pose in gs.START["bolt"]:
            one("tray_standing", kit, pose, "tray", "tray_standing")
            one("bore", kit, pose, gs.BORE_OF[kit], "bore")
        one("bore", kit, "lying", gs.BORE_OF[kit], "bore",
            extra=lambda sc, kit=kit: _with_decoy(sc, kit, "lying"), variant="decoy")
    for kit in gs.HEX_OF:
        for pose in gs.START["nut"]:
            one("hex", kit, pose, gs.HEX_OF[kit], "hex")
        one("hex", kit, "on_edge", gs.HEX_OF[kit], "hex",
            extra=lambda sc, kit=kit: _with_decoy(sc, kit, "on_edge"), variant="decoy")
    for w, bores in gs.WASHER_OVER.items():
        for b in bores:
            tid = tid_of("washer_over", "lying", SZ[w] + "h" + b.split("_m")[1])

            def build(sc, w=w, b=b):
                sc.add(w, {"lying": 1})
                sc.goals.append({"part": w, "seat": b})
                sc.kind.append("washer_bore")
            C.append((tid, build))
    for b, w in gs.THROUGH:
        for pose in gs.START["bolt"]:
            tid = tid_of("through", pose, SZ[b] + SZ[w])

            def build(sc, b=b, w=w, pose=pose):
                sc.add(w, {"lying": 1})
                sc.add(b, {pose: 1})
                sc.goals.append({"part": w, "seat": gs.BORE_OF[b]})
                sc.kind.append("through_washer")
                sc.goals.append({"part": b, "seat": gs.BORE_OF[b], "on": w})
                sc.kind.append("through")
                sc.ordered = True
            C.append((tid, build))
    for w, b in gs.ON_BOLT:
        for decoy in (False, True):
            tid = tid_of("on_bolt", "standing", SZ[w] + SZ[b], "decoy" if decoy else "")

            def build(sc, w=w, b=b, decoy=decoy):
                sc.add(b, {"standing": 1})
                sc.add(w, {"lying": 1})
                sc.goals.append({"part": w, "on": b})
                sc.kind.append("on_bolt")
                if decoy:
                    _with_decoy(sc, w, "lying")
            C.append((tid, build))
    for shape, poses in (("bolt", gs.START["bolt"]), ("nut", gs.START["nut"])):
        for pose in poses:
            tid = tid_of("sort", pose, shape + "s")

            def build(sc, shape=shape, pose=pose):
                kits = list(gs.BORE_OF) if shape == "bolt" else list(gs.HEX_OF)
                for k in kits:
                    sc.add(k, {pose: 1})
                    sc.goals.append({"part": k, "seat": gs.BORE_OF[k] if shape == "bolt" else gs.HEX_OF[k]})
                    sc.kind.append("bore" if shape == "bolt" else "hex")
            C.append((tid, build))
    # ordered 3-goal mixes: bolt + nut + washer, fixed sets so the cell is the same task on every seed
    MIX = [
        ("bolt_m16x50", "lying", "nut_m24", "lying", "washer_m33", "bore_m30"),
        ("bolt_m24x70", "standing", "nut_m30", "on_edge", "washer_m20", "bore_m16"),
        ("bolt_m30x100", "leaning", "nut_m36", "lying", "washer_m12", "tray"),
        ("bolt_m24x70", "lying", "nut_m12", "on_edge", "washer_m33", "bore_m16"),
    ]
    for i, (b, bp, n, np_, w, wseat) in enumerate(MIX):
        tid = tid_of("ordered3", "mixed", f"set{i}")

        def build(sc, b=b, bp=bp, n=n, np_=np_, w=w, wseat=wseat):
            sc.add(w, {"lying": 1})
            sc.add(b, {bp: 1})
            sc.add(n, {np_: 1})
            sc.goals.append({"part": w, "seat": wseat})
            sc.kind.append("tray" if wseat == "tray" else "washer_bore")
            sc.goals.append({"part": b, "seat": gs.BORE_OF[b]})
            sc.kind.append("bore")
            sc.goals.append({"part": n, "seat": gs.HEX_OF.get(n, "tray")})
            sc.kind.append("hex" if n in gs.HEX_OF else "tray")
            sc.ordered = True
        C.append((tid, build))
    # several parts to the tray (they must not land on each other): fixed sets, start poses mixed
    TRAYN = [
        (("bolt_m24x70", "lying"), ("nut_m30", "lying")),
        (("bolt_m30x100", "lying"), ("bolt_m16x50", "standing")),
        (("bolt_m16x50", "leaning"), ("nut_m24", "on_edge"), ("washer_m33", "lying")),
        (("nut_m12", "lying"), ("washer_m20", "lying"), ("nut_m36", "on_edge")),
    ]
    for i, items in enumerate(TRAYN):
        tid = tid_of("tray_multi", "mixed", f"set{i}")

        def build(sc, items=items, i=i):
            for kit, pose in items:
                sc.add(kit, {pose: 1})
                sc.goals.append({"part": kit, "seat": "tray"})
                sc.kind.append("tray")
            sc.ordered = i % 2 == 1
        C.append((tid, build))
    return C


def parse_cell(task_id: str) -> tuple[str, str, str]:
    """c_<goal>_<pose>_<size>[_variant] -> (goal[+variant], pose, size)."""
    bits = task_id.split("_")
    goal = GOAL_NAME.get(bits[1], bits[1]) + (f"+{bits[4]}" if len(bits) > 4 else "")
    return goal, POSE_NAME.get(bits[2], bits[2]), bits[3]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if a.list:
        for p in sorted(out.glob("*.json")):
            d = json.loads(p.read_text())
            print(f"{d['task_id']:48s} {d['description'][24:]}")
        return
    sys.path.insert(0, str(ROOT))
    from tools.fastener_pack import _engine
    tabletop = _engine()
    rng = random.Random(a.seed)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.json"):
        old.unlink()
    written, dropped = 0, []
    for tid, build in cells():
        doc = None
        for attempt in range(8):
            sc = gs.Scene(rng, tid)
            build(sc)
            doc = gs.task_json(sc, tid, rng, tabletop)
            if doc is None:
                continue
            doc["task_id"] = tid
            doc["notes"] = doc["notes"].replace("tools/gen_standins.py", "tools/gen_coverage.py (coverage cell)")
            why = "" if a.no_check else gs.check_feasible(doc, tabletop)
            if why:
                dropped.append((tid, attempt, why))
                doc = None
                continue
            break
        if doc is None:
            print(f"DROP {tid}")
            continue
        (out / f"{tid}.json").write_text(json.dumps(doc, indent=1) + "\n")
        written += 1
        print(f"ok  {tid:48s} {doc['description'][24:]}")
    prof = out / "profiles"
    prof.mkdir(exist_ok=True)
    (prof / "eval.json").write_text(json.dumps(gs.wide_profile(), indent=1) + "\n")
    for d in dropped:
        print("resampled:", *d)
    print(f"wrote {written} cells -> {out}")


if __name__ == "__main__":
    main()
