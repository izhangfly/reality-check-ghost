"""Held-out cases for duplicate detections: one physical part perceived twice (same kit, ~1 cm apart, the copy less
confident). A part has at most one goal (engine rule), so the copy must never get a goal of its own; in particular
'the other nut' / 'every nut' / 'both nuts' must not pick it. Written before running any planner on them.

    python tools/gen_planner_dup_parts.py --out configs/planner_stress/dup_parts_v1.jsonl

Truth uses the real (more confident) detection's index. The copy is listed before or after the real part (both
orders), 3 scenes each. Same case format as stress_v1 (half 'dup'). Pure Python.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_planner_stress import factors, jitter_seats, part_dict  # noqa: E402

# scenes: kits with the duplicated one named by key "dup"; goals refer to kit keys
SCENES = {
    "nuts": {"kits": [("m24", "nut_m24", "lying"), ("m36", "nut_m36", "lying"), ("b16", "bolt_m16x50", "lying")], "dup": "m36"},
    "washer": {"kits": [("w", "washer_m33", "lying"), ("b30", "bolt_m30x100", "standing")], "dup": "w"},
    "bolts": {"kits": [("b30", "bolt_m30x100", "lying"), ("b16", "bolt_m16x50", "lying")], "dup": "b30"},
    "nuts3": {"kits": [("m24", "nut_m24", "lying"), ("m30", "nut_m30", "lying"), ("m36", "nut_m36", "lying")], "dup": "m30"},
}
CASES = [   # (scene, instruction, [(key, seat, on key or "", pose)])
    ("nuts", "Seat the M36 nut in its hex pocket and put the other nut in the tray.", [("m36", "hex_m36", "", ""), ("m24", "tray", "", "")]),
    ("nuts", "Put every nut in the hex pocket that matches it.", [("m24", "hex_m24", "", ""), ("m36", "hex_m36", "", "")]),
    ("nuts", "Put all the nuts in the tray.", [("m24", "tray", "", ""), ("m36", "tray", "", "")]),
    ("nuts", "Put both nuts in the tray.", [("m24", "tray", "", ""), ("m36", "tray", "", "")]),
    ("nuts", "Seat the largest nut in its hex pocket and the smaller nut in the tray.", [("m36", "hex_m36", "", ""), ("m24", "tray", "", "")]),
    ("nuts", "Seat the M36 nut in its pocket, then put the remaining nut in the tray.", [("m36", "hex_m36", "", ""), ("m24", "tray", "", "")]),
    ("nuts", "Put the M36 nut in its hex pocket and the M16 bolt in its hole.", [("m36", "hex_m36", "", ""), ("b16", "bore_m16", "", "")]),
    ("nuts", "Put the M24 nut in the tray, then seat the other nut in its hex pocket.", [("m24", "tray", "", ""), ("m36", "hex_m36", "", "")]),
    ("washer", "Slide the washer onto the bolt.", [("w", "", "b30", "")]),
    ("washer", "Put the washer in the tray and the bolt in its hole.", [("w", "tray", "", ""), ("b30", "bore_m30", "", "")]),
    ("bolts", "Put both bolts in their holes.", [("b30", "bore_m30", "", ""), ("b16", "bore_m16", "", "")]),
    ("bolts", "Insert the M30 bolt into its hole and put the other bolt in the tray.", [("b30", "bore_m30", "", ""), ("b16", "tray", "", "")]),
    ("bolts", "Put each bolt in the hole that matches its size.", [("b30", "bore_m30", "", ""), ("b16", "bore_m16", "", "")]),
    ("nuts3", "Put the middle-sized nut in its hex pocket and the other two nuts in the tray.",
     [("m30", "hex_m30", "", ""), ("m24", "tray", "", ""), ("m36", "tray", "", "")]),
    ("nuts3", "Seat all three nuts in their hex pockets.", [("m24", "hex_m24", "", ""), ("m30", "hex_m30", "", ""), ("m36", "hex_m36", "", "")]),
    ("nuts3", "Put the M30 nut in the tray and the largest nut in its hex pocket.", [("m30", "tray", "", ""), ("m36", "hex_m36", "", "")]),
]
XY = [(0.64, -0.29), (0.80, -0.21), (0.64, -0.46), (0.92, -0.38)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="configs/planner_stress/dup_parts_v1.jsonl")
    ap.add_argument("--seed", type=int, default=96)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    cases = []
    for ci, (sc, text, goals) in enumerate(CASES):
        spec = SCENES[sc]
        for dup_first in (False, True):
            for r in range(a.reps):
                seats = jitter_seats(rng)
                parts, index = [], {}
                for k, (key, kit, pose) in enumerate(spec["kits"]):
                    x, y = XY[k]
                    x, y = x + rng.uniform(-0.02, 0.02), y + rng.uniform(-0.02, 0.02)
                    real = part_dict(kit, (x, y), pose)
                    if key == spec["dup"]:
                        copy = part_dict(kit, (x + rng.uniform(-0.012, 0.012), y + rng.uniform(-0.012, 0.012)), pose)
                        copy["confidence"] = round(rng.uniform(0.35, 0.6), 2)
                        if dup_first:
                            parts.append(copy)
                        index[key] = len(parts)
                        parts.append(real)
                        if not dup_first:
                            parts.append(copy)
                    else:
                        index[key] = len(parts)
                        parts.append(real)
                want = [[index[k], seat, index[on] if on else -1, pose] for k, seat, on, pose in goals]
                c = {"id": f"dup/{sc}/c{ci}/{'first' if dup_first else 'after'}/r{r}", "source": "dup_parts", "half": "dup",
                     "tier": "paraphrase", "instruction": text, "parts": parts, "seats": seats, "want": want,
                     "ordered": False}
                c["factors"] = {**factors(c), "dup_first": dup_first, "scene": sc}
                cases.append(c)
    Path(a.out).write_text("".join(json.dumps(c) + "\n" for c in cases))
    print(f"{len(cases)} cases -> {a.out}")


if __name__ == "__main__":
    main()
