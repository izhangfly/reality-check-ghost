"""Perception-noise variants of a planner stress set (tools/gen_planner_stress.py cases): the planner's input is
what the cameras saw, not the truth. Each output case is one input case with ONE perturbation, matching the step-0
error modes of the random sweeps (b4-b7: ~40% of M12-M24 nuts/washers and ~8% of large parts unseen; a phantom in
~25% of episodes):

  miss      one part that is neither a goal part nor a stack base is dropped from the parts list
  phantom   one extra detection: a kit of a shape the instruction names, at a free spot on the table
  misread   one non-goal part is read one kit size up or down (same shape)

The parts list is shuffled (detections come in no particular order) and `want` re-indexed; the expected goals
stay the engine's. A case is only emitted when the perturbation leaves every goal part and base in view.

    python tools/planner_perturb.py IN.jsonl OUT.jsonl [--per-case 1] [--seed 0]
    python tools/test_planner_stress.py --set OUT.jsonl --factors perturb_kind,form
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

SIZES = {"bolt": ["bolt_m16x50", "bolt_m24x70", "bolt_m30x100"],
         "nut": ["nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30", "nut_m36"],
         "washer": ["washer_m12", "washer_m16", "washer_m20", "washer_m33"]}


def perturb(case: dict, kind: str, rng: random.Random) -> dict | None:
    parts = [dict(p) for p in case["parts"]]
    want = [list(w) for w in case["want"]]
    need = {w[0] for w in want} | {w[2] for w in want if w[2] >= 0}
    free = [i for i in range(len(parts)) if i not in need]
    text = case["instruction"].lower()
    if kind == "miss":
        if not free:
            return None
        drop = rng.choice(free)
        keep = [i for i in range(len(parts)) if i != drop]
    elif kind == "misread":
        if not free:
            return None
        j = rng.choice(free)
        ks = SIZES[parts[j]["shape"]]
        k = ks.index(parts[j]["kit"]) if parts[j]["kit"] in ks else 0
        alt = [x for x in (k - 1, k + 1) if 0 <= x < len(ks)]
        parts[j]["kit"] = ks[rng.choice(alt)]
        keep = list(range(len(parts)))
    else:
        shapes = [s for s in SIZES if s in text] or [p["shape"] for p in parts]
        shape = rng.choice(shapes)
        for _ in range(60):
            xy = (rng.uniform(0.42, 0.98), rng.uniform(-0.46, -0.12))
            if all(math.dist(xy, p["pos"][:2]) > 0.06 for p in parts):
                break
        else:
            return None
        kit = rng.choice(SIZES[shape])
        parts.append({"kit": kit, "shape": shape, "pos": [round(xy[0], 4), round(xy[1], 4), 0.01],
                      "pose": "lying" if shape == "bolt" else "flat", "material": None, "confidence": 0.9})
        keep = list(range(len(parts)))
    order = keep[:]
    rng.shuffle(order)
    new = {old: n for n, old in enumerate(order)}
    out = dict(case)
    out["parts"] = [parts[i] for i in order]
    out["want"] = [[new[w[0]], w[1], new[w[2]] if w[2] >= 0 else -1, w[3]] for w in want]
    out["factors"] = dict(case.get("factors") or {}, perturb_kind=kind)
    out["id"] = f"{case['id']}/{kind}"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--per-case", type=int, default=1, help="variants of each kind per case")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    n = 0
    with Path(a.out).open("w") as fh:
        for line in Path(a.inp).read_text().splitlines():
            if not line.strip():
                continue
            case = json.loads(line)
            for kind in ("miss", "phantom", "misread"):
                for _ in range(a.per_case):
                    c = perturb(case, kind, rng)
                    if c is not None:
                        fh.write(json.dumps(c) + "\n")
                        n += 1
    print(f"{n} cases -> {a.out}")


if __name__ == "__main__":
    main()
