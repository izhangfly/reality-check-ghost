"""Job plans for the placement-precision / speed sweep (`modal_eval_packed.py --plan`).

    python tools/ps_plan.py --out DIR            # DIR/plan_cam.json (camera, ~1,480 jobs), DIR/plan_truth.json (~300)

Pack: configs/sweep/ps_mix = two fresh gen_standins packs (seeds 9900101, 9900202; the 5 three-goal forms dropped;
ids p1_*, p2_*) + the coverage / cov2 / cov3 tasks of configs/fastener_tasks_v3, with the wider scene profile
profiles/eval.json. No hl1 / jl1 / champion_gate scene is in it (content-hash checked against
configs/champion_gate/standins). Public b&n and tray are the built-in tasks.

Every job gets its own fresh seed from [9,900,000, 9,990,000) (unique). A job is
[task, seed, nudge, cfg, profile, arm]; profile public | wide. The truth plan re-runs a stratified 300 of the camera
jobs with the same (task, seed, profile), so each truth row pairs with a camera row.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "configs" / "sweep" / "ps_mix"
SEED_LO, SEED_HI = 9_900_000, 9_990_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-bn", type=int, default=160)
    ap.add_argument("--n-tray", type=int, default=80)
    ap.add_argument("--rng-seed", type=int, default=9_900_000, help="batch id: a different value draws different seeds")
    ap.add_argument("--exclude", default="", help="plan JSON(s) (comma list) whose seeds must not be reused")
    a = ap.parse_args()
    rng = random.Random(a.rng_seed)
    used = set()
    for pth in [x for x in a.exclude.split(",") if x]:
        used |= {j[1] for j in json.loads(Path(pth).read_text())}
    ids = sorted(json.loads(p.read_text())["task_id"] for p in PACK.glob("*.json"))
    v4 = [t for t in ids if t.startswith(("p1_", "p2_"))]
    cov = [t for t in ids if t.startswith("cov")]
    seeds = [x for x in rng.sample(range(SEED_LO, SEED_HI), 6000) if x not in used][:4000]
    it = iter(seeds)
    jobs = []

    def add(task, profile, n):
        for _ in range(n):
            jobs.append([task, next(it), False, "", profile, "cam"])
    for t in v4:
        add(t, "public", 6)
        add(t, "wide", 4)
    for t in cov:
        add(t, "public", 5)
        add(t, "wide", 3)
    add("bolt_and_nut_to_fixture", "public", a.n_bn)
    add("bolt_to_tray", "public", a.n_tray)
    rng.shuffle(jobs)
    # truth subset: one public + one wide per v4 task, one public per coverage task, 40 b&n, the rest tray
    truth, seen = [], set()
    for j in jobs:
        t, prof = j[0], j[4]
        k = (t, prof)
        if t in v4 and k not in seen:
            seen.add(k)
            truth.append(j)
        elif t in cov and prof == "public" and k not in seen:
            seen.add(k)
            truth.append(j)
    bn = [j for j in jobs if j[0] == "bolt_and_nut_to_fixture"][:40]
    tr = [j for j in jobs if j[0] == "bolt_to_tray"][:300 - len(truth) - len(bn)]
    truth += bn + tr
    truth = [list(j[:5]) + ["truth"] for j in truth]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan_cam.json").write_text(json.dumps(jobs))
    (out / "plan_truth.json").write_text(json.dumps(truth))
    from collections import Counter
    print(len(jobs), "camera jobs;", len(truth), "truth jobs")
    print(Counter((j[4], "v4" if j[0] in v4 else "cov" if j[0] in cov else j[0]) for j in jobs))
    print(Counter((j[4], "v4" if j[0] in v4 else "cov" if j[0] in cov else j[0]) for j in truth))


if __name__ == "__main__":
    main()
