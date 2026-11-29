"""Paired A/B report for tools/modal_eval_packed.py --plan runs (arms on the same (task, seed) in one app).

    python tools/pc_ab_report.py --base base RUN.jsonl [RUN2.jsonl ...]

Suites: public b&n, public tray, stand-ins (profile public), stand-ins (profile wide = eval-like). Per arm vs the base:
mean points delta [90% bootstrap CI], completions, steps and Q on the reps both arms completed, protective stops.
Contest total = (tray + b&n + 6 x stand-ins) / 8 with the stand-ins 3 public : 1 eval-like (the loss audit's weights).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np


def suite(r: dict) -> str:
    t = r["task"]
    if t == "bolt_and_nut_to_fixture":
        return "bn"
    if t == "bolt_to_tray":
        return "tray"
    wide = r.get("profile") in ("wide", "eval") or str(r.get("profile_played", "")).startswith("eval") \
        or t.startswith("e")         # the sweep's eval-like packs are e*_ task ids
    return "si_wide" if wide else "si_pub"


def load(paths: list[str]) -> list[dict]:
    rows = []
    for p in paths:
        with open(p) as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def boot(d: np.ndarray, n: int = 4000, seed: int = 0) -> tuple[float, float]:
    if len(d) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return float(np.percentile(m, 5)), float(np.percentile(m, 95))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--base", default="base")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    rows = load(a.paths)
    by = defaultdict(dict)
    for r in rows:      # a later row (a re-run of a hung job) replaces an errored one
        k = (suite(r), r["task"], r["seed"])
        old = by[k].get(r.get("arm", ""))
        if old is None or old.get("error") or not r.get("error"):
            by[k][r.get("arm", "")] = r
    arms = sorted({r.get("arm", "") for r in rows} - {a.base})
    weights = {"tray": 1 / 8, "bn": 1 / 8, "si_pub": 6 / 8 * 0.75, "si_wide": 6 / 8 * 0.25}
    out = {}
    for arm in arms:
        res = {}
        boots = []
        rng = np.random.default_rng(1)
        for s in ("bn", "tray", "si_pub", "si_wide"):
            pairs = [(v[a.base], v[arm]) for k, v in by.items() if k[0] == s and a.base in v and arm in v
                     and not v[a.base].get("error") and not v[arm].get("error")]   # harness errors (hung chunks)
            if not pairs:
                continue
            d = np.array([float(y["points"]) - float(x["points"]) for x, y in pairs])
            both = [(x, y) for x, y in pairs if x["success"] and y["success"]]
            st0 = np.mean([x["steps"] for x, _ in both]) if both else float("nan")
            st1 = np.mean([y["steps"] for _, y in both]) if both else float("nan")
            q0 = np.mean([x.get("quality") or 0 for x, _ in both]) if both else float("nan")
            q1 = np.mean([y.get("quality") or 0 for _, y in both]) if both else float("nan")
            lo, hi = boot(d)
            res[s] = {"n": len(pairs), "delta": round(float(d.mean()), 3), "ci90": [round(lo, 3), round(hi, 3)],
                      "succ": [sum(x["success"] for x, _ in pairs), sum(y["success"] for _, y in pairs)],
                      "steps_both": [round(st0, 1), round(st1, 1)], "q_both": [round(q0, 4), round(q1, 4)],
                      "better": int((d > 0.5).sum()), "worse": int((d < -0.5).sum()),
                      "stops": [sum(1 for x, _ in pairs if x.get("protective_stop")),
                                sum(1 for _, y in pairs if y.get("protective_stop"))],
                      "errors": [sum(1 for x, _ in pairs if x.get("error")), sum(1 for _, y in pairs if y.get("error"))]}
            boots.append((weights[s], d))
        if boots:
            tot = sum(w * d.mean() for w, d in boots) / sum(w for w, _ in boots)
            sims = []
            for _ in range(4000):
                sims.append(sum(w * d[rng.integers(0, len(d), len(d))].mean() for w, d in boots)
                            / sum(w for w, _ in boots))
            res["contest"] = {"delta": round(float(tot), 3),
                              "ci90": [round(float(np.percentile(sims, 5)), 3), round(float(np.percentile(sims, 95)), 3)]}
        out[arm] = res
        print(f"== {arm} vs {a.base}")
        for s, v in res.items():
            print(f"  {s:8s} {v}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
