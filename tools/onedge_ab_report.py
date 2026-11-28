"""Paired arm-vs-BASE table for tools/sweep_packed.py --arms runs (rows carry 'arm').

    python tools/onedge_ab_report.py RUN.json [RUN2.json ...] [--base BASE] [--split]
Per arm: n pairs, success, mean points, mean delta vs base with a 95% bootstrap CI, better/worse counts, protective
stops, max tcp force (safety_peaks), errored rows (dropped from the pairs). --split also prints per pack/profile.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict


def load(paths):
    rows = []
    for p in paths:
        if p.endswith(".jsonl"):
            rows += [json.loads(x) for x in open(p) if x.strip()]
        else:
            rows += json.load(open(p))["episodes"]
    return rows


def ci(d, n=4000, seed=0):
    if not d:
        return (0.0, 0.0)
    rnd = random.Random(seed)
    m = sorted(sum(rnd.choice(d) for _ in d) / len(d) for _ in range(n))
    return m[int(0.025 * n)], m[int(0.975 * n)]


def table(rows, base, label=""):
    by = defaultdict(dict)
    for r in rows:
        if r.get("error"):
            continue
        by[(r.get("pack"), r.get("profile"), r["task"], r["seed"])][r.get("arm", "")] = r
    arms = sorted({a for v in by.values() for a in v})
    if label:
        print(f"--- {label}")
    print(f"{'arm':8s} {'n':>4s} {'succ':>9s} {'pts':>6s} {'d_pts':>7s} {'95% CI':>16s} {'b/w':>7s} {'stops':>5s} {'F_max':>6s} {'steps':>6s}")
    for a in arms:
        pairs = [(v[base], v[a]) for v in by.values() if base in v and a in v]
        if not pairs:
            continue
        d = [y["points"] - x["points"] for x, y in pairs]
        lo, hi = ci(d)
        s = sum(bool(y["success"]) for _, y in pairs)
        stops = sum(1 for _, y in pairs if y.get("protective_stop"))
        fmax = max((float((y.get("safety_peaks") or {}).get("tcp_force_n", 0)) for _, y in pairs), default=0.0)
        better = sum(1 for x in d if x > 1.0)
        worse = sum(1 for x in d if x < -1.0)
        steps = sum(y["steps"] for _, y in pairs) / len(pairs)
        print(f"{a:8s} {len(pairs):4d} {s:4d}/{len(pairs):<4d} {sum(y['points'] for _, y in pairs) / len(pairs):6.1f} "
              f"{sum(d) / len(d):+7.2f} [{lo:+6.2f},{hi:+6.2f}] {better:3d}/{worse:<3d} {stops:5d} {fmax:6.0f} {steps:6.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--base", default="BASE")
    ap.add_argument("--split", action="store_true")
    a = ap.parse_args()
    rows = load(a.runs)
    err = [r for r in rows if r.get("error")]
    print(f"{len(rows)} rows, {len(err)} errored (dropped)")
    table(rows, a.base)
    if a.split:
        for key in sorted({(r.get("pack") or "public", r.get("profile")) for r in rows}):
            table([r for r in rows if (r.get("pack") or "public", r.get("profile")) == key], a.base, f"{key[0]} {key[1]}")


if __name__ == "__main__":
    main()
