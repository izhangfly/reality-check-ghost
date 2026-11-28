"""Summarise tools/modal_real_arm.py JSONs: per (label, condition, task) success, points [90% bootstrap CI], the
real-arm view (success at 600 steps, final state, success lost), stops, tracking, /act timing, safety notices, and
paired deltas vs the clean condition on the same seeds.

    python tools/real_arm_summary.py runs/real_arm_main.json runs/real_arm_p17.json [--md]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np


def ci(x, n_boot: int = 4000, seed: int = 0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (float("nan"),) * 3
    r = np.random.default_rng(seed)
    b = r.choice(x, (n_boot, len(x))).mean(1)
    return float(x.mean()), float(np.percentile(b, 5)), float(np.percentile(b, 95))


def load(paths):
    rows = []
    for p in paths:
        d = json.load(open(p))
        for r in d["episodes"]:
            r.setdefault("label", d.get("label", p))
            rows.append(r)
    return rows


def table(rows):
    g = defaultdict(list)
    for r in rows:
        g[(r["label"], r["cond"], r["task"])].append(r)
    out = []
    for (lab, cond, task), rs in sorted(g.items()):
        ok = [r for r in rs if "error" not in r]
        m, lo, hi = ci([r.get("points", 0.0) for r in rs])
        out.append({
            "arm": lab, "cond": cond, "task": task, "n": len(rs), "errors": len(rs) - len(ok),
            "success": sum(bool(r.get("success")) for r in rs), "points": round(m, 1), "ci90": [round(lo, 1), round(hi, 1)],
            "success_600": sum(bool(r.get("success_600")) for r in ok),
            "final_success": sum(bool(r.get("final_success")) for r in ok),
            "success_lost": sum(bool(r.get("success_lost")) for r in ok),
            "median_first_step": float(np.median([r["first_success_step"] for r in ok if r.get("first_success_step")]))
            if any(r.get("first_success_step") for r in ok) else None,
            "stops": sum(r.get("end_reason") == "protective_stop" for r in ok),
            "track_peak_max": round(max([r.get("track_peak_rad", 0) for r in ok] or [0]), 3),
            "track_over_0.25": sum(r.get("track_peak_rad", 0) > 0.25 for r in ok),
            "eps_act_over_100ms": sum(r.get("act_over_100ms", 0) > 0 for r in ok),
            "act_max_ms": round(max([r.get("act_ms_max", 0) for r in ok] or [0]), 0),
            "act_first_ms_med": round(float(np.median([r.get("act_first_ms", 0) for r in ok] or [0])), 0),
            "safety_over": sum(bool(r.get("safety_over")) for r in ok),
            "platform": dict(sorted({p: sum(r.get("platform") == p for r in ok) for p in
                                     {str(r.get("platform")) for r in ok}}.items())),
            "quality_limits": sorted({str(r.get("quality_limit")) for r in ok if r.get("success")}),
        })
    return out


def paired(rows, base="clean"):
    by = {(r["label"], r["cond"], r["task"], r["seed"]): r for r in rows}
    out = []
    for (lab, cond, task) in sorted({(r["label"], r["cond"], r["task"]) for r in rows}):
        if cond == base:
            continue
        d = [by[(lab, cond, task, s)]["points"] - by[(lab, base, task, s)]["points"]
             for (l2, c2, t2, s) in by if (l2, c2, t2) == (lab, cond, task) and (lab, base, task, s) in by]
        if d:
            m, lo, hi = ci(d)
            out.append({"arm": lab, "cond": cond, "task": task, "n_pairs": len(d), "delta": round(m, 1),
                        "ci90": [round(lo, 1), round(hi, 1)]})
    return out


def failures(rows):
    out = []
    for r in rows:
        if r.get("success") and r.get("final_success"):
            continue
        out.append({"arm": r["label"], "cond": r["cond"], "task": r["task"], "seed": r["seed"],
                    "end": r.get("end_reason"), "success": r.get("success"), "final": r.get("final_success"),
                    "pts": r.get("points"), "goals": [(g["part"], g["seat"], g["met"], g["distance"])
                                                      for g in r.get("goals", [])],
                    "error": r.get("error"), "last": (r.get("events") or [])[-4:]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    rows = load(a.paths)
    res = {"table": table(rows), "paired_vs_clean": paired(rows), "failures": failures(rows)}
    for t in res["table"]:
        print(f"{t['arm']:5s} {t['cond']:11s} {t['task'][:22]:22s} n={t['n']:2d} succ={t['success']:2d} "
              f"pts={t['points']:6.1f} {t['ci90']} s600={t['success_600']} final={t['final_success']} "
              f"lost={t['success_lost']} med1st={t['median_first_step']} stops={t['stops']} "
              f"trk={t['track_peak_max']} act>100={t['eps_act_over_100ms']} actmax={t['act_max_ms']} "
              f"safety={t['safety_over']} plat={t['platform']} err={t['errors']}")
    for p in res["paired_vs_clean"]:
        print("paired", p)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
