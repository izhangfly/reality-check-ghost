"""Paired A/B report for a `tools/modal_nut_diag.py` JSON (two arms, same task x seed jobs).

    python tools/ab_report.py /tmp/ab.json [--arms "|env.RC_SEAT_RIMS=0"]
    python tools/ab_report.py --a /tmp/x.json: --b /tmp/y.json:env.RC_SEAT_RIMS=0     # arms from two runs (FILE:ARM)

Per task and overall: n pairs, points per arm, paired diff with a 90% bootstrap CI (seeds resampled), success,
mean Q on goals-met reps, steps, protective stops; and the nut->pocket decomposition (`nut_diag`): pocket estimate
error, in-hand error at the pre-place pose, final centre error.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict

import numpy as np


def boot_ci(d: np.ndarray, n_boot: int = 4000, seed: int = 0) -> tuple[float, float]:
    if len(d) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    m = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(1)
    return float(np.percentile(m, 5)), float(np.percentile(m, 95))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default="")
    ap.add_argument("--arms", default="")
    ap.add_argument("--a", default="", help="FILE:ARM for arm A (with --b: arms from two runs)")
    ap.add_argument("--b", default="")
    a = ap.parse_args()
    if a.a and a.b:
        rows = []
        for tag, spec in (("A", a.a), ("B", a.b)):
            f, arm = spec.split(":", 1)
            for r in json.load(open(f))["episodes"]:
                if r.get("cfg", "") == arm:
                    rows.append({**r, "cfg": tag})
        A, B = "A", "B"
        a.path = f"A={a.a} B={a.b}"
    else:
        doc = json.load(open(a.path))
        rows = doc["episodes"]
        arms = a.arms.split("|") if a.arms else doc["args"]["arms"]
        A, B = arms[0], arms[1]
    by = defaultdict(dict)
    for r in rows:
        by[(r["task"], r["seed"])][r.get("cfg", "")] = r
    pairs = [(k, v[A], v[B]) for k, v in by.items() if A in v and B in v]
    tasks = sorted({k[0] for k, _, _ in pairs})

    def stats(rs):
        pts = np.array([x["points"] for x in rs])
        q = [x["quality"] for x in rs if x.get("success") and x.get("quality") is not None]
        return {"pts": pts.mean(), "succ": sum(bool(x.get("success")) for x in rs),
                "q": float(np.mean(q)) if q else float("nan"), "steps": np.mean([x.get("steps", 0) for x in rs]),
                "stops": sum(1 for x in rs if x.get("protective_stop")), "err": sum(1 for x in rs if x.get("error"))}

    hdr = "| task | n | A pts | B pts | B-A [90% CI] | A succ | B succ | A Q | B Q | A steps | B steps | stops A/B |"
    print(f"A = '{A or 'main'}'  B = '{B}'  file {a.path}")
    print(hdr)
    print("|" + "---|" * 12)
    tot = []
    for t in tasks + ["ALL"]:
        ps = [p for p in pairs if t == "ALL" or p[0][0] == t]
        sa, sb = stats([p[1] for p in ps]), stats([p[2] for p in ps])
        d = np.array([p[2]["points"] - p[1]["points"] for p in ps])
        lo, hi = boot_ci(d)
        print(f"| {t} | {len(ps)} | {sa['pts']:.1f} | {sb['pts']:.1f} | {d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}] | "
              f"{sa['succ']}/{len(ps)} | {sb['succ']}/{len(ps)} | {sa['q']:.2f} | {sb['q']:.2f} | {sa['steps']:.0f} | "
              f"{sb['steps']:.0f} | {sa['stops']}/{sb['stops']} |")
    # public-only and pack-only summaries
    for name, sel in (("public", lambda t: t in ("bolt_to_tray", "bolt_and_nut_to_fixture")),
                      ("stand-ins", lambda t: t not in ("bolt_to_tray", "bolt_and_nut_to_fixture"))):
        ps = [p for p in pairs if sel(p[0][0])]
        if not ps:
            continue
        d = np.array([p[2]["points"] - p[1]["points"] for p in ps])
        lo, hi = boot_ci(d)
        sa, sb = stats([p[1] for p in ps]), stats([p[2] for p in ps])
        print(f"{name}: n={len(ps)} A {sa['pts']:.1f} B {sb['pts']:.1f} diff {d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}] "
              f"succ {sa['succ']} -> {sb['succ']}, Q {sa['q']:.3f} -> {sb['q']:.3f}, stops {sa['stops']}/{sb['stops']}")
    # nut decomposition per arm
    for arm in (A, B):
        ep, hand, fin, pre_t = [], [], [], []
        for r in rows:
            if r.get("cfg", "") != arm:
                continue
            for x in r.get("nut_diag") or []:
                if x.get("tag") == "pre" and "e_hand" in x:
                    ep.append(math.hypot(*x["e_pocket"]))
                    hand.append(math.hypot(*x["e_hand"]))
                    pre_t.append(math.hypot(*x["t_off"]))
            for f in r.get("nut_final") or []:
                if f["z_above_floor_mm"] < 20:
                    fin.append(f["err_mm"])
        if ep:
            med = lambda v: f"{np.median(v):.2f}/{np.percentile(v, 90):.2f}"
            print(f"nut decomposition arm '{arm or 'main'}' (median/p90 mm): pocket estimate {med(ep)} (n={len(ep)}), "
                  f"in-hand at pre {med(hand)}, true nut-pocket at pre {med(pre_t)}, final seated {med(fin)} "
                  f"(n={len(fin)})")


if __name__ == "__main__":
    main()
