"""Paired A/B report for tools/evfactor_ab.py rows: arm X vs X_w2 (same task, seed, profile, container).
Contest total = (tray + b&n + 6 x hidden-proxy)/8, hidden-proxy = hl1 + jl1 pairs (3 public : 1 eval-like).
Usage: python tools/evfactor_ab_report.py r3.json [suffix _w2]"""
import json
import random
import sys
from collections import defaultdict


def boot(strata, fn, n=2000):
    r = random.Random(0)
    vals = []
    for _ in range(n):
        vals.append(fn({k: [r.choice(v) for _ in v] if v else [] for k, v in strata.items()}))
    vals.sort()
    return vals[int(0.05 * n)], vals[int(0.95 * n)]


def mean(x):
    return sum(x) / len(x) if x else 0.0


def main():
    rows = json.load(open(sys.argv[1]))["episodes"]
    suf = sys.argv[2] if len(sys.argv) > 2 else "_w2"
    by = defaultdict(dict)
    for r in rows:
        by[(r["task"], int(r["seed"]))][r["factor"]] = r
    pairs = defaultdict(list)          # (set, base profile) -> [(A, B)]
    for (t, s), v in by.items():
        for f, a in v.items():
            if f.endswith(suf) or f + suf not in v:
                continue
            pairs[(a.get("set", "?"), f)].append((a, v[f + suf]))
    print(f"pairs per cell (A = base, B = {suf}): delta pts/rep [90% CI], success A->B, fail-only B / rescued B")
    allrows = []
    for k in sorted(pairs):
        P = pairs[k]
        d = [b["points"] - a["points"] for a, b in P]
        lo, hi = boot({"x": d}, lambda s: mean(s["x"]))
        sa, sb = sum(a["success"] for a, _ in P), sum(b["success"] for _, b in P)
        fo = sum(1 for a, b in P if a["success"] and not b["success"])
        rs = sum(1 for a, b in P if b["success"] and not a["success"])
        print(f"{k[0]:8s} {k[1]:8s} n={len(P):3d}  A {mean([a['points'] for a, _ in P]):6.1f}  B {mean([b['points'] for _, b in P]):6.1f}"
              f"  delta {mean(d):+6.2f} [{lo:+.2f}, {hi:+.2f}]  succ {sa}->{sb}  {fo}/{rs}")
        allrows += P
    stops = sum(bool(b.get("protective_stop")) for _, b in allrows), sum(bool(a.get("protective_stop")) for a, _ in allrows)
    errs = sum(bool(b.get("error")) for _, b in allrows), sum(bool(a.get("error")) for a, _ in allrows)
    gf = sum(bool((x.get("guard_fires") or {}).get("any")) for p in allrows for x in p)
    actA = max(a.get("act_ms_max") or 0 for a, _ in allrows)
    actB = max(b.get("act_ms_max") or 0 for _, b in allrows)
    print(f"stops B/A {stops}, errors B/A {errs}, guard fires {gf}, max single /act ms A {actA:.0f} B {actB:.0f}")

    def d_of(sets):
        return [b["points"] - a["points"] for k, P in pairs.items() if k[0] in sets for a, b in P]
    strata = {"tray": d_of({"tray"}), "bn": d_of({"bn"}), "hid": d_of({"hl1", "jl1"})}
    fn = lambda s: (mean(s["tray"]) + mean(s["bn"]) + 6 * mean(s["hid"])) / 8   # noqa: E731
    lo, hi = boot(strata, fn)
    print(f"CONTEST-TOTAL delta (tray + b&n + 6 x hl1/jl1)/8 = {fn(strata):+.2f} [90% CI {lo:+.2f}, {hi:+.2f}]  "
          f"(tray n={len(strata['tray'])} {mean(strata['tray']):+.2f}, b&n n={len(strata['bn'])} {mean(strata['bn']):+.2f}, "
          f"hl1+jl1 n={len(strata['hid'])} {mean(strata['hid']):+.2f})")
    ev = d_of({"standin"})
    print(f"stand-in cells pooled n={len(ev)} {mean(ev):+.2f}")


if __name__ == "__main__":
    main()
