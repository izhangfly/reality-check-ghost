"""Factor x form table for tools/evfactor_ab.py output: each eval-profile factor alone vs the public arm, paired on
(task, seed). Usage: python tools/evfactor_report.py r1.json [--fails out.json]"""
import json
import random
import re
import sys
from collections import defaultdict


def form(task):
    if task == "bolt_and_nut_to_fixture":
        return "pub_b&n"
    if task == "bolt_to_tray":
        return "pub_tray"
    t = re.sub(r"^[a-z0-9]+_\d+_", "", task)
    for k in ("tray_bolt", "tray_nut", "tray_washer", "bore_bolt", "hex_nut", "over_washer", "through_bolt",
              "onbolt_washer", "stand_bolt", "sort", "size", "multi2o", "multi3o", "multi2", "multi3"):
        if t.startswith(k):
            return k
    return t


def ci(x, n=2000):
    if not x:
        return (0, 0, 0)
    m = sum(x) / len(x)
    r = random.Random(0)
    bs = sorted(sum(r.choice(x) for _ in x) / len(x) for _ in range(n))
    return m, bs[int(0.05 * n)], bs[int(0.95 * n)]


def main():
    rows = json.load(open(sys.argv[1]))["episodes"]
    by = defaultdict(dict)
    for r in rows:
        key = (r["task"], int(r["seed"]), (r.get("rep") or 0))
        by[key][r["factor"]] = r
    facs = sorted({r["factor"] for r in rows} - {"public"}, key=lambda f: ["fxy", "fxy_edge", "fyaw", "fyaw_edge",
                  "campos", "camrot", "clutter", "light", "gate", "v4prof", "allb"].index(f) if f in
                  ["fxy", "fxy_edge", "fyaw", "fyaw_edge", "campos", "camrot", "clutter", "light", "gate", "v4prof",
                   "allb"] else 99)
    forms = sorted({form(k[0]) for k in by})
    pub = [v["public"] for v in by.values() if "public" in v]
    print(f"pairs {len(by)}; public: success {sum(r['success'] for r in pub)}/{len(pub)}, mean "
          f"{sum(r['points'] for r in pub) / max(1, len(pub)):.1f}, stops {sum(bool(r.get('protective_stop')) for r in pub)}, "
          f"errors {sum(bool(r.get('error')) for r in pub)}, guard fires {sum(bool((r.get('guard_fires') or {}).get('any')) for r in pub)}")
    print("\nfactor | n | succ pub->fac | fail-only / rescued | delta pts/rep [90% CI] | stops | worst forms (delta, fail-only)")
    fails = []
    for f in facs:
        d, fo, rs, n, sp, sf, st = [], 0, 0, 0, 0, 0, 0
        perform = defaultdict(list)
        pfo = defaultdict(int)
        for k, v in by.items():
            if "public" not in v or f not in v:
                continue
            a, b = v["public"], v[f]
            if a.get("error") or b.get("error"):
                continue
            n += 1
            x = b["points"] - a["points"]
            d.append(x)
            perform[form(k[0])].append(x)
            sp += a["success"]
            sf += b["success"]
            st += bool(b.get("protective_stop"))
            if a["success"] and not b["success"]:
                fo += 1
                pfo[form(k[0])] += 1
                fails.append({"factor": f, "task": k[0], "seed": k[1], "pub_pts": a["points"], "fac_pts": b["points"],
                              "end": b.get("end_reason"), "steps": b.get("steps"), "scene": b.get("scene"),
                              "pub_steps": a.get("steps")})
            elif b["success"] and not a["success"]:
                rs += 1
        m, lo, hi = ci(d)
        worst = sorted(perform, key=lambda q: sum(perform[q]) / len(perform[q]))[:3]
        ws = ", ".join(f"{q} {sum(perform[q]) / len(perform[q]):+.1f} ({pfo[q]})" for q in worst)
        print(f"{f} | {n} | {sp}->{sf} | {fo} / {rs} | {m:+.2f} [{lo:+.2f}, {hi:+.2f}] | {st} | {ws}")
    print("\nform x factor: delta pts/rep (fail-only count)")
    print("form | n | pub mean | " + " | ".join(facs))
    for q in forms:
        ks = [k for k in by if form(k[0]) == q and "public" in by[k]]
        cells = []
        for f in facs:
            xs = [by[k][f]["points"] - by[k]["public"]["points"] for k in ks if f in by[k]]
            nfo = sum(1 for k in ks if f in by[k] and by[k]["public"]["success"] and not by[k][f]["success"])
            cells.append(f"{sum(xs) / max(1, len(xs)):+.1f} ({nfo})")
        pm = sum(by[k]["public"]["points"] for k in ks) / max(1, len(ks))
        print(f"{q} | {len(ks)} | {pm:.1f} | " + " | ".join(cells))
    if "--fails" in sys.argv:
        json.dump(fails, open(sys.argv[sys.argv.index("--fails") + 1], "w"), indent=1, default=str)
        print(f"\n{len(fails)} fail-only episodes written")


if __name__ == "__main__":
    main()
