"""Judged replica from paired public/eval rows (tools/evfactor_ab.py): each (task, seed) item has a public and an
eval-like episode on the same seed; a judged task = 3 public + 1 eval-like reps, so its expectation is
0.75 * public + 0.25 * eval. Aggregates only. Usage: python tools/evfactor_replica.py rows.json"""
import json
import random
import sys
from collections import defaultdict

JUDGED = {"tray": 109.75, "bn": 81.44, "hidden": 77.82}      # sub11n judged aggregates (tray, b&n, hidden mean)


def ngoals(task, pack, cache={}):
    import glob
    import os
    key = (task, pack)
    if key not in cache:
        cache[key] = None
        for f in glob.glob(os.path.join(pack, "*.json")):
            try:
                d = json.load(open(f))
            except Exception:  # noqa: BLE001
                continue
            if d.get("task_id") == task:
                cache[key] = (len(d.get("goals", [])), bool(d.get("ordered")), d.get("description", ""))
                break
    return cache[key]


def main():
    rows = json.load(open(sys.argv[1]))["episodes"]
    eval_arm = sys.argv[2] if len(sys.argv) > 2 else "gate"
    by = defaultdict(dict)
    for r in rows:
        by[(r["task"], int(r["seed"]), r.get("pack_dir", ""))][r["factor"]] = r
    items = [(k, v) for k, v in by.items() if "public" in v and eval_arm in v]
    groups = defaultdict(list)
    for (t, s, p), v in items:
        st = v["public"].get("set", "?")
        g = "tray" if st == "tray" else "bn" if st == "bn" else "standin"
        meta = ngoals(t, p) if g == "standin" else None
        groups[g].append((v["public"]["points"], v[eval_arm]["points"], st, meta))

    def rep(L, share):
        return sum((1 - share) * a + share * b for a, b, _, _ in L) / max(1, len(L))

    def ci(L, share, n=2000):
        r = random.Random(0)
        bs = sorted(rep([r.choice(L) for _ in L], share) for _ in range(n))
        return bs[int(0.05 * n)], bs[int(0.95 * n)]
    print(f"eval-like arm = {eval_arm}; judged sub11n: tray {JUDGED['tray']}, b&n {JUDGED['bn']}, hidden mean {JUDGED['hidden']}")
    for g, tgt in (("tray", "tray"), ("bn", "bn"), ("standin", "hidden")):
        L = groups[g]
        for share in (0.0, 0.25, 0.5, 1.0):
            lo, hi = ci(L, share)
            print(f"  {g:8s} n={len(L):3d} eval share {share:.2f}: {rep(L, share):6.1f} [{lo:.1f}, {hi:.1f}]  vs judged {JUDGED[tgt]:.1f} "
                  f"({rep(L, share) - JUDGED[tgt]:+.1f})")
    S = groups["standin"]
    print("stand-in subsets at the judged 1/4 eval share:")
    subs = {
        "v4 pack": [x for x in S if x[2] == "v4"],
        "random-sweep batches": [x for x in S if x[2] == "sweep"],
        "1 goal": [x for x in S if x[3] and x[3][0] == 1],
        "2 goals": [x for x in S if x[3] and x[3][0] == 2],
        "2 goals ordered": [x for x in S if x[3] and x[3][0] == 2 and x[3][1]],
        "washer forms": [x for x in S if x[3] and "washer" in x[3][2]],
        "bolt forms": [x for x in S if x[3] and "bolt" in x[3][2]],
    }
    for name, L in subs.items():
        if L:
            print(f"  {name:22s} n={len(L):3d} {rep(L, 0.25):6.1f}  (public only {rep(L, 0.0):.1f}, eval only {rep(L, 1.0):.1f})")


if __name__ == "__main__":
    main()
