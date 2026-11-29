"""Per-task (or per-kit) mean points / Q / steps of several result files. Eval tooling, not for a PR.
    python tools/rel_cmp.py base.json var.json ...        (the first file is the base; paired on (task, seed, profile))"""
import json, sys, collections
import numpy as np


def load(p):
    t = open(p).read()
    if p.endswith(".jsonl"):
        return [json.loads(x) for x in t.splitlines() if x.strip()]
    d = json.loads(t)
    return d["episodes"] if isinstance(d, dict) and "episodes" in d else d


def key(r):
    return (r["task"], r["seed"], r.get("profile_played") or r.get("profile") or "")


def main():
    files = sys.argv[1:]
    rows = [{key(r): r for r in load(f)} for f in files]
    common = set(rows[0])
    for R in rows[1:]:
        common &= set(R)
    print(f"{len(common)} common episodes")
    by = collections.defaultdict(list)
    for k in common:
        by[k[0].split('_')[0] + '_' + '_'.join(k[0].split('_')[2:4]) if k[0].startswith('p') else k[0]].append(k)
    print(f"{'task':34s} {'n':>3s} | " + " | ".join(f"{f.split('/')[-1][:12]:>12s} pts   Q  steps ok" for f in files))
    tot = [[] for _ in files]
    for t, ks in sorted(by.items()):
        out = []
        for i, R in enumerate(rows):
            pts = np.mean([R[k]["points"] for k in ks]); q = np.mean([R[k].get("quality") or 0 for k in ks if R[k]["success"]] or [0])
            st = np.mean([R[k]["steps"] for k in ks]); ok = np.mean([R[k]["success"] for k in ks])
            out.append(f"{'':12s}{pts:6.1f} {q:.2f} {st:5.0f} {ok:.2f}")
            tot[i] += [R[k]["points"] for k in ks]
        print(f"{t:34s} {len(ks):3d} | " + " | ".join(out))
    print("ALL mean pts:", [round(float(np.mean(x)), 2) for x in tot])
    for i in range(1, len(files)):
        d = np.array([rows[i][k]["points"] - rows[0][k]["points"] for k in sorted(common)])
        print(f"{files[i]}: delta pts mean {d.mean():+.2f}  se {d.std(ddof=1) / np.sqrt(len(d)):.2f}")


main()
