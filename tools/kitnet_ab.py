"""Paired KitNet A/B report: flag off vs on on the same (task, seed, profile) jobs of the camera path.

    python tools/kitnet_ab.py OFF.jsonl ON.jsonl

Prints the paired points difference (mean, 95 % CI by t / normal approximation), success counts, and the re-look
size decisions of each arm judged against the truth: a resize (or KitNet swap) is 'fixed' when the part's true kit
equals the new size and differed from the old one, 'broke' when the old size was right. Parts are matched to the
true parts at reset by position (resizes happen at the first hover, before the part is moved).
"""
from __future__ import annotations

import collections
import json
import math
import sys


def load(p):
    rows = {}
    for line in open(p):
        r = json.loads(line)
        rows[(r["task"], int(r["seed"]), r.get("profile", "public"))] = r
    return rows


def ci95(d):
    n = len(d)
    m = sum(d) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / max(n - 1, 1))
    h = 1.96 * sd / math.sqrt(n)
    return m, m - h, m + h


def truth_kit(r, xy, shape):
    best, bd = None, 0.05
    for t in r.get("truth_start") or []:
        if t["kit"].split("_")[0] != shape:
            continue
        d = math.hypot(t["xy"][0] - xy[0], t["xy"][1] - xy[1])
        if d < bd:
            best, bd = t["kit"], d
    return best


def resize_verdicts(r):
    out = collections.Counter()
    log = r.get("kitnet_log") or []
    last_xy = {}
    for e in log:
        if e.get("kind") == "kitnet" and e.get("xy"):
            last_xy[e["part"]] = e["xy"]
        if e.get("kind") == "resized" and e.get("xy"):
            tk = truth_kit(r, e["xy"], e["from"].split("_")[0])
            out["resize_" + ("fixed" if tk == e["to"] else "broke" if tk == e["from"] else "other")] += 1
        if e.get("kind") == "kit_swap":
            xy = last_xy.get(e["part"])
            shape = e["to"].split("_")[0]
            tk = truth_kit(r, xy, shape) if xy else None
            tw = truth_kit(r, e["xy_with"], shape) if e.get("xy_with") else None
            ok = tk == e["to"]
            out["swap_" + ("fixed" if ok and tw != e["to"] else "broke" if not ok else "half")] += 1
    return out


def main(off_p, on_p):
    off, on = load(off_p), load(on_p)
    keys = sorted(set(off) & set(on))
    print(f"paired jobs: {len(keys)} (off {len(off)}, on {len(on)})")
    for lab, rows in (("off", off), ("on", on)):
        pts = [float(rows[k].get("points") or 0) for k in keys]
        suc = sum(bool(rows[k].get("success")) for k in keys)
        ver = sum((resize_verdicts(rows[k]) for k in keys), collections.Counter())
        ev = sum(sum("re-bound" in x for x in rows[k].get("events_all") or []) for k in keys)
        rv = sum(sum("size revised" in x for x in rows[k].get("events_all") or []) for k in keys)
        er = collections.Counter(rows[k].get("end_reason") for k in keys)
        print(f"  {lab}: mean {sum(pts) / len(pts):6.2f} pts, success {suc}/{len(keys)}, resizes {dict(ver)}, "
              f"teacher re-binds {ev}, teacher size revisions {rv}, end {dict(er)}")
    d = [float(on[k].get("points") or 0) - float(off[k].get("points") or 0) for k in keys]
    m, lo, hi = ci95(d)
    print(f"  paired on-off: {m:+.2f} pts [95% CI {lo:+.2f}, {hi:+.2f}], wins {sum(x > 1 for x in d)}, "
          f"losses {sum(x < -1 for x in d)}, n={len(d)}")
    for prof in ("public", "eval"):
        dd = [x for x, k in zip(d, keys) if k[2] == prof]
        if len(dd) > 2:
            m, lo, hi = ci95(dd)
            print(f"  profile {prof}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}] n={len(dd)}")
    by = collections.defaultdict(list)
    for x, k in zip(d, keys):
        by[k[0]].append(x)
    moved = {t: round(sum(v) / len(v), 1) for t, v in by.items() if any(abs(x) > 1 for x in v)}
    print("  tasks with any |diff| > 1 pt (mean on-off):", dict(sorted(moved.items(), key=lambda kv: kv[1])))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
