"""Tabulate tools/abn_replay_modal.py results (ABN_DIR = folder holding taskpacks/): points per arm, zero-rep mechanism tally,
usage: python analyze.py OUT_PREFIX [OUT_PREFIX ...]   (reads OUT.json or the partial OUT.json.<slice>.json files)"""
import collections
import glob
import json
import math
import sys
from pathlib import Path

HERE = Path(__import__("os").environ.get("ABN_DIR") or Path(__file__).parent)
TASKS = {}
for p in glob.glob(str(HERE / "taskpacks" / "*.json")):
    d = json.loads(Path(p).read_text())
    if isinstance(d, dict) and "parts" in d:
        kit = {x["id"]: x["part"] for x in d["parts"]}
        TASKS[d["task_id"]] = {"n": len(d.get("goals", [])), "ordered": bool(d.get("ordered")),
                               "goal_kits": sorted(kit.get(g["part"], g["part"]) for g in d.get("goals", []))}


def load(prefixes):
    rows, meta = [], []
    for pre in prefixes:
        files = [pre] if Path(pre).exists() else sorted(glob.glob(pre + ".*.json"))
        for f in files:
            d = json.loads(Path(f).read_text())
            slices = d["slices"] if "slices" in d else {Path(f).name: d}
            for sname, sl in slices.items():
                for arm, a in (sl.get("arms") or {}).items():
                    meta.append({"slice": sname, "arm": arm, "gpu": a.get("gpu"), "errors": a.get("errors"),
                                 "startup": a.get("startup"), "exc": a.get("policy_log_exc", [])[:5],
                                 "tb": (a.get("traceback") or "")[-600:]})
                    for r in a.get("rows") or []:
                        r["slice"], r["arm"] = sname, arm
                        rows.append(r)
    return rows, meta


def mech(r):
    """Every mechanism that applies to a rep (labels), in priority order."""
    pb = r.get("probe") or {}
    ev = pb.get("events") or []
    t = TASKS.get(r["task"], {})
    out = []
    mx = max([x[0] for x in r.get("top_act") or [[0, 0]]])
    if r.get("failure_code") == "policy_timeout" or mx > 10000:
        out.append("f:act>10s/policy_timeout")
    if r.get("failure_code") and r.get("failure_code") != "policy_timeout":
        out.append(f"error:{r['failure_code']}")
    if r.get("end_reason") == "protective_stop":
        out.append("e:protective_stop")
    if r.get("end_reason") == "act_budget_exceeded":
        out.append("act_budget_exceeded")
    if pb.get("lean") or (pb.get("compute") or 0) > 50:
        out.append("c:compute_cap" + (":hold" if (pb.get("compute") or 0) > 50 else ":lean"))
    goals = pb.get("goals")
    if goals is not None and "err" not in pb:
        if not goals:
            out.append("d:planner_empty")
        else:
            parts = pb.get("parts") or {}
            kits = sorted(parts.get(g[0], "?") for g in goals)
            if len(goals) != t.get("n", len(goals)) or (t.get("goal_kits") and kits != t["goal_kits"]):
                out.append("d:planner_wrong(n/kit)")
    if any("goal skipped" in e for e in ev):
        out.append("a:touch_goal_skipped")
    if any("not skipping ahead" in e for e in ev):
        out.append("b:ordered_stuck")
    if any("skill error" in e for e in ev):
        out.append("skill_error")
    if not out:
        out.append("other:" + (r.get("end_reason") or "?"))
    return out


def pct(xs, q):
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s), max(1, math.ceil(q / 100 * len(s)))) - 1]


def ci(xs):
    n = len(xs)
    if n < 2:
        return (float("nan"),) * 2
    m = sum(xs) / n
    sd = (sum((x - m) ** 2 for x in xs) / (n - 1)) ** 0.5
    return m - 1.96 * sd / n ** 0.5, m + 1.96 * sd / n ** 0.5


def main():
    rows, meta = load(sys.argv[1:])
    arms = sorted({r["arm"] for r in rows})
    print(f"rows {len(rows)}; slices {len({m['slice'] for m in meta})}")
    print("GPUs:", collections.Counter(m["gpu"] for m in meta))
    for m in meta:
        if m["errors"] or m["tb"]:
            print("  ERR", m["slice"], m["arm"], m["errors"], m["tb"][-300:])
    # paired on (task, seed) present in all arms
    keyset = None
    for a in arms:
        ks = {(r["task"], r["seed"]) for r in rows if r["arm"] == a}
        keyset = ks if keyset is None else keyset & ks
    print(f"\n== points per arm (paired keys n={len(keyset)}) ==")
    by = {a: {(r["task"], r["seed"]): r for r in rows if r["arm"] == a} for a in arms}
    for a in arms:
        xs = [by[a][k]["score"] or 0.0 for k in sorted(keyset)]
        lo, hi = ci(xs)
        succ = sum(1 for k in keyset if by[a][k].get("success"))
        zero = sum(1 for x in xs if x < 1)
        print(f"  {a:<9} mean {sum(xs) / max(1, len(xs)):6.2f} [{lo:.1f}, {hi:.1f}]  success {succ}/{len(xs)}  zero(<1pt) {zero}")
    for a in arms:
        for b in arms:
            if a < b:
                d = [(by[b][k]["score"] or 0) - (by[a][k]["score"] or 0) for k in sorted(keyset)]
                lo, hi = ci(d)
                print(f"  paired {b} - {a}: {sum(d) / max(1, len(d)):+.2f} [{lo:+.1f}, {hi:+.1f}] "
                      f"(better {sum(x > 1 for x in d)}, worse {sum(x < -1 for x in d)})")
    groups = {"small/washer": lambda t: any(k in " ".join(TASKS.get(t, {}).get("goal_kits", [])) for k in ("washer", "m12", "nut_m16")),
              "ordered": lambda t: TASKS.get(t, {}).get("ordered"),
              "2-goal": lambda t: TASKS.get(t, {}).get("n") == 2}
    for g, f in groups.items():
        ks = [k for k in sorted(keyset) if f(k[0])]
        print(f"  [{g} n={len(ks)}] " + "  ".join(f"{a} {sum(by[a][k]['score'] or 0 for k in ks) / max(1, len(ks)):.1f}" for a in arms))
    print("\n== zero reps (< 1 pt) by mechanism (first label | any label) ==")
    for a in arms:
        zs = [by[a][k] for k in sorted(keyset) if (by[a][k]["score"] or 0) < 1]
        first = collections.Counter(mech(r)[0] for r in zs)
        anyl = collections.Counter(l for r in zs for l in mech(r))
        print(f"  {a} ({len(zs)} zero reps) first: {dict(first.most_common())}")
        print(f"  {a}                  any:   {dict(anyl.most_common())}")
    print("\n== end classes ==")
    for a in arms:
        rs = [r for r in rows if r["arm"] == a]
        print(f"  {a}: end_reason {dict(collections.Counter(r.get('end_reason') for r in rs))} "
              f"failure_code {dict(collections.Counter(r.get('failure_code') for r in rs))} "
              f"stops {dict(collections.Counter((r.get('protective_stop') or {}).get('limit') for r in rs if r.get('protective_stop')))}")
    print("\n== /act per rep (runner-measured) ==")
    for a in arms:
        rs = [r for r in rows if r["arm"] == a]
        tot = [(r.get("act") or {}).get("total_s") or 0 for r in rs]
        mx = [(r.get("act") or {}).get("max_ms") or 0 for r in rs]
        print(f"  {a}: total_s p50 {pct(tot, 50)} p95 {pct(tot, 95)} max {max(tot or [0])} | max single /act ms "
              f"p50 {pct(mx, 50)} p95 {pct(mx, 95)} max {max(mx or [0])} | reps max>1s {sum(m > 1000 for m in mx)}, "
              f">3s {sum(m > 3000 for m in mx)}, >5s {sum(m > 5000 for m in mx)}, >10s {sum(m > 10000 for m in mx)} (n={len(rs)})")
    print("\n== slow calls (probe, policy-side) ==")
    ph = collections.Counter()
    phn = collections.Counter()
    stk = collections.Counter()
    for r in rows:
        for c in (r.get("probe") or {}).get("slow") or []:
            if c["s"] < 1.0:
                continue
            top = max(((k, v) for k, v in c["ph"].items() if not k.endswith("#n") and k not in ("est_update",)),
                      key=lambda kv: kv[1], default=("?", 0))
            ph[top[0]] += 1
            phn[f"step0" if c["step"] == 0 else "later"] += 1
            for s, n in c.get("stacks", [])[:1]:
                stk[s.split(" || ")[0].split(" < ")[0]] += 1
    print("  calls > 1 s by dominant phase:", dict(ph.most_common()))
    print("  calls > 1 s at step 0 vs later:", dict(phn))
    print("  top innermost repo frames:", stk.most_common(12))
    worst = sorted(rows, key=lambda r: -((r.get("act") or {}).get("max_ms") or 0))[:12]
    for r in worst:
        pb = r.get("probe") or {}
        print(f"  {r['arm']:<8} {r['task'][:24]:<24} {r['seed']} {r['profile']:<6} max {(r.get('act') or {}).get('max_ms')} ms "
              f"@{pb.get('max_step')} gpu {str(r.get('gpu'))[:22]} phases {pb.get('max_phases')} stack {(pb.get('max_stacks') or [[None]])[0][0]}")


if __name__ == "__main__":
    main()
