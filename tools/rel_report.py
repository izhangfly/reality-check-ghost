"""Paired report of the release-precision A/B (eval tooling, not for a PR).
   python tools/rel_report.py rows.jsonl [arm ...]    base = arm 'base'; pairs on (task, seed); 90% CI by bootstrap."""
import collections, json, sys
import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
rows = [r for r in rows if not r.get("error")]
arms = sys.argv[2:] or sorted({r["arm"] for r in rows} - {"base"})
R = collections.defaultdict(dict)
for r in rows:
    R[r["arm"]][(r["task"], r["seed"])] = r

def setof(t):
    if t == "bolt_and_nut_to_fixture": return "bn"
    if t == "bolt_to_tray": return "tray_public"
    if "_over_washer_" in t or t.startswith("cov_washer_over_bore"): return "washer_over_bore"
    if t == "cov_bolt_through_washer" or ("m30" in t and ("bore_bolt" in t or "through_bolt" in t or t.startswith("cov_bolt_m30"))): return "bolt_m30"
    if "onbolt_washer" in t or "washer_on_bolt" in t: return "washer_on_bolt"
    if "hex_nut" in t or "_pocket" in t: return "nut_pocket"
    if "tray" in t: return "tray_standin"
    return "other"
# share of each set among the sweep's stand-in reps (PS_SWEEP_28NOV: 2,488 stand-in reps): washer-over-bore 192, M30 bolt 112
SHARE = {"washer_over_bore": 192 / 2488, "bolt_m30": 112 / 2488, "nut_pocket": 336 / 2488, "tray_standin": 1000 / 2488,
         "washer_on_bolt": 152 / 2488}
rng = np.random.default_rng(0)
def boot(d, n=4000):
    d = np.asarray(d, float)
    m = rng.choice(d, (n, len(d))).mean(1)
    return d.mean(), np.percentile(m, 5), np.percentile(m, 95)
for a in arms:
    keys = sorted(set(R["base"]) & set(R[a]))
    by = collections.defaultdict(list)
    for k in keys: by[setof(k[0])].append(k)
    print(f"\n=== arm {a} vs base: {len(keys)} pairs; protective stops base {sum(1 for k in keys if R['base'][k].get('protective_stop'))} arm {sum(1 for k in keys if R[a][k].get('protective_stop'))}")
    print(f"{'set':18s} {'n':>4s} | {'dpts':>6s} [90% CI]       | ok base/arm | Q base/arm (both ok) | steps base/arm  dsteps")
    tot = {}
    for s, ks in sorted(by.items()):
        d = [R[a][k]["points"] - R["base"][k]["points"] for k in ks]
        m, lo, hi = boot(d)
        both = [k for k in ks if R[a][k]["success"] and R["base"][k]["success"]]
        qb = np.mean([R["base"][k]["quality"] or 0 for k in both]) if both else float("nan")
        qa = np.mean([R[a][k]["quality"] or 0 for k in both]) if both else float("nan")
        sb = np.mean([R["base"][k]["steps"] for k in both]) if both else float("nan")
        sa = np.mean([R[a][k]["steps"] for k in both]) if both else float("nan")
        okb = np.mean([R["base"][k]["success"] for k in ks]); oka = np.mean([R[a][k]["success"] for k in ks])
        print(f"{s:18s} {len(ks):4d} | {m:+6.2f} [{lo:+6.2f},{hi:+6.2f}] | {okb:.2f}/{oka:.2f}    | {qb:.3f}/{qa:.3f}          | {sb:5.0f}/{sa:5.0f} {sa - sb:+5.1f}")
        tot[s] = (m, d)
    # contest-total delta: 0.75 x sum(share x set delta) + 0.125 bn + 0.125 public tray; set delta resampled
    def total(draw):
        t = 0.0
        for s, (m, d) in tot.items():
            dd = np.asarray(d)
            v = dd[draw(len(dd))].mean() if draw else dd.mean()
            if s == "bn": t += 0.125 * v
            elif s == "tray_public": t += 0.125 * v
            elif s in SHARE: t += 0.75 * SHARE[s] * v
        return t
    pt = total(None)
    bs = [total(lambda n: rng.integers(0, n, n)) for _ in range(3000)]
    print(f"CONTEST-TOTAL delta (stand-in set shares from the sweep, b&n 0.125, tray 0.125): {pt:+.3f}  90% CI [{np.percentile(bs, 5):+.3f}, {np.percentile(bs, 95):+.3f}]")
