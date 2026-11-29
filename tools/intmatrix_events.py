"""Per-arm event / flip / steps summary for an intmatrix run (issue #58): python tools/intmatrix_events.py RUNS BASE ARM..."""
import collections
import glob
import json
import sys

IM = "/home/deploy/team/intmatrix"


def rows(run, arm):
    out = {}
    for f in glob.glob(f"{IM}/{run}/{arm}.jsonl*"):
        for line in open(f):
            r = json.loads(line)
            out[(r["task"], int(r["seed"]))] = r
    return out


def main():
    run, base, arms = sys.argv[1], sys.argv[2], sys.argv[3:]
    d = {a: rows(run, a) for a in [base] + arms}
    common = sorted(set.intersection(*(set(v) for v in d.values())))
    print(f"paired reps: {len(common)}")
    for a in [base] + arms:
        rr = [d[a][k] for k in common]
        ok = [r for r in rr if r.get("success")]
        ev = collections.Counter()
        for r in rr:
            ev.update(r.get("ev_counts") or {})
        stops = collections.Counter((r.get("protective_stop") or {}).get("limit") for r in rr if r.get("protective_stop"))
        pf = [float(r.get("peak_flange_mps") or 0) for r in rr]
        line = (f"{a}: success {len(ok)}/{len(rr)}, mean steps on successes {sum(r['steps'] for r in ok) / max(len(ok), 1):.0f}, "
                f"step_limit {sum(r.get('end_reason') == 'step_limit' for r in rr)}, stops {dict(stops) or 0}, "
                f"errors {sum(1 for r in rr if r.get('error') or r.get('policy_errors'))}, "
                f"peak flange max {max(pf) if pf else 0:.3f} m/s (reps > 0.55: {sum(p > 0.55 for p in pf)}), "
                f"events {dict(ev)}, wrong-size moved {sum(1 for r in rr if r.get('wrong_size_moved'))}, "
                f"kit mismatch eps {sum(1 for r in rr if r.get('kit_mismatch'))}")
        def _wrong_appr(r):
            gp = set((r.get("goal_kits") or {}).keys())
            return [x for x in (r.get("kit_checks") or []) if gp and x.get("true_part") not in gp and x.get("xy_mm", 99) < 20]
        wa = [r for r in rr if _wrong_appr(r)]
        line += (f"\n   wrong-part APPROACHES (grasp phase aimed within 2 cm of a non-goal part): {len(wa)} reps / "
                 f"{sum(len(_wrong_appr(r)) for r in rr)} events; wrong-part PLACEMENTS (non-goal same-shape part moved > 3 cm): "
                 f"{sum(1 for r in rr if r.get('wrong_size_moved'))} reps")
        wt = [r for r in rr if "tray_washer" in r["task"] or "washer_tray" in r["task"] or r["task"].startswith(("s6_09", "s6_10", "s6_11", "s6_12"))]
        st = [r for r in wt if r.get("end_reason") == "step_limit" and not r.get("wrong_size_moved")]
        dv = [r for r in wt if r.get("wrong_size_moved")]
        line += (f"\n   washer-tray cells n={len(wt)}: 1200-step stalls WITHOUT a violation {len(st)} "
                 f"{[(r['task'], r['seed']) for r in st][:4]}, decoy/wrong-size moved {len(dv)}")
        if a != base:
            up = [k for k in common if d[a][k].get("success") and not d[base][k].get("success")]
            dn = [k for k in common if not d[a][k].get("success") and d[base][k].get("success")]
            both = [k for k in common if d[a][k].get("success") and d[base][k].get("success")]
            ds = sum(d[a][k]["steps"] - d[base][k]["steps"] for k in both) / max(len(both), 1)
            line += f"\n   vs {base}: flips +{len(up)} {up[:4]} / -{len(dn)} {dn[:4]}; steps on reps both succeed {ds:+.0f}"
        print(line)


if __name__ == "__main__":
    main()
