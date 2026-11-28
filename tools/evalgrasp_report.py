"""Census / A/B report for tools/evalgrasp_modal.py rows.

    python tools/evalgrasp_report.py census RUN_DIR [ARM ...]      # per-rep cause of every non-perfect rep
    python tools/evalgrasp_report.py ab RUN_DIR BASE FIX [--slices]  # paired deltas with 90% bootstrap CIs

Causes (first that applies, per failed goal; from the teacher events and the census truth snapshots):
  touch_onedge   touch reject of a nut whose true pose at that close was on edge (|up| < 0.5)
  touch_reject   other touch reject ("touch reads X, not Y: put back")
  phantom_regrasp a close aimed > 60 mm from the nearest true part of its kit (seated-part phantom, #111)
  miss_neighbour grasp missed with another part within 8 mm of the target at the close
  miss_estimate  grasp missed with the estimate > 10 mm off
  miss_other     grasp missed, estimate within 10 mm and no close neighbour
  wrong_part     the robot touched a part other than the true target at the lift
  dropped        dropped on lift / during the carry
  place_stall    stalled on the pocket / bore / shank and let go
  not_attempted  the goal part was never aimed at (perception miss / planner / ran out of time first)
  imprecise      the part reached the seat area (< 15 mm) but the goal is not met
  stop / exception
"""
from __future__ import annotations

import json
import random
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path


def load(run: Path, arm: str) -> list[dict]:
    rows = []
    for p in sorted(run.glob(f"{arm}.jsonl*")):     # shards: ARM.jsonl.0of2, ...
        rows += [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    seen = {}
    for r in rows:                               # last row per job wins (re-runs)
        seen[(r["task"], int(r["seed"]), r["profile"])] = r
    return list(seen.values())


def _closes(r: dict) -> list[dict]:
    return [s for s in r.get("snaps") or [] if s.get("ph", "").startswith("close:")]


def causes(r: dict) -> list[str]:
    if r.get("end_reason") == "exception" or r.get("error"):
        return ["exception"]
    if r.get("end_reason") == "protective_stop":
        return ["stop"]
    ev = r.get("events") or []
    txt = "\n".join(ev)
    out = []
    unmet = [g for g in r.get("goals") or [] if not g["met"]]
    snaps = r.get("snaps") or []
    for m in re.finditer(r"^(\d+): (\S+) touch reads (\S+) \(([\d.]+) mm\), not (\S+): put back", txt, re.M):
        step, name = int(m.group(1)), m.group(2)
        cl = [s for s in snaps if s.get("ph") == f"close:{name}" and s["st"] <= step]
        if cl and cl[-1].get("tup") is not None and abs(cl[-1]["tup"]) < 0.5 and m.group(5).startswith("nut"):
            out.append("touch_onedge")
        else:
            out.append("touch_reject")
    if any(s.get("err_mm", 0) > 60 for s in _closes(r)):
        out.append("phantom_regrasp")
    for m in re.finditer(r"^(\d+): (\S+) grasp missed", txt, re.M):
        step, name = int(m.group(1)), m.group(2)
        cl = [s for s in snaps if s.get("ph") == f"close:{name}" and s["st"] <= step]
        s = cl[-1] if cl else {}
        nb = min((x[2] for x in s.get("nb") or []), default=99)
        if s.get("err_mm", 0) > 60:
            continue
        out.append("miss_neighbour" if nb < 8 else ("miss_estimate" if s.get("err_mm", 0) > 10 else "miss_other"))
    for s in snaps:
        if s.get("ph", "").startswith("lift:") and s.get("touch"):
            prev = [c for c in _closes(r) if c["st"] <= s["st"]]
            if prev and prev[-1].get("true") and prev[-1]["true"] not in s["touch"]:
                out.append("wrong_part")
    if "dropped" in txt:
        out.append("dropped")
    if re.search(r"out of steps: let go on the (pocket|bore|shank)", txt):
        out.append("place_stall")
    if "carry path blocked" in txt:
        out.append("carry_blocked")
    for g in unmet:
        aimed = any(s.get("true") == g["part"] for s in _closes(r))
        if not aimed:
            out.append("not_attempted")
        elif g["distance"] < 0.015:
            out.append("imprecise")
    return out or ["other"]


def primary(r: dict) -> str:
    order = ["exception", "stop", "touch_onedge", "touch_reject", "wrong_part", "phantom_regrasp", "miss_neighbour",
             "miss_estimate", "miss_other", "dropped", "place_stall", "carry_blocked", "imprecise", "not_attempted",
             "other"]
    cs = causes(r)
    return min(cs, key=lambda c: order.index(c) if c in order else 99)


def census(run: Path, arms: list[str]) -> None:
    for arm in arms:
        rows = load(run, arm)
        if not rows:
            continue
        print(f"\n== {arm}: {len(rows)} reps, mean {st.mean(r['points'] for r in rows):.1f}, "
              f"success {sum(r['success'] for r in rows)}/{len(rows)}")
        groups = defaultdict(list)
        for r in rows:
            g = r["task"] if r["task"].startswith("bolt_") else "v4" if r["task"].startswith("v4_") else "hl1"
            groups[g].append(r)
        for g, rr in sorted(groups.items()):
            ok = [r for r in rr if r["success"]]
            print(f"  {g:26s} n={len(rr):3d} pts {st.mean(r['points'] for r in rr):6.1f} succ {len(ok)}/{len(rr)} "
                  f"steps(succ) {st.mean(r['steps'] for r in ok) if ok else 0:5.0f} "
                  f"Q(succ) {st.mean(float(r.get('quality') or 0) for r in ok) if ok else 0:.2f}")
        fails = [r for r in rows if not r["success"]]
        prim, every = Counter(primary(r) for r in fails), Counter(c for r in fails for c in set(causes(r)))
        lost = defaultdict(float)
        for r in fails:
            lost[primary(r)] += 1
        print(f"  failures {len(fails)}: primary {dict(prim.most_common())}")
        print(f"  any-cause {dict(every.most_common())}")


def _boot(d: list[float], n: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    rng = random.Random(seed)
    m = st.mean(d)
    bs = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(n))
    return m, bs[int(0.05 * n)], bs[int(0.95 * n)]


def ab(run: Path, base: str, fix: str) -> None:
    A = {(r["task"], int(r["seed"]), r["profile"]): r for r in load(run, base)}
    B = {(r["task"], int(r["seed"]), r["profile"]): r for r in load(run, fix)}
    keys = sorted(set(A) & set(B))
    slices = {
        "b&n all": lambda k: k[0] == "bolt_and_nut_to_fixture",
        "b&n public": lambda k: k[0] == "bolt_and_nut_to_fixture" and k[2] == "public",
        "b&n eval": lambda k: k[0] == "bolt_and_nut_to_fixture" and k[2] == "eval",
        "tray all": lambda k: k[0] == "bolt_to_tray",
        "hl1 3:1": lambda k: k[0].startswith("tr"),
        "hl1 eval": lambda k: k[0].startswith("tr") and k[2] == "eval",
        "v4 eval slice": lambda k: k[0].startswith("v4_"),
        "all eval-profile": lambda k: k[2] == "eval",
    }
    print(f"paired {base} -> {fix}: {len(keys)} jobs")
    print("| slice | n | base | fix | fix - base [90% CI] | succ base/fix | Q(succ) base/fix | steps(succ) base/fix | "
          "better/worse |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, f in slices.items():
        ks = [k for k in keys if f(k)]
        if not ks:
            continue
        d = [B[k]["points"] - A[k]["points"] for k in ks]
        m, lo, hi = _boot(d)
        sa = [A[k] for k in ks if A[k]["success"]]
        sb = [B[k] for k in ks if B[k]["success"]]
        q = lambda rr: st.mean(float(r.get("quality") or 0) for r in rr) if rr else 0  # noqa: E731
        s_ = lambda rr: st.mean(r["steps"] for r in rr) if rr else 0  # noqa: E731
        print(f"| {name} | {len(ks)} | {st.mean(A[k]['points'] for k in ks):.1f} | {st.mean(B[k]['points'] for k in ks):.1f} "
              f"| {m:+.1f} [{lo:+.1f}, {hi:+.1f}] | {len(sa)}/{len(sb)} | {q(sa):.2f}/{q(sb):.2f} | {s_(sa):.0f}/{s_(sb):.0f} "
              f"| {sum(x > 1 for x in d)}/{sum(x < -1 for x in d)} |")
    # contest total: (tray + b&n + 6 x hl1)/8, paired by bootstrap over each slice
    rng = random.Random(1)
    parts = {"tray": [k for k in keys if k[0] == "bolt_to_tray"], "bn": [k for k in keys if k[0] == "bolt_and_nut_to_fixture"],
             "hl1": [k for k in keys if k[0].startswith("tr")]}
    if all(parts.values()):
        def tot(ks_by, src):
            return (st.mean(src[k]["points"] for k in ks_by["tray"]) + st.mean(src[k]["points"] for k in ks_by["bn"])
                    + 6 * st.mean(src[k]["points"] for k in ks_by["hl1"])) / 8
        dm = tot(parts, B) - tot(parts, A)
        bs = []
        for _ in range(4000):
            s = {p: rng.choices(v, k=len(v)) for p, v in parts.items()}
            bs.append(tot(s, B) - tot(s, A))
        bs.sort()
        print(f"\ncontest total (tray + b&n + 6 x hl1)/8: base {tot(parts, A):.2f} fix {tot(parts, B):.2f} "
              f"delta {dm:+.2f} [{bs[200]:+.2f}, {bs[3800]:+.2f}]")
    stops = [sum(1 for k in keys if S[k].get("end_reason") == "protective_stop") for S in (A, B)]
    exc = [sum(1 for k in keys if S[k].get("end_reason") == "exception") for S in (A, B)]
    print(f"stops base/fix {stops}, exceptions {exc}")


if __name__ == "__main__":
    cmd, run = sys.argv[1], Path(sys.argv[2])
    if cmd == "census":
        census(run, sys.argv[3:] or sorted(p.stem for p in run.glob("*.jsonl")))
    elif cmd == "ab":
        ab(run, sys.argv[3], sys.argv[4])
    elif cmd == "reps":            # one line per non-perfect rep
        for arm in sys.argv[3:]:
            for r in sorted(load(run, arm), key=lambda r: (r["task"], r["seed"])):
                if r["success"] and float(r.get("quality") or 0) >= 0.9:
                    continue
                ev = [e for e in r.get("events") or [] if re.search(
                    "miss|touch|drop|stall|suspect|skip|blocked|placed|on edge|laid|round", e)]
                print(f"{arm} {r['task']} s{r['seed']} {r['profile']} pts {r['points']:.1f} succ {r['success']} "
                      f"steps {r['steps']} Q {r.get('quality')} lim {r.get('quality_limit')} causes {causes(r)}")
                print("     " + " | ".join(ev)[:700])
