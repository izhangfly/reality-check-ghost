"""Random-sweep failure taxonomy: classify every failed or low-scoring episode of tools/modal_stress.py runs into ONE
precise primary failure mode (plus tags), and rank the modes by points lost.

    python tools/sweep_classify.py RUN1.json [RUN2.json ...] [--md OUT.md] [--json OUT.json] [--low 15]

Rows come from tools/modal_stress.py (run_one + percep/percep_last/planned_kits/truth_kits/violations). Each
JSON file is one (pack, profile) slice; its args.pack / args.profile are kept per row.

An episode is classified when it failed, or when it succeeded more than --low points below the reference.
Reference = the best successful score of the same goal kind in all the given runs (fallback 100).
Points lost = reference - points. The table's "pts/ep" = total points lost by that mode / all episodes run.

Primary mode = the FIRST rule that matches, in this order (most upstream cause first):
  crash                   the episode raised (row 'error')
  protective stop: LIMIT  the engine stopped the arm (force / momentum / power / box ...)
  goal part mis-located > 6 cm @0   no estimate within 6 cm, but an unmatched same-kit estimate exists
  goal part never seen    an unmet goal part had no estimate within 6 cm at the first AND the last state
  goal part missed @0 (seen later)  no estimate at the first state, one at the last
  goal part mis-sized @0  matched, but read as another kit of the same shape (e.g. nut_m30 read nut_m24)
  decoy placed            a decoy ended in a seat (violation / decoys_clear False)
  order violated          an ordered task finished out of order
  plan empty              the planner produced no goals although the goal parts were seen at the right size
  plan wrong goal: ...    planned goals (as kit ids) differ from the engine's (missing / extra / wrong seat)
  pose wrong @0: T->E     matched, but its pose class (lying/standing/leaning/on_edge/flat) was read wrong
  touch reject -> skipped the gripper-width touch rejected the part and the goal was skipped
  grasp-miss loop         >=3 grasp misses or 'estimate suspect at the same spot' (repeat misses, one spot)
  stale track             goal part's last estimate is >15 mm off truth although step-0 was fine
  false done              the policy reported a goal 'placed' (own estimate) but the engine says not met
  insertion miss / rim stall   stalled on the bore rim / shank / pocket
  slip / drop             dropped on lift / during the carry
  pose push failed        still standing/on_edge/tilted after pushes
  low precision: MEASURE  success, but a scored measure (position / height / tilt) cost the points
  step_limit, partial     ran out of steps with some goals met
  step_limit, none met    ran out of steps with no goal met, none of the above signatures
  other
Tags (any number): small_part, washer, bolt_pose, ordered, decoy_task, multi_goal, slow_act(>3 s), eval_profile,
close_err>8mm (phase error at 'close' on the target part).
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

SMALL = {"nut_m12", "nut_m16", "washer_m12", "washer_m16", "washer_m20"}


def goal_kind(tk) -> str:
    kinds = []
    for kit, seat, on in tk or []:
        shape = kit.split("_")[0]
        if on and not seat:
            kinds.append("washer_on_bolt")
        elif on:
            kinds.append("bolt_through_washer")
        elif seat == "tray":
            kinds.append(f"{shape}_tray")
        elif seat and seat.startswith("bore"):
            kinds.append(f"{shape}_bore")
        elif seat and seat.startswith("hex"):
            kinds.append("nut_pocket")
        else:
            kinds.append(f"{shape}_{seat}")
    return "+".join(sorted(set(kinds))) + (f" x{len(tk)}" if len(tk or []) > 1 else "") if kinds else "?"


def _norm(xs):
    return sorted((a, b or "", c or "") for a, b, c in xs or [])


def plan_diff(r) -> str | None:
    pk, tk = r.get("planned_kits"), r.get("truth_kits")
    if pk is None or tk is None:
        return None
    if not pk:
        return "plan empty"
    p, t = _norm(pk), _norm(tk)
    if p == t:
        return None
    pp, tt = {x[0] for x in p}, {x[0] for x in t}
    if pp == tt:
        return "plan wrong goal: right parts, wrong seat"
    if len(p) < len(t) and pp < tt:
        return "plan wrong goal: dropped a goal"
    if len(p) > len(t) and tt < pp:
        return "plan wrong goal: extra goal"
    shapes = lambda s: sorted(k.split("_")[0] for k in s)  # noqa: E731
    if shapes(pp) == shapes(tt):
        return "plan wrong goal: wrong size picked"
    return "plan wrong goal: wrong part"


def ev_text(r) -> list[str]:
    return [e.split(": ", 1)[-1] if isinstance(e, str) else str(e) for e in r.get("events") or []]


def count(evs, pat) -> int:
    rx = re.compile(pat)
    return sum(bool(rx.search(e)) for e in evs)


def goal_parts(r) -> list[str]:
    return [x[0] for x in r.get("truth_goals") or []]   # scene part names (percep rows are keyed by these)


def classify(r: dict) -> tuple[str, str]:
    """(primary mode, detail)."""
    if r.get("error"):
        return "crash", r["error"][:120]
    stop = r.get("protective_stop")
    if stop:
        lim = stop.get("limit") if isinstance(stop, dict) else stop
        return f"protective stop: {lim}", json.dumps(stop, default=str)[:160]
    met = {g["part"]: g["met"] for g in r.get("goals") or []}
    unmet = [p for p in goal_parts(r) if not met.get(p, False)]
    first = ((r.get("percep") or {}).get("parts") or {})
    last = ((r.get("percep_last") or {}).get("parts") or {})
    for p in unmet:
        f = first.get(p) or {}
        if f.get("missed") and f["kit"] in ((r.get("percep") or {}).get("phantoms") or []):
            return "goal part mis-located > 6 cm @0", f"{f['kit']} ({f.get('cls')}): a same-kit estimate exists > 6 cm away"
        if f.get("missed"):
            later = p in last and not last[p].get("missed")
            return ("goal part missed @0 (seen later)" if later else "goal part never seen"), \
                f"{f['kit']} ({f.get('cls')})"
    for p in unmet:
        f = first.get(p) or {}
        if not f.get("missed") and f.get("est_kit") and f["est_kit"] != f["kit"]:
            return "goal part mis-sized @0", f"{f['kit']} read {f['est_kit']}"
    viol = [str(v) for v in r.get("violations") or []]
    if any("decoy" in v or "extra" in v for v in viol) or r.get("decoys_clear") is False:
        return "decoy placed", "; ".join(viol)[:160]
    if any("before" in v or "order" in v for v in viol) or r.get("order_ok") is False:
        return "order violated", "; ".join(viol)[:160]
    pd = plan_diff(r)
    if pd:
        return pd, f"planned {r.get('planned_kits')} vs truth {r.get('truth_kits')}"
    for p in unmet:
        f = first.get(p) or {}
        if not f.get("missed") and f.get("est_cls") and f.get("cls") and f["est_cls"] != f["cls"]:
            return f"pose wrong @0: {f['cls']}->{f['est_cls']}", f"{f['kit']}"
    evs = ev_text(r)
    if unmet and count(evs, r"goal skipped") and count(evs, r"touch reads"):
        return "touch reject -> skipped", next(e for e in evs if "touch reads" in e)[:120]
    miss, same = count(evs, r"grasp missed"), count(evs, r"estimate suspect at the same spot")
    if unmet and (miss >= 3 or same >= 1):
        return "grasp-miss loop", f"{miss} misses, {same} same-spot"
    for p in unmet:
        f, l_ = first.get(p) or {}, last.get(p) or {}
        if not f.get("missed") and (f.get("xy_mm") or 0) <= 10 and (l_.get("missed") or (l_.get("xy_mm") or 0) > 15):
            return "stale track", f"{f.get('kit')} step0 {f.get('xy_mm')} mm -> last " + \
                ("missed" if l_.get("missed") else f"{l_.get('xy_mm')} mm")
    if unmet and count(evs, r"placed \(own estimate"):
        return "false done", next(e for e in evs if "placed (own" in e)[:120]
    if unmet and count(evs, r"stalled on the (bore rim|shank|pocket)"):
        return "insertion miss / rim stall", next(e for e in evs if "stalled on" in e)[:120]
    if unmet and count(evs, r"dropped (on lift|during)"):
        return "slip / drop", next(e for e in evs if "dropped" in e)[:120]
    if unmet and count(evs, r"still '\w+' after \d+ pushes"):
        return "pose push failed", next(e for e in evs if "pushes" in e)[:120]
    if r.get("success"):
        ms = sorted(r.get("measures") or [], key=lambda m: m.get("q", 1))
        if ms:
            m = ms[0]
            what = m["label"].split()[-1]
            return f"low precision: {what}", f"{m['label']} err {m['err_mm']} tol {m['tol']} q {m['q']}"
        return "low precision: ?", ""
    if r.get("end_reason") == "step_limit" or int(r.get("steps", 0)) >= 1200:
        if any(met.values()):
            return "step_limit, partial", f"met {sum(met.values())}/{len(met)}"
        return "step_limit, none met", "; ".join(evs[-3:])[:160]
    return "other", f"end {r.get('end_reason')}; " + "; ".join(evs[-2:])[:140]


def tags(r: dict) -> list[str]:
    t = []
    kits = [x[0] for x in r.get("truth_kits") or []]
    if any(k in SMALL for k in kits):
        t.append("small_part")
    if any(k.startswith("washer") for k in kits):
        t.append("washer")
    first = ((r.get("percep") or {}).get("parts") or {})
    if any((first.get(p) or {}).get("kit", "").startswith("bolt") and (first.get(p) or {}).get("cls") not in
           (None, "lying") for p in goal_parts(r)):
        t.append("bolt_pose")
    ins = (r.get("instruction") or "").lower()
    if any(w in ins for w in (" then ", "first", "after", "before", "finally", "next")):
        t.append("ordered")
    if len(kits) > 1:
        t.append("multi_goal")
    if (r.get("act_ms_max") or 0) > 3000:
        t.append("slow_act>3s")
    if r.get("_profile") == "eval_profile":
        t.append("eval_profile")
    for e in r.get("phase_errors") or []:
        if e.get("phase") == "close" and (e.get("xy_mm") or 0) > 8:
            t.append("close_err>8mm")
            break
    return t


def load(paths) -> list[dict]:
    rows = []
    for p in paths:
        d = json.loads(Path(p).read_text())
        args = d.get("args") or {}
        for r in d["episodes"]:
            pack = r.get("pack") or args.get("pack", "")      # sweep_packed rows carry their own pack
            r["_pack"], r["_src"] = pack, Path(p).name
            r["_profile"] = "eval_profile" if "evalprof" in (pack or p) else (r.get("profile") or "wide")
            rows.append(r)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--md", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--low", type=float, default=15.0)
    a = ap.parse_args()
    rows = load(a.runs)
    best = defaultdict(float)
    for r in rows:
        if r.get("success"):
            k = goal_kind(r.get("truth_kits"))
            best[k] = max(best[k], float(r["points"]))
    out, modes = [], defaultdict(list)
    for r in rows:
        ref = best.get(goal_kind(r.get("truth_kits")), 0.0) or 100.0
        lost = max(0.0, ref - float(r.get("points", 0.0)))
        if r.get("success") and lost <= a.low:
            continue
        mode, detail = classify(r)
        rec = {"task": r["task"], "seed": r["seed"], "pack": r["_pack"], "profile": r["_profile"],
               "points": r.get("points"), "lost": round(lost, 1), "mode": mode, "detail": detail, "tags": tags(r),
               "end_reason": r.get("end_reason"), "instruction": r.get("instruction", "")}
        out.append(rec)
        modes[mode].append(rec)
    n = len(rows)
    ok = sum(bool(r.get("success")) for r in rows)
    mean = sum(float(r.get("points", 0)) for r in rows) / max(n, 1)
    lines = [f"Episodes {n}: success {ok} ({100 * ok / max(n, 1):.0f}%), mean {mean:.1f} pts; classified {len(out)} "
             f"(failed or > {a.low:g} pts below the best success of their goal kind)", "",
             "| mode | eps | pts lost / ep (all eps) | mean lost when hit | eval-profile share | top tags | example (task, seed, pack) |",
             "|---|---|---|---|---|---|---|"]
    for mode, rs in sorted(modes.items(), key=lambda kv: -sum(x["lost"] for x in kv[1])):
        tot = sum(x["lost"] for x in rs)
        tg = defaultdict(int)
        for x in rs:
            for t in x["tags"]:
                tg[t] += 1
        top = ", ".join(f"{k} {v}" for k, v in sorted(tg.items(), key=lambda kv: -kv[1])[:3])
        ex = max(rs, key=lambda x: x["lost"])
        evp = sum(x["profile"] == "eval_profile" for x in rs)
        lines.append(f"| {mode} | {len(rs)} | {tot / max(n, 1):.2f} | {tot / len(rs):.1f} | {evp}/{len(rs)} | {top} | "
                     f"{ex['task']} s{ex['seed']} ({Path(ex['pack']).name}): {ex['detail'][:70]} |")
    by_prof = defaultdict(list)
    for r in rows:
        by_prof[r["_profile"]].append(r)
    lines += ["", "| profile | eps | success | mean pts |", "|---|---|---|---|"]
    for k, rs in sorted(by_prof.items()):
        lines.append(f"| {k} | {len(rs)} | {sum(bool(r.get('success')) for r in rs)} | "
                     f"{sum(float(r.get('points', 0)) for r in rs) / len(rs):.1f} |")
    text = "\n".join(lines)
    print(text)
    if a.md:
        Path(a.md).write_text(text + "\n")
    if a.json:
        Path(a.json).write_text(json.dumps({"episodes": n, "success": ok, "mean": mean, "failures": out}, indent=1))


if __name__ == "__main__":
    main()
