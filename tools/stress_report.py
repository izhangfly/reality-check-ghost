"""Cluster stress-run failures (tools/modal_stress.py output) by root cause and owner, ranked by points lost.

    python tools/stress_report.py --cam RUN_cam.json [--truth RUN_truth.json] [--tplan RUN_tplan.json] \
        --pack configs/fastener_stress_v1 [--md OUT.md] [--json OUT.json]

Per failed camera-path episode:
  end_reason   error | stop:<limit> | decoy | order | step_limit | unfinished
  layer        planner   the plan (as kit ids) differs from the engine's goals, and truth-planner also fails or the
                         perceived kits are right
               perception truth passes the same (task, seed, perturb) and the camera run does not
               control   truth fails too (the teacher cannot do it even on true state)
  detail       for perception: missed goal part / wrong kit (size) / wrong pose class / xy error > 10 mm on a goal
               part / seat (fixture) error > 3 mm / none of these (downstream)
Points lost per episode = reference - points, where the reference is the truth rerun's points when it succeeded, else
the mean points of successful camera episodes of the same task family (fallback 90).
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

OWNERS = {
    "planner": "planner (Alex's agent, PR #40 follow-ups)",
    "perception": "perception (Ian's Claude, PR #36 / det_real_v3; detector retrain G3)",
    "control": "teacher / skills (G1, branch teacher-generalise)",
    "safety": "safety governor (Alex, #42) + teacher motion (G1)",
}


def key(r) -> tuple:
    return (r["task"], int(r["seed"]), r.get("perturb") or "")


def goal_kind(tg) -> str:
    kinds = []
    for kit, seat, on in tg:          # truth_kits rows: (kit, seat, on-part kit)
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
    return "+".join(sorted(set(kinds))) if len(tg) > 1 else (kinds[0] if kinds else "?")


def end_reason(r) -> str:
    if r.get("error"):
        return "error"
    stop = r.get("protective_stop")
    if stop:
        return f"stop:{stop.get('limit') if isinstance(stop, dict) else stop}"
    viol = [str(v) for v in r.get("violations") or []]
    if any("decoy" in v or "extra" in v for v in viol) or r.get("decoys_clear") is False:
        return "decoy"
    if any("before" in v for v in viol) or r.get("order_ok") is False:
        return "order"
    if int(r.get("steps", 0)) >= 1200:
        return "step_limit"
    return "unfinished"


def plan_ok(r) -> bool | None:
    pk, tk = r.get("planned_kits"), r.get("truth_kits")
    if pk is None or tk is None:
        return None
    norm = lambda xs: sorted((a, b or "", c or "") for a, b, c in xs)  # noqa: E731
    return norm(pk) == norm(tk)


def percep_detail(r, goal_kits: set[str]) -> list[str]:
    out = []
    snap = r.get("percep") or {}
    for n, p in (snap.get("parts") or {}).items():
        if p["kit"] not in goal_kits:
            continue
        if p.get("missed"):
            out.append(f"missed:{p['kit']}:{p['cls']}")
        elif p.get("est_kit") != p["kit"]:
            out.append(f"wrong_kit:{p['kit']}->{p.get('est_kit')}")
        else:
            if p.get("est_cls") and p["cls"] and p["est_cls"] != p["cls"] and {p["cls"], p["est_cls"]} != {"flat", "lying"}:
                out.append(f"wrong_pose:{p['kit']}:{p['cls']}->{p['est_cls']}")
            if p.get("xy_mm", 0) > 10:
                out.append(f"xy>10mm:{p['kit']}:{p['cls']}")
    seat = r.get("seat_err_mm") or {}
    for s, v in seat.items():
        if isinstance(v, list) and max(abs(v[0]), abs(v[1])) > 3:
            out.append(f"seat>3mm:{s}")
    return out


def first_unmet(r) -> str:
    """Kit id of the first goal the episode did not meet (goal part ids are kit ids in the stress packs)."""
    for g in r.get("goals") or []:
        if not g.get("met"):
            return g["part"]
    return ""


def control_cause(t, ax: dict) -> str:
    """Why the teacher fails on TRUE state, from the truth episode's goals and its last teacher events."""
    ev = " | ".join(t.get("events") or [])
    part = first_unmet(t)
    goals = {g["part"]: g for g in t.get("goals") or []}
    seat = str(goals.get(part, {}).get("seat", ""))
    if end_reason(t).startswith("stop:"):
        return f"protective stop ({end_reason(t)[5:]})"
    if any(str(g.get("seat", "")).startswith("bore") for g in t.get("goals") or [] if g["part"].startswith("bolt")) \
            and any("washer" in g["part"] and str(g.get("seat", "")).startswith("bore") for g in t.get("goals") or []):
        if part.startswith("bolt"):
            return "bolt through washer: bolt never seats"
    if part.startswith("washer") and any(g.get("seat") and g["part"].startswith("bolt") and
                                         str(g.get("seat", "")).startswith("bore") for g in t.get("goals") or []) and \
            seat.startswith("bore") and "through" in str(ax.get("family", "")):
        return "bolt through washer: washer over the hole never seats"
    if part == "bolt_m30x100" and seat.startswith("bore"):
        return "M30 bolt to its hole: grasp/lay-down/carry loop"
    if "grasp missed" in ev and ax.get("axis") in ("edge_reach", "edge_front"):
        return "far-reach grasp misses (x ~ 0.95 base)"
    if part.startswith("washer") and "placed (own estimate" in ev:
        return "washer pick reported 'placed' but never lifted"
    if end_reason(t) == "order":
        return "ordered task: goal 2 done before a failed goal 1"
    return f"{part or '?'} {seat}: {end_reason(t)}"


def percep_cause(r, ax: dict, det: list[str]) -> str:
    """The step-0 perception fault on the first unmet goal part (else on any goal part)."""
    part = first_unmet(r)
    snap = (r.get("percep") or {}).get("parts") or {}
    q = snap.get(part)
    far = ax.get("axis") in ("edge_front", "edge_reach") and ax.get("target") == part
    if q is not None:
        if q.get("missed"):
            where = " far (base x > 0.93)" if far else " next to fixture" if ax.get("axis") == "near_fixture" and \
                ax.get("target") == part else ""
            return f"missed {q['kit'].split('_')[0]} ({q['cls']}){where}"
        if q.get("est_kit") != q["kit"]:
            return f"wrong size {q['kit'].split('_')[0]} ({q['kit']} -> {q.get('est_kit')})"
        if q.get("est_cls") and q["cls"] and q["est_cls"] != q["cls"] and {q["cls"], q["est_cls"]} != {"flat", "lying"}:
            return f"wrong pose {q['kit'].split('_')[0]} {q['cls']} -> {q['est_cls']}"
        if q.get("xy_mm", 0) > 10:
            return f"position error > 10 mm {q['kit'].split('_')[0]} ({q['cls']})"
    if det:
        return "other goal part: " + det[0].split(":")[0]
    return "step-0 estimate fine (later re-look / in-hand / seat)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", nargs="+", required=True)
    ap.add_argument("--truth", nargs="*", default=[])
    ap.add_argument("--tplan", nargs="*", default=[])
    ap.add_argument("--pack", default="configs/fastener_stress_v1")
    ap.add_argument("--md", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    load = lambda fs: [r for f in fs for r in json.loads(Path(f).read_text())["episodes"]]  # noqa: E731
    cam, truth, tplan = load(a.cam), {key(r): r for r in load(a.truth)}, {key(r): r for r in load(a.tplan)}
    idx = {row["task"]: row for row in json.loads((Path(a.pack) / "index" / "axes.json").read_text())}
    fam_pts = defaultdict(list)
    for r in cam:
        if r.get("success"):
            fam_pts[goal_kind(r.get("truth_kits") or [])].append(r["points"])
    rows = []
    for r in cam:
        tg = r.get("truth_kits") or []
        ax = idx.get(r["task"], {})
        gk = goal_kind(tg)
        base = {"task": r["task"], "seed": r["seed"], "perturb": r.get("perturb") or "", "axis": ax.get("axis", "?"),
                "family": ax.get("family", "?"), "goal_kind": gk, "n_goals": len(tg), "points": r["points"],
                "success": bool(r.get("success")), "steps": r.get("steps", 0)}
        if r.get("success"):
            rows.append(base)
            continue
        t = truth.get(key(r))
        tp = tplan.get(key(r))
        ref = t["points"] if t and t.get("success") else statistics.mean(fam_pts[gk]) if fam_pts.get(gk) else 90.0
        er = end_reason(r)
        pok = plan_ok(r)
        gkits = {k for k, _, _ in tg} | {o for _, _, o in tg if o}
        det = percep_detail(r, gkits)
        if er.startswith("stop:"):
            layer = "safety"
        elif pok is False and not any(d.startswith(("missed", "wrong_kit")) for d in det):
            layer = "planner"
        elif t is not None and not t.get("success"):
            layer = "control"
        elif t is not None and t.get("success"):
            layer = "perception"
        else:
            layer = "perception?" if det else "unknown"
        if layer == "planner" and tp is not None and tp.get("success"):
            layer = "perception"          # the plan is right on true parts: the camera state misled it
        if layer == "safety":
            detail = f"protective stop ({er[5:]})"
        elif layer == "planner":
            detail = "plan != engine goals: " + "; ".join(r.get("plan_notes", [])[:1]) if r.get("plan_notes") else \
                "plan != engine goals (wrong part or seat picked)"
        elif layer == "control":
            detail = control_cause(t, ax)
        elif layer.startswith("perception"):
            detail = percep_cause(r, ax, det)
        else:
            detail = er
        rows.append({**base, "end_reason": er, "layer": layer, "detail": detail or "downstream", "plan_ok": pok,
                     "percep": det, "ref": round(ref, 1), "lost": round(max(0.0, ref - r["points"]), 1),
                     "truth_ok": None if t is None else bool(t.get("success")),
                     "tplan_ok": None if tp is None else bool(tp.get("success")),
                     "instruction": r.get("instruction", "")[:160], "planned": r.get("planned_kits"),
                     "engine_goals": tg, "plan_notes": r.get("plan_notes", [])[:3]})
    fails = [x for x in rows if not x["success"]]
    clusters = defaultdict(list)
    for f in fails:
        clusters[(f["layer"], f["detail"])].append(f)
    ranked = sorted(clusters.items(), key=lambda kv: -sum(x["lost"] for x in kv[1]))
    n, ok = len(rows), sum(x["success"] for x in rows)
    lines = [f"Episodes {n}, success {ok}/{n} ({100 * ok / max(n, 1):.1f}%), mean points "
             f"{statistics.mean(x['points'] for x in rows):.1f}, total lost {sum(f['lost'] for f in fails):.0f}", ""]
    by_axis = defaultdict(list)
    for x in rows:
        by_axis[x["axis"]].append(x)
    lines.append("| axis | eps | success | mean pts |")
    lines.append("|---|---|---|---|")
    for axn, xs in sorted(by_axis.items(), key=lambda kv: statistics.mean(x["points"] for x in kv[1])):
        lines.append(f"| {axn} | {len(xs)} | {sum(x['success'] for x in xs)} | {statistics.mean(x['points'] for x in xs):.1f} |")
    by_pert = defaultdict(list)
    for x in rows:
        by_pert[x["perturb"] or "none"].append(x)
    if len(by_pert) > 1:
        lines += ["", "| perturbation | eps | success | mean pts |", "|---|---|---|---|"]
        for pn, xs in sorted(by_pert.items(), key=lambda kv: statistics.mean(x["points"] for x in kv[1])):
            lines.append(f"| {pn} | {len(xs)} | {sum(x['success'] for x in xs)} | {statistics.mean(x['points'] for x in xs):.1f} |")
    by_layer = defaultdict(float)
    for f in fails:
        by_layer[f["layer"]] += f["lost"]
    lines += ["", "Points lost by layer: " + ", ".join(f"{k} {v:.0f}" for k, v in sorted(by_layer.items(), key=lambda kv: -kv[1])), ""]
    lines += ["| # | layer | cause | eps | lost | axes | goal kinds | end reasons | repro (task seed perturb) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for i, ((layer, detail), xs) in enumerate(ranked[:40], 1):
        gks = defaultdict(int)
        for x in xs:
            gks[x["goal_kind"]] += 1
        axes = defaultdict(int)
        ers = defaultdict(int)
        for x in xs:
            axes[x["axis"]] += 1
            ers[x["end_reason"]] += 1
        rep = ", ".join(f"{x['task']} s{x['seed']}{(' ' + x['perturb']) if x['perturb'] else ''}" for x in xs[:4])
        lines.append(f"| {i} | {layer} | {detail} | {len(xs)} | {sum(x['lost'] for x in xs):.0f} | "
                     f"{', '.join(f'{k} {v}' for k, v in sorted(axes.items(), key=lambda kv: -kv[1]))} | "
                     f"{', '.join(f'{k} {v}' for k, v in sorted(gks.items(), key=lambda kv: -kv[1])[:3])} | "
                     f"{', '.join(f'{k} {v}' for k, v in ers.items())} | {rep} |")
    text = "\n".join(lines)
    print(text)
    if a.md:
        Path(a.md).write_text(text + "\n")
    if a.json:
        Path(a.json).write_text(json.dumps({"rows": rows, "clusters": [
            {"layer": k[0], "detail": k[1], "n": len(v), "lost": round(sum(x["lost"] for x in v), 1),
             "episodes": v} for k, v in ranked]}, indent=1, default=str))


if __name__ == "__main__":
    main()
