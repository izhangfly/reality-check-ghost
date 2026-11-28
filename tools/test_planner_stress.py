"""Planner stress test: exact-goal accuracy of rc/planner/fastener_planner.plan on the stress set, by factor.

    python tools/test_planner_stress.py [--set configs/planner_stress/stress_v1.jsonl] [--half A|B|all]
    python tools/test_planner_stress.py --set configs/planner_stress/v4_standins.jsonl.gz --half test2
        [--planner rc.planner.fastener_planner | path/to/planner.py] [--show 20] [--json out.json]

A case is right when the planner's goals, converted exactly as the judged policy converts them
(rc/perception/fastener_source.py `_plan`: "on:<i>" -> (part, "", i), "over:<seat>" -> (part, seat),
"through:<seat>:<w>" -> (part, seat, on=w), else (part, seat, pose)), equal the engine's goals as a multiset,
and, for ordered tasks, the teacher executes them in the engine's order (the plan's order when the plan says
ordered, else the teacher's unordered sort: holes, pockets, tray, then stacked parts).

Pure Python, single process, a few seconds. Build the set with tools/gen_planner_stress.py.
"""
from __future__ import annotations

import argparse
import collections
import importlib
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
DEFAULT_SET = HERE / "configs" / "planner_stress" / "stress_v1.jsonl"


def load_planner(spec: str):
    if spec.endswith(".py"):
        s = importlib.util.spec_from_file_location("planner_under_test", spec)
        m = importlib.util.module_from_spec(s)
        sys.modules["planner_under_test"] = m
        s.loader.exec_module(m)
        return m.plan
    return importlib.import_module(spec).plan


def load_cases(path) -> list[dict]:
    """A .jsonl or .jsonl.gz stress set."""
    import gzip
    p = Path(path)
    text = gzip.decompress(p.read_bytes()).decode() if p.suffix == ".gz" else p.read_text()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def to_goal_states(p) -> list[tuple]:
    out = []
    for g in p.goals:
        d = g.dest
        if d.startswith("on:"):
            out.append((g.part, "", int(d.split(":")[1]), ""))
        elif d.startswith("over:"):
            out.append((g.part, d.split(":", 1)[1], -1, ""))
        elif d.startswith("through:"):
            _, seat, w = d.split(":")
            out.append((g.part, seat, int(w), ""))
        else:
            out.append((g.part, d, -1, getattr(g, "pose", "") or ""))
    return out


def teacher_order(goals: list[tuple], ordered: bool) -> list[tuple]:
    if ordered:
        return list(goals)

    def key(g):
        seat = g[1]
        base = 0 if seat.startswith("bore_") else 1 if seat.startswith("hex_") else 2
        return base + (5 if g[2] >= 0 else 0)
    return sorted(goals, key=key)


def judge(case: dict, plan_fn) -> tuple[bool, str, dict]:
    seats = {k: tuple(v) for k, v in case["seats"].items()}
    parts = [dict(p, pos=tuple(p["pos"])) for p in case["parts"]]
    try:
        p = plan_fn(case["instruction"], parts, seats)
    except Exception as exc:  # noqa: BLE001
        return False, f"crash:{type(exc).__name__}", {"error": repr(exc)}
    got = to_goal_states(p)
    want = [tuple(w) for w in case["want"]]
    info = {"got": got, "want": want, "plan_ordered": bool(p.ordered), "notes": list(p.notes)}
    if sorted(got) != sorted(want):
        return False, classify(case, got, want), info
    if case["ordered"] and teacher_order(got, bool(p.ordered)) != want:
        return False, "order", info
    return True, "ok", info


def classify(case, got, want) -> str:
    """A coarse failure pattern."""
    parts = case["parts"]
    if not got:
        return "no_goals"
    gp, wp = {g[0] for g in got}, {w[0] for w in want}
    if len(got) < len(want) and gp < wp:
        return "missing_goal"
    if len(got) > len(want) and gp > wp:
        return "extra_goal"
    if gp != wp:
        wrong_kind = any(parts[g][ "shape"] not in {parts[w]["shape"] for w in wp} for g in gp - wp)
        if any(parts[g]["kit"].startswith(("nut_m12", "nut_m16", "nut_m20", "washer_m1", "washer_m20")) for g in gp - wp):
            return "wrong_part:clutter"
        return "wrong_part:kind" if wrong_kind else "wrong_part:same_kind"
    gd = {g[0]: g for g in got}
    for w in want:
        g = gd.get(w[0])
        if g is None:
            continue
        if g[1] != w[1]:
            if w[1] == "tray" or g[1] == "tray":
                return "wrong_seat:tray"
            return "wrong_seat:" + ("hole" if w[1].startswith("bore") else "pocket" if w[1].startswith("hex") else "on")
        if g[2] != w[2]:
            return "wrong_stack"
        if g[3] != w[3]:
            return "wrong_pose"
    return "dup_or_count"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * ((ph * (1 - ph) / n + z * z / (4 * n * n)) ** 0.5) / d
    return 100 * (c - h), 100 * (c + h)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default=str(DEFAULT_SET))
    ap.add_argument("--half", default="all", help="A | B | all, or any half name a pack was given (dev, test)")
    ap.add_argument("--planner", default="rc.planner.fastener_planner")
    ap.add_argument("--show", type=int, default=15)
    ap.add_argument("--factors", default="source,tier,form,n_goals,ordered,decoy,clutter,size_abs,size_rank,"
                                         "position_ref,pose_ref,part_ref,seat_ref,join,perturb,negation")
    ap.add_argument("--json", default="")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    plan_fn = load_planner(a.planner)
    cases = load_cases(a.set)
    if a.half != "all":
        cases = [c for c in cases if c["half"] == a.half]
    res = []
    for c in cases:
        ok, why, info = judge(c, plan_fn)
        res.append((c, ok, why, info))
    n, k = len(res), sum(r[1] for r in res)
    lo, hi = wilson(k, n)
    print(f"planner {a.planner}  set {Path(a.set).name}  half {a.half}")
    print(f"EXACT {k}/{n} = {100 * k / max(n, 1):.1f}% [{lo:.1f}, {hi:.1f}]")
    table = {}
    for fac in a.factors.split(","):
        rows = collections.defaultdict(lambda: [0, 0])
        for c, ok, _, _ in res:
            v = c.get(fac) if fac in ("source", "tier") else c["factors"].get(fac, "-")
            rows[str(v)][0] += ok
            rows[str(v)][1] += 1
        table[fac] = {v: rk for v, rk in rows.items()}
        if not a.quiet:
            print(f"\n{fac}")
            for v, (kk, nn) in sorted(rows.items(), key=lambda x: -x[1][1]):
                print(f"  {v[:44]:44s} {kk:4d}/{nn:<4d} {100 * kk / nn:5.1f}%")
    pat = collections.Counter(why for _, ok, why, _ in res if not ok)
    print("\nfailure patterns")
    for why, cnt in pat.most_common():
        print(f"  {why:26s} {cnt}")
    if a.show:
        print()
        shown = collections.Counter()
        for c, ok, why, info in res:
            if ok or shown[why] >= max(1, a.show // max(1, len(pat))):
                continue
            shown[why] += 1
            kits = [p["kit"] + ("/" + p["pose"] if p["shape"] == "bolt" else "") for p in c["parts"]]
            print(f"[{why}] {c['id']}: {c['instruction']}\n    parts {kits}\n    want {info.get('want')}  "
                  f"ordered={c['ordered']}\n    got  {info.get('got')}  plan_ordered={info.get('plan_ordered')} "
                  f"notes={info.get('notes')}")
    if a.json:
        Path(a.json).write_text(json.dumps({
            "n": n, "k": k, "table": table, "patterns": dict(pat),
            "fails": [{"id": c["id"], "why": why, "instruction": c["instruction"], **{kk: str(v) for kk, v in info.items()}}
                      for c, ok, why, info in res if not ok]}, indent=1))


if __name__ == "__main__":
    main()
