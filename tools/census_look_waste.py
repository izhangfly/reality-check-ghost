"""Issue #202: step-waste census of camera-path episodes (looks, grasp retries, push / laydown detours).

Reads per-episode rows with `phases` and `phase_errors` (tools/eval_teacher_submission.py --phase-errors --out, or
the sweep rows docs/sweep_runs/*.json.gz on the random-sweep branches) and prints, for the hidden-like forms:
steps per phase, look steps, retry steps and their causes, what a look changed, and how re-descents ended.

    git show origin/random-sweep:docs/sweep_runs/b7_sub95.json.gz > /tmp/b7.json.gz
    python tools/census_look_waste.py /tmp/b7.json.gz
"""
from __future__ import annotations

import collections
import gzip
import json
import re
import statistics
import sys

LOOK = ("relook", "verify", "redetect", "rescan")
HELD = ("lift", "centre", "carry")


def load(path: str) -> list[dict]:
    d = json.load(gzip.open(path) if path.endswith(".gz") else open(path))
    prof = (d.get("args") or {}).get("profile")
    rows = [e for e in d["episodes"] if not e.get("error") and e.get("steps")]
    for e in rows:
        e.setdefault("profile", prof or "?")
    return rows


def form(task: str) -> str:
    m = re.match(r"[a-z0-9]+_\d+_(.*)", task)
    k = m.group(1) if m else task
    for p in ("tray", "bore", "hex", "over", "through", "onbolt", "stand", "sort", "size", "multi2o", "multi2",
              "multi3o", "multi3"):
        if k.startswith(p):
            return p
    return "other"


def spans(e: dict):
    ph = e["phases"]
    for i, (s, name) in enumerate(ph):
        kind, _, part = name.partition(":")
        yield i, s, (ph[i + 1][0] if i + 1 < len(ph) else e["steps"]), kind, part


def prev_kind(ph: list, i: int, part: str) -> str:
    return next((ph[j][1].split(":")[0] for j in range(i - 1, -1, -1) if ph[j][1].endswith(":" + part)), "start")


def census(rows: list[dict], title: str) -> None:
    n = len(rows)
    if not n:
        return
    per, cnt = collections.Counter(), collections.Counter()
    retry, cause_n, cause_s = 0, collections.Counter(), collections.Counter()
    redesc = collections.defaultdict(lambda: [0, 0, 0])         # tag -> [caught, n, steps]
    look_moved = collections.defaultdict(list)                   # look class -> [(err before, err after)]
    for e in rows:
        ph = e["phases"]
        recs = {(r["step"], r["phase"]): r for r in e.get("phase_errors") or []}
        seen, cause, last = set(), None, {}
        for i, s, end, kind, part in spans(e):
            per[kind] += end - s
            cnt[kind] += 1
            if kind == "approach":
                cause = None
                if part in seen:
                    cause = prev_kind(ph, i, part)
                    if cause == "relook":
                        cause = "relook<-" + next((ph[j][1].split(":")[0] for j in range(i - 1, -1, -1)
                                                   if ph[j][1].endswith(":" + part) and not ph[j][1].startswith("relook")), "?")
                    cause_n[cause] += 1
                seen.add(part)
            if cause:
                retry += end - s
                cause_s[cause] += end - s
            if kind == "descend":
                r = recs.get((s, "descend"))
                if r is None or "xy_mm" not in r:
                    continue
                j = i + 1
                while j < len(ph) and ph[j][1].split(":")[0] == "close":
                    j += 1
                caught = (ph[j][1].split(":")[0] if j < len(ph) else "end") in HELD
                a = i
                while a > 0 and ph[a][1] != f"approach:{part}":
                    a -= 1
                cost = (ph[j][0] if j < len(ph) else e["steps"]) - ph[a][0]
                if part in last:
                    tag = ("same aim" if abs(r["xy_mm"] - last[part][0]) < 1.0 else "moved aim") + \
                          (" after a miss" if not last[part][1] else " after a hold")
                else:
                    tag = "first"
                t = redesc[tag]
                t[0] += caught
                t[1] += 1
                t[2] += cost
                last[part] = (r["xy_mm"], caught)
            if kind in ("relook", "verify") and i + 1 < len(ph):
                nxt = ph[i + 1][1].split(":")[0]
                pk = ph[i - 1][1].split(":")[0] if i else "start"
                cls = ("verify" if kind == "verify" else "pre-push relook" if nxt == "push" else
                       "post-push relook" if pk == "push" else "post-miss relook" if pk == "close" else "other relook")
                a, b = recs.get((s, kind)), recs.get((ph[i + 1][0], nxt))
                if a and b and "xy_mm" in a and "xy_mm" in b and ph[i + 1][1].endswith(":" + part):
                    look_moved[cls].append((a["xy_mm"], b["xy_mm"]))
                look_moved[cls + " steps"].append(end - s)
    S = sum(e["steps"] for e in rows)
    ok = [e for e in rows if e["success"]]
    look = sum(per[k] for k in LOOK)
    hov = 12 * cnt["descend"]
    print(f"== {title}: n {n}, pass {len(ok)} ({100 * len(ok) / n:.0f}%), pts {sum(e['points'] for e in rows) / n:.1f}, "
          f"steps/rep {S / n:.0f}, stops {sum(bool(e.get('protective_stop')) for e in rows)}, "
          f"peak flange {max(e.get('peak_flange_mps', 0) for e in rows)}")
    print("   steps/rep by phase: " + ", ".join(f"{k} {v / n:.0f} ({100 * v / S:.0f}%)" for k, v in per.most_common(14)))
    print(f"   looks: look phases {look / n:.1f} st/rep ({100 * look / S:.0f}%) + hover-look holds ~{hov / n:.1f} "
          f"({100 * hov / S:.0f}%); retries (2nd+ approach of a part onward) {retry / n:.1f} st/rep ({100 * retry / S:.0f}%); "
          f"push {per['push'] / n:.1f} (x{cnt['push'] / n:.2f}), laydown {per['laydown'] / n:.1f} (x{cnt['laydown'] / n:.2f}), "
          f"centre+probe {(per['centre'] + per['probe']) / n:.1f}")
    print("   retry causes (per rep: count / steps): " + ", ".join(
        f"{k} {cause_n[k] / n:.2f}/{v / n:.0f}" for k, v in cause_s.most_common(7)))
    for tag, (c, m, st) in sorted(redesc.items(), key=lambda kv: -kv[1][1]):
        print(f"   descent, {tag:24s}: caught {c}/{m} ({100 * c / m:.0f}%), {st / m:.0f} st each, {st / n:.1f} st/rep")
    for cls in ("pre-push relook", "post-push relook", "post-miss relook", "verify", "other relook"):
        mv, st = look_moved.get(cls, []), look_moved.get(cls + " steps", [])
        if st:
            txt = (f"estimate error vs truth median {statistics.median(a for a, _ in mv):.1f} -> "
                   f"{statistics.median(b for _, b in mv):.1f} mm, unchanged (<1 mm) {sum(abs(a - b) < 1 for a, b in mv)}/{len(mv)}"
                   if mv else "")
            print(f"   {cls:17s}: {len(st) / n:.2f}/rep, {sum(st) / len(st):.0f} st each, {sum(st) / n:.1f} st/rep; {txt}")


if __name__ == "__main__":
    rows = [e for f in sys.argv[1:] for e in load(f)]
    hid = [e for e in rows if form(e["task"]) not in ("tray", "other")]
    print(f"{len(rows)} episodes, {len(hid)} on hidden-like forms; profiles {dict(collections.Counter(e['profile'] for e in hid))}")
    census(hid, "hidden-like, all")
    census([e for e in hid if e["success"]], "hidden-like, passing reps")
    census([e for e in hid if not e["success"]], "hidden-like, failing reps")
    for p in sorted({e["profile"] for e in hid}):
        if len({e["profile"] for e in hid}) > 1:
            census([e for e in hid if e["profile"] == p], f"hidden-like, profile {p}")
