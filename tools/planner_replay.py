"""Planner-only replay of camera episodes: re-plan each episode's step-0 PERCEIVED parts offline and compare the
planner's goals with the engine's true goals. No sim, no render, a few seconds.

    python tools/planner_replay.py ROWS.json[.gz|l] [...] [--packs DIR] [--planner rc.planner.fastener_planner]
        [--env RC_PLANNER_V2=1] [--show 30] [--json out.json]

Rows: tools/modal_stress.py / sweep rows (docs/sweep_runs/*.json.gz on branch random-sweep, loss-audit jsonl) with
`percep` (step-0 parts keyed by scene name: kit, cls, est_kit, est_cls, missed; `phantoms`), `truth_goals`
([name, kit, seat, on-name]) and `instruction`. Rows carry no estimated positions: task parts sit at their task
spawn centre (+ the layout shift the engine applies), clutter and phantoms on a grid clear of them, so position
references ('nearest the tray') are approximate (tagged `posref`).

Each row gets one verdict:
  ok                    planned goals == true goals (part names, seat, stack base)
  percep:goal_missed    a goal part or stack base is not perceived at step 0 (the planner cannot plan it)
  planner:<pattern>     everything needed was perceived and the planner still planned something else
                        (pattern as tools/test_planner_stress.classify: wrong_part, wrong_seat, extra_goal, ...)
A goal part read at another size (est_kit != kit) still counts as the right part when the planner picked it.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import importlib
import json
import math
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))

from gen_planner_stress import LAYOUT_SHIFT, SEATS0  # noqa: E402

POSREF = re.compile(r"\b(near|nearer|nearest|closer|closest|farther|further|furthest|farthest)\b")


def load_rows(path: str) -> list[dict]:
    p = Path(path)
    raw = gzip.decompress(p.read_bytes()).decode() if p.suffix == ".gz" else p.read_text()
    raw = raw.strip()
    if raw.startswith("{") and "\n{" not in raw[:2000] and raw.endswith("}"):
        try:
            d = json.loads(raw)
            return d.get("episodes") or d.get("rows") or []
        except json.JSONDecodeError:
            pass
    return [json.loads(x) for x in raw.splitlines() if x.strip()]


def task_spec(packs: list[Path], pack: str, task: str) -> dict | None:
    names = [Path(pack).name] if pack else []
    for root in packs:
        for cand in [root / n / f"{task}.json" for n in names] + [root / f"{task}.json"]:
            if cand.exists():
                return json.loads(cand.read_text())
    return None


def scene(row: dict, spec: dict | None) -> tuple[list[dict], list[str]]:
    """Perceived parts (planner input) and their scene names ('phantom<i>' for phantoms)."""
    pc = row.get("percep") or {}
    spawn = {}
    for p in (spec or {}).get("parts", []):
        xy = p["spawn"]["xy"]
        spawn[p["id"]] = (xy[0] + LAYOUT_SHIFT[0], xy[1] + LAYOUT_SHIFT[1])
    parts, names, grid = [], [], 0

    def free_xy():
        nonlocal grid
        while True:
            x, y = 0.42 + 0.07 * (grid % 8), -0.46 + 0.08 * (grid // 8)
            grid += 1
            if all(math.dist((x, y), q) > 0.06 for q in spawn.values()):
                return x, y
    for name, v in (pc.get("parts") or {}).items():
        if v.get("missed"):
            continue
        kit = v.get("est_kit") or v["kit"]
        xy = spawn.get(name) or free_xy()
        parts.append({"kit": kit, "shape": kit.split("_")[0], "pos": (xy[0], xy[1], 0.01),
                      "pose": v.get("est_cls") or v.get("cls") or "", "material": None, "confidence": 0.9})
        names.append(name)
    for i, kit in enumerate(pc.get("phantoms") or []):
        xy = free_xy()
        parts.append({"kit": kit, "shape": kit.split("_")[0], "pos": (xy[0], xy[1], 0.01),
                      "pose": "lying" if kit.startswith("bolt") else "flat", "material": None, "confidence": 0.9})
        names.append(f"phantom{i}")
    return parts, names


def goals_named(p, names: list[str]) -> list[tuple]:
    out = []
    for g in p.goals:
        d = g.dest
        if d.startswith("on:"):
            out.append((names[g.part], "", names[int(d.split(":")[1])]))
        elif d.startswith("over:"):
            out.append((names[g.part], d.split(":", 1)[1], ""))
        elif d.startswith("through:"):
            _, seat, w = d.split(":")
            out.append((names[g.part], seat, names[int(w)]))
        else:
            out.append((names[g.part], d, ""))
    return out


def verdict(row: dict, got: list[tuple]) -> str:
    want = sorted((n, s or "", o or "") for n, _k, s, o in row["truth_goals"])
    if sorted(got) == want:
        return "ok"
    pc = (row.get("percep") or {}).get("parts") or {}
    need = {w[0] for w in want} | {w[2] for w in want if w[2]}
    if any((pc.get(n) or {}).get("missed", n not in pc) for n in need):
        return "percep:goal_missed"
    gp, wp = {g[0] for g in got}, {w[0] for w in want}
    if not got:
        return "planner:no_goals"
    if any(g[0].startswith("phantom") for g in got):
        return "planner:phantom_goal"
    if len(got) > len(want) and gp >= wp:
        return "planner:extra_goal"
    if len(got) < len(want) and gp <= wp:
        return "planner:missing_goal"
    if gp != wp:
        return "planner:wrong_part"
    gd = {g[0]: g for g in got}
    for w in want:
        g = gd[w[0]]
        if g[1] != w[1]:
            return "planner:wrong_seat"
        if g[2] != w[2]:
            return "planner:wrong_stack"
    return "planner:dup"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", nargs="+")
    ap.add_argument("--packs", action="append", default=[], help="folders holding <pack name>/<task>.json")
    ap.add_argument("--planner", default="rc.planner.fastener_planner")
    ap.add_argument("--env", action="append", default=[], help="K=V set before importing the planner")
    ap.add_argument("--show", type=int, default=30)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    for kv in a.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    plan = importlib.import_module(a.planner).plan
    packs = [Path(x) for x in a.packs] or [HERE / "configs" / "sweep"]
    res = []
    for f in a.rows:
        for r in load_rows(f):
            if not r.get("percep") or not r.get("truth_goals") or not r.get("instruction"):
                continue
            parts, names = scene(r, task_spec(packs, r.get("pack", ""), r["task"]))
            seats = {k: tuple(v) for k, v in SEATS0.items()}
            try:
                got = goals_named(plan(r["instruction"], parts, seats), names)
            except Exception as exc:  # noqa: BLE001
                got, why = [], f"crash:{type(exc).__name__}"
            else:
                why = verdict(r, got)
            res.append({"src": Path(f).name, "task": r["task"], "seed": r["seed"], "why": why,
                        "posref": bool(POSREF.search(r["instruction"].lower())), "instruction": r["instruction"],
                        "got": got, "want": [tuple(w) for w in r["truth_goals"]], "success": bool(r.get("success")),
                        "points": r.get("points"),
                        "percep": {n: (v["kit"], v.get("est_kit") if not v.get("missed") else "MISSED")
                                   for n, v in ((r.get("percep") or {}).get("parts") or {}).items()},
                        "phantoms": (r.get("percep") or {}).get("phantoms") or []})
    n = len(res)
    c = collections.Counter(x["why"] for x in res)
    print(f"planner {a.planner} env {a.env}  rows {n}")
    for k, v in c.most_common():
        print(f"  {k:28s} {v:5d}  {100 * v / max(n, 1):5.2f}%")
    pl = [x for x in res if x["why"].startswith("planner")]
    print(f"planner-attributable {len(pl)}/{n}; of them failed episodes {sum(not x['success'] for x in pl)}")
    for x in pl[:a.show]:
        print(f"[{x['why']}] {x['task']} s{x['seed']} {'OK' if x['success'] else 'FAIL'} {x['points']}"
              f"{' posref' if x['posref'] else ''}\n   I: {x['instruction']}\n   want {x['want']}\n   got  {x['got']}"
              f"\n   percep {x['percep']} phantoms {x['phantoms']}")
    if a.json:
        Path(a.json).write_text(json.dumps({"n": n, "verdicts": dict(c), "rows": res}, indent=1, default=str))


if __name__ == "__main__":
    main()
