"""Coverage matrix from eval runs on configs/fastener_coverage_v1 (tools/gen_coverage.py).

    python tools/coverage_matrix.py RUN.json [--before OLD.json] [--md out.md] [--min 0.9]

Rows: goal type (+variant) and size; columns: start pose. Each cell is successes/episodes (and protective stops).
With --before, cells show before -> after. Cells under --min are flagged with '!'.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_coverage import parse_cell  # noqa: E402

POSES = ["lying", "standing", "leaning", "on_edge", "mixed"]


def load(path: str) -> dict:
    eps = json.loads(Path(path).read_text())["episodes"]
    cells: dict = defaultdict(lambda: {"n": 0, "ok": 0, "stop": 0, "steps": 0, "fails": []})
    for r in eps:
        if not str(r.get("task", "")).startswith("c_"):
            continue
        c = cells[parse_cell(r["task"])]
        c["n"] += 1
        c["ok"] += bool(r.get("success"))
        c["stop"] += bool(r.get("protective_stop"))
        c["steps"] += int(r.get("steps") or 0)
        if not r.get("success"):
            c["fails"].append(r["seed"])
    return cells


def fmt(c: dict | None) -> str:
    if not c or not c["n"]:
        return "-"
    return f"{c['ok']}/{c['n']}" + (f" S{c['stop']}" if c["stop"] else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--before", default="")
    ap.add_argument("--min", type=float, default=0.9)
    ap.add_argument("--md", default="")
    a = ap.parse_args()
    after = load(a.run)
    before = load(a.before) if a.before else {}
    rows = sorted({(g, s) for g, _, s in list(after) + list(before)})
    lines = ["| goal | size | " + " | ".join(POSES) + " |", "|---|---|" + "---|" * len(POSES)]
    weak = []
    for g, s in rows:
        cols = []
        for p in POSES:
            c, b = after.get((g, p, s)), before.get((g, p, s))
            txt = fmt(c)
            if b is not None and a.before:
                txt = f"{fmt(b)} → {txt}"
            if c and c["n"] and c["ok"] / c["n"] < a.min:
                txt += " !"
                weak.append((g, p, s, c["ok"], c["n"], c["fails"]))
            cols.append(txt)
        lines.append(f"| {g} | {s} | " + " | ".join(cols) + " |")
    tot = sum(c["n"] for c in after.values())
    ok = sum(c["ok"] for c in after.values())
    stops = sum(c["stop"] for c in after.values())
    lines.append("")
    lines.append(f"Total {ok}/{tot} ({100 * ok / max(tot, 1):.1f}%), protective stops {stops}; "
                 f"cells under {a.min:.0%}: {len(weak)}/{len(after)}")
    if a.before:
        bt, bo = sum(c["n"] for c in before.values()), sum(c["ok"] for c in before.values())
        lines.append(f"Before: {bo}/{bt} ({100 * bo / max(bt, 1):.1f}%)")
    lines.append("")
    for g, p, s, o, n, f in weak:
        lines.append(f"- weak {g} {p} {s}: {o}/{n}, failing seeds {f}")
    text = "\n".join(lines)
    print(text)
    if a.md:
        Path(a.md).write_text(text + "\n")


if __name__ == "__main__":
    main()
