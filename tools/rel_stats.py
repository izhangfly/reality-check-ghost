"""Release statistics from rows with a ps trace (RC_PS_TRACE=1). Eval tooling, not for a PR.

    python tools/rel_stats.py rows.json[l] [rows2 ...]          # per (kit, seat kind, arm): Q, steps, drop, xy move

Rows: a modal_eval_packed / eval_teacher_submission out file (.json with "episodes", or .jsonl).
"""
from __future__ import annotations

import collections
import json
import sys

import numpy as np


def load(p: str) -> list[dict]:
    t = open(p).read()
    if p.endswith(".jsonl"):
        return [json.loads(x) for x in t.splitlines() if x.strip()]
    d = json.loads(t)
    return d["episodes"] if isinstance(d, dict) and "episodes" in d else d


def pos_h(ms):
    pe = he = None
    for m in ms or []:
        if m["label"].endswith("position"):
            pe = m["err"]
        elif m["label"].endswith("height"):
            he = m["err"]
    return pe, he


def main() -> None:
    acc = collections.defaultdict(list)
    for p in sys.argv[1:]:
        for r in load(p):
            ps = r.get("ps") or {}
            if not r.get("success") or not ps.get("releases"):
                continue
            for rel in ps["releases"]:
                if not rel.get("goal") or not (rel.get("after_open") or {}).get("true_world_mm") \
                        or not (rel.get("final") or {}).get("true_world_mm"):
                    continue
                a = np.array(rel["at_release"]["true_world_mm"])
                b = np.array(rel["after_open"]["true_world_mm"])
                f = np.array(rel["final"]["true_world_mm"])
                pb, hb = pos_h(rel["measures_t_r"])
                pf, hf = pos_h(rel["final"]["measures"])
                acc[(rel["kit"], rel["goal"]["seat_kind"], r.get("arm", p.split("/")[-1]))].append(
                    (a[2] - f[2], float(np.hypot(*(b - a)[:2])), pb if pb is not None else np.nan,
                     pf if pf is not None else np.nan, hb if hb is not None else np.nan, r.get("quality") or 0.0,
                     r["steps"], float(rel["opened_step"] - rel["t_r"]),
                     rel["at_release"]["true_in_site_mm"][2] - rel["at_release"]["assumed_in_site_mm"][2]))
    print(f"{'kit':14s} {'seat':14s} {'arm':10s} {'n':>4s} | drop  xyOpen posBef posFin  hBef |   Q   steps nOpen inHandZerr")
    for k, v in sorted(acc.items()):
        v = np.array(v, float)
        if len(v) < 3:
            continue
        m = np.nanmedian(v, 0)
        print(f"{k[0]:14s} {k[1]:14s} {k[2]:10s} {len(v):4d} | {m[0]:5.1f} {m[1]:6.2f} {m[2]:6.2f} {m[3]:6.2f} {m[4]:5.1f} | "
              f"{np.nanmean(v[:, 5]):.3f} {np.nanmean(v[:, 6]):6.0f} {m[7]:5.0f} {m[8]:6.1f}")


if __name__ == "__main__":
    main()
