"""Judged-like suite v1 (JLV1) and the hidden-likelihood score (HLS). Alex-owned.

The CLI lives in tools/eval_suite_fastener.py (subcommands jl-build, jl-run, jl-score, jl-retire, jl-anchor);
this module holds the logic so it can be imported without the engine:

* tagging: one factor vector per task scene (port of the coverage tagger), the rule exclusions and the cells;
* HLS: a weighted estimate of the leaderboard hidden mean from per-episode rows of stand-in tasks
  (cell targets, an IPF rake on decoy / nut_m36 inside the cells, an off-envelope down-weight, the judged
  profile mix), with a task-cluster bootstrap; paired mode for A/B;
* the judged-like public block (P1, P2) and the projected contest total;
* the final-day slice metrics (success with Wilson CIs, bright / dim, paired veto);
* eval-only phrasing generation and the eval scene profiles used by jl-build;
* the round registry and the seed scheme used by jl-run.

Inputs are public rules, engine code and our own stand-ins. The only leaderboard input is one aggregate number
per scored submission (its mean hidden score) in the anchor log; per-id hidden scores are never used.
See notes/JUDGED_LIKE_SUITE.md.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JL_DIR = ROOT / "configs" / "judged_like_v1"
PUBLIC_IDS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
P_NAME = {"bolt_to_tray": "P1", "bolt_and_nut_to_fixture": "P2"}

# ------------------------------------------------------------------ weighting (notes/JUDGED_LIKE_SUITE.md)

CELL_T = {"T1": 0.10, "S1": 0.25, "W1": 0.10, "M2": 0.28, "O2": 0.12, "K2": 0.15}
FAC_T = {"decoy": 0.45, "m36": 0.30}
TILTS = {
    "hard": {"T1": 0.06, "S1": 0.20, "W1": 0.12, "M2": 0.30, "O2": 0.14, "K2": 0.18},
    "easy": {"T1": 0.15, "S1": 0.32, "W1": 0.08, "M2": 0.27, "O2": 0.08, "K2": 0.10},
}
ENV_MULT = 0.5                       # base multiplier of a task with a part spawning outside the public envelope
ENVELOPE = {"x": (0.62, 0.92), "y_max": -0.03}
# Profile mass (judged plan: 3 public reps : 1 eval rep per task); the eval mass splits between a v4-like cell
# (eval_w20) and a ceiling cell (eval_c35). Tier C (stress / perturbations) is 0 in HLS, reported separately.
PROFILE_MASS = {"public": 0.75, "eval_w20": 0.15, "eval_c35": 0.10}
EVAL_SHARE = 0.25
IPF_ITERS = 300
WF = {"washer_over_hole", "washer_on_bolt", "bolt_through_washer"}
RULES_ALL = ("n_goals", "material", "nonlying_washer", "on_edge_bolt", "bolt_clutter", "loose_fit")
RULES_REF = ("n_goals", "material")  # what the scratchpad prototype (jl/hls.py) excluded

METRIC = re.compile(r"\bM\d{2}\b|\b\d{2} ?mm\b|\bM\d{2}x\d+", re.I)
REL = re.compile(r"\b(smaller|larger|largest|smallest|shorter|longer|bigger|biggest|thinner|thicker|wider|narrower|"
                 r"small|large|big|short|long)\b", re.I)
POS = re.compile(r"\b(nearer|nearest|closer|closest|farther|further|farthest|left|right|middle|front|back)\b", re.I)
MAT = re.compile(r"\b(steel|brass|alumin\w*|copper|zinc|chrome|black|red|blue|green|yellow|gold|silver|grey|gray|"
                 r"plastic|pla|metal|nylon)\b", re.I)


# ------------------------------------------------------------------ tagging

def kind(pid: str) -> str:
    return pid.split("_")[0]


def size(pid: str) -> int:
    m = re.search(r"m(\d+)", pid)
    return int(m.group(1)) if m else 0


def _form(g: dict, parts: dict) -> str:
    p = parts.get(g["part"], "?")
    k = kind(p)
    seat = g.get("seat", "")
    if not seat and g.get("on"):
        return "washer_on_bolt"
    if seat == "tray":
        return "tray_standing" if g.get("pose") == "standing" else f"tray_{k}"
    if seat.startswith("bore"):
        if k == "bolt":
            return "bolt_through_washer" if g.get("on") else "bolt_hole"
        return "washer_over_hole"
    if seat.startswith("hex"):
        return "nut_pocket"
    return "other:" + seat


def _own_seat(part: str, seat: str) -> bool:
    return size(part) > 0 and size(part) == size(seat)


def _scenes(d: dict):
    if "variants" in d:
        for v in d["variants"]:
            yield v, v.get("instructions", d.get("instructions", [])), len(d["variants"])
    else:
        yield d, d.get("instructions", []), 1


def _texts(instr) -> list[str]:
    return [t if isinstance(t, str) else t["text"] for t in instr]


def tag_task(d: dict) -> list[dict]:
    """One factor vector per scene (variant) of a task document. Same fields as the coverage tagger, plus
    `poses`, `clutter_parts` and `kinds` for the rule exclusions."""
    out = []
    clutter = [c["part"] for c in d.get("clutter", []) or []]
    for sc, instr, nv in _scenes(d):
        parts = {p["id"]: p["part"] for p in sc["parts"]}
        poses = {}
        for p in sc["parts"]:
            pose = p["spawn"].get("pose", "lying")
            w = {pose: 1.0} if isinstance(pose, str) else pose
            tot = sum(w.values())
            poses[p["id"]] = {k: v / tot for k, v in w.items()}
        goals = sc["goals"]
        forms = sorted(_form(g, parts) for g in goals)
        decoys = sc.get("decoys", []) or []
        goal_kinds = {kind(parts[g["part"]]) for g in goals}
        decoy_kinds = [kind(parts[x["part"]]) for x in decoys]
        same_kind = collections.Counter(kind(v) for v in parts.values())
        texts = _texts(instr)
        np_ = {}
        for g in goals:
            for k, v in poses[g["part"]].items():
                if k != "lying":
                    np_[k] = np_.get(k, 0) + v
        out.append(dict(
            n_goals=len(goals), forms="+".join(forms), form_set=forms,
            goal_parts=sorted(parts[g["part"]] for g in goals), seats=sorted(g.get("seat", "") for g in goals),
            ordered=bool(d.get("ordered", sc.get("ordered", False))), n_parts=len(parts), n_decoys=len(decoys),
            decoy_same_kind=any(k in goal_kinds for k in decoy_kinds),
            same_kind_on_table=max(same_kind.values()) > 1,
            nonlying_goal_share=round(sum(1 - poses[g["part"]].get("lying", 0) for g in goals) / max(1, len(goals)), 2),
            nonlying_poses=sorted(np_), clutter=len(clutter), variants=nv, spawn_swap=bool(d.get("spawn_swap", False)),
            n_instr=len(texts),
            metric_share=sum(bool(METRIC.search(t)) for t in texts) / max(1, len(texts)),
            rel_share=sum(bool(REL.search(t)) for t in texts) / max(1, len(texts)),
            pos_share=sum(bool(POS.search(t)) for t in texts) / max(1, len(texts)),
            when=sum(isinstance(t, dict) for t in instr),
            material=sum(bool(MAT.search(t)) for t in texts),
            off_own_seat=any(g.get("seat", "").startswith(("bore", "hex")) and kind(parts[g["part"]]) in ("bolt", "nut")
                             and not _own_seat(parts[g["part"]], g["seat"]) for g in goals),
            xy=[p["spawn"]["xy"] for p in sc["parts"]],
            jitter=[p["spawn"].get("jitter", [0, 0]) for p in sc["parts"]],
            weight=1.0 / nv,
            poses={parts[n]: v for n, v in poses.items()},
            clutter_parts=clutter,
        ))
    return out


def exclusion(t: dict, rules=RULES_ALL) -> str:
    """The first rule a scene breaks ('' when it is rule-valid). Weight 0 in HLS, dropped from JLV1 packs."""
    checks = {
        "n_goals": t["n_goals"] >= 3,                                          # RULES: 1 or 2 placements
        "material": t["material"] > 0,                                         # all parts grey PLA, never named so
        "nonlying_washer": any(kind(p) == "washer" and any(k != "lying" for k in v) for p, v in t["poses"].items()),
        "on_edge_bolt": any(kind(p) == "bolt" and "on_edge" in v for p, v in t["poses"].items()),
        "bolt_clutter": any(kind(p) == "bolt" for p in t.get("clutter_parts") or []),
        "loose_fit": bool(t["off_own_seat"]),                                  # e.g. an M24 bolt in the M30 hole
    }
    return next((r for r in rules if checks.get(r)), "")


def cell(t: dict, rules=RULES_ALL) -> str:
    if exclusion(t, rules):
        return "X"
    fs = set(t["form_set"])
    if t["n_goals"] == 1:
        if fs & WF:
            return "W1"
        if fs & {"bolt_hole", "nut_pocket"}:
            return "S1"
        return "T1"
    if fs & WF:
        return "K2"
    return "O2" if t["ordered"] else "M2"


def off_envelope(t: dict) -> bool:
    x0, x1 = ENVELOPE["x"]
    return any(x < x0 or x > x1 or y > ENVELOPE["y_max"] for x, y in t["xy"])


def has_m36(t: dict) -> bool:
    return "nut_m36" in t["goal_parts"] or "hex_m36" in t["seats"]


def scene_summary(t: dict, rules=RULES_ALL) -> dict:
    c = cell(t, rules)
    return {"cell": c, "excluded": exclusion(t, rules), "decoy": t["n_decoys"] > 0, "m36": has_m36(t),
            "off_envelope": off_envelope(t), "base_mult": 0.0 if c == "X" else (ENV_MULT if off_envelope(t) else 1.0),
            "forms": t["forms"], "ordered": t["ordered"], "n_goals": t["n_goals"]}


def load_task_docs(pack_dir: str | Path) -> dict:
    out = {}
    for f in sorted(Path(pack_dir).glob("*.json")):
        d = json.loads(f.read_text())
        if "parts" in d or "variants" in d:
            out[d.get("task_id", f.stem)] = d
    return out


def load_tags(sources) -> dict:
    """task_id -> {"set": name, "scenes": [tags...]} for (name, dir) sources."""
    out = {}
    for name, d in sources:
        for tid, doc in load_task_docs(d).items():
            out.setdefault(tid, {"set": name, "scenes": tag_task(doc)})
    return out


def default_sources() -> list[tuple[str, Path]]:
    return [("hl1", ROOT / "configs" / "fastener_tasks_hl1"), ("jl1", ROOT / "configs" / "fastener_tasks_jl1")]


# ------------------------------------------------------------------ rows

def read_rows(path: str | Path) -> list[dict]:
    p = Path(path)
    if p.suffix == ".jsonl":
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    doc = json.loads(p.read_text())
    return doc.get("episodes", doc if isinstance(doc, list) else [])


def tier_c(r: dict) -> bool:
    """Stress / perturbation rows (PR #20 layer) are robustness, never HLS."""
    return bool(float(r.get("stress") or 0.0)) or bool(r.get("perturb")) or r.get("jl_tier") == "stress"


def profile_group(r: dict) -> str:
    if r.get("profile", "public") != "eval":
        return "public"
    v = r.get("eval_variant") or ""
    return "eval_" + v if v in ("w20", "c35") else "eval"


def _mass_for(groups: set[str], eval_share: float | None) -> dict:
    """Target mass per profile group present in the rows. Legacy rows carry one undivided 'eval' group."""
    es = EVAL_SHARE if eval_share is None else eval_share
    ev = {g: m for g, m in PROFILE_MASS.items() if g != "public"}
    tot = sum(ev.values())
    out = {"public": 1 - es}
    have = [g for g in ev if g in groups]
    if "eval" in groups:
        out["eval"] = es * (1.0 if not have else sum(ev[g] for g in ev if g not in have) / tot)
    for g in have:
        out[g] = es * ev[g] / tot * (1.0 if "eval" in groups else tot / sum(ev[h] for h in have))
    return {g: m for g, m in out.items() if g in groups}


# ------------------------------------------------------------------ HLS

def _np():
    import numpy as np
    return np


def hls_rows(rows: list[dict], tags: dict, rules=RULES_ALL) -> list[dict]:
    """Annotated hidden-like rows (public tasks and tier C left out)."""
    R = []
    for r in rows:
        tid = r.get("task")
        if tid not in tags or tid in PUBLIC_IDS or tier_c(r):
            continue
        sc = tags[tid]["scenes"]
        t = sc[int(r["seed"]) % len(sc)] if len(sc) > 1 else sc[0]
        R.append(dict(task=tid, seed=int(r["seed"]), prof=profile_group(r), key=row_key(r),
                      pts=float(r.get("points") or 0.0), succ=bool(r.get("success")), set=tags[tid]["set"],
                      cell=cell(t, rules), decoy=t["n_decoys"] > 0, m36=has_m36(t), off=off_envelope(t)))
    return R


def row_key(r: dict) -> tuple:
    return (r["task"], int(r["seed"]), r.get("profile", "public"), r.get("eval_variant") or "")


def hls_weights(R: list[dict], cells=None, fac=None, env_mult=ENV_MULT, eval_share=None):
    np = _np()
    cells = cells or CELL_T
    fac = FAC_T if fac is None else fac
    ntask = collections.Counter(r["task"] for r in R)
    w = np.array([0.0 if r["cell"] == "X" else (env_mult if r["off"] else 1.0) / ntask[r["task"]] for r in R])
    feats = {("c", c): np.array([r["cell"] == c for r in R], bool) for c in cells}
    feats.update({("f", k): np.array([bool(r[k]) for r in R], bool) for k in fac})
    tgt = {("c", c): p for c, p in cells.items()}
    tgt.update({("f", k): p for k, p in fac.items()})
    for _ in range(IPF_ITERS):
        for k, m in feats.items():
            p, W, a = tgt[k], w.sum(), w[m].sum()
            if k[0] == "c":
                if a > 0:
                    w[m] *= p * W / a
            elif 0 < a < W:
                w[m] *= p * W / a
                w[~m] *= (1 - p) * W / (W - a)
    groups = {r["prof"] for r, wi in zip(R, w) if wi > 0}
    if len(groups) > 1:
        mass = _mass_for(groups, eval_share)
        for g, m in mass.items():
            sel = np.array([r["prof"] == g for r in R])
            a = w[sel].sum()
            if a > 0:
                w[sel] *= m / a
    s = w.sum()
    return w / s if s > 0 else w, feats


def hls(rows: list[dict], tags: dict, *, cells=None, fac=None, env_mult=ENV_MULT, eval_share=None,
        rules=RULES_ALL, B=2000, seed=0) -> dict:
    """HLS with a 90% task-cluster bootstrap CI and its ESS. Rows: per-episode dicts (task, seed, profile, points,
    success[, eval_variant]). Tags: load_tags()."""
    np = _np()
    cells = cells or CELL_T
    R = hls_rows(rows, tags, rules)
    if not R:
        return {"n": 0}
    w, feats = hls_weights(R, cells, fac, env_mult, eval_share)
    y = np.array([r["pts"] for r in R])
    s = np.array([r["succ"] for r in R], float)
    est = float(w @ y)
    ess = 1.0 / float((w ** 2).sum())
    tasks = sorted({r["task"] for r in R})
    idx = collections.defaultdict(list)
    for i, r in enumerate(R):
        idx[r["task"]].append(i)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(B):
        ii = np.concatenate([idx[t] for t in rng.choice(tasks, len(tasks))])
        ww = w[ii]
        if ww.sum() > 0:
            bs.append(float(ww @ y[ii] / ww.sum()))
    lo, hi = np.percentile(bs, [5, 95])
    per_cell = {}
    for c in cells:
        m = feats[("c", c)]
        per_cell[c] = {"hls": round(float(w[m] @ y[m] / max(w[m].sum(), 1e-12)), 1) if w[m].sum() > 0 else None,
                       "n": int(m.sum()), "mass": round(float(w[m].sum()), 3)}
    per_prof = {}
    for g in sorted({r["prof"] for r in R}):
        m = np.array([r["prof"] == g for r in R])
        per_prof[g] = {"hls": round(float(w[m] @ y[m] / max(w[m].sum(), 1e-12)), 1), "n": int(m.sum()),
                       "raw": round(float(y[m].mean()), 1)}
    per_set = {}
    for st in sorted({r["set"] for r in R}):
        m = np.array([r["set"] == st for r in R])
        per_set[st] = {"hls": round(float(w[m] @ y[m] / max(w[m].sum(), 1e-12)), 1) if w[m].sum() > 0 else None,
                       "n": int(m.sum()), "mass": round(float(w[m].sum()), 3)}
    return dict(n=len(R), raw=round(float(y.mean()), 1), hls=round(est, 1), ci90=[round(float(lo), 1), round(float(hi), 1)],
                ess=round(ess), succ=round(float(w @ s), 3), cells=per_cell, profiles=per_prof, sets=per_set,
                n_excl=int(sum(r["cell"] == "X" for r in R)), n_off=int(sum(r["off"] for r in R)),
                n_tasks=len(tasks), _R=R, _w=w)


# ------------------------------------------------------------------ public block, projected total

def public_block(rows: list[dict], B=2000, seed=0) -> dict:
    """Judged-like P1 / P2: 0.75 public : 0.25 eval (eval 0.6 w20 / 0.4 c35); variants (seed % 2 on P1) equal."""
    np = _np()
    out = {}
    rng = np.random.default_rng(seed)
    for tid in PUBLIC_IDS:
        rs = [r for r in rows if r.get("task") == tid and not tier_c(r) and r.get("jl_tier") != "final"]
        if not rs:
            continue
        nvar = 2 if tid == "bolt_to_tray" else 1
        cells = collections.defaultdict(list)
        for r in rs:
            cells[(profile_group(r), int(r["seed"]) % nvar)].append(float(r.get("points") or 0.0))
        mass = _mass_for({g for g, _ in cells}, None)

        def est(cs, mass=mass, nvar=nvar):
            tot = wsum = 0.0
            for g, m in mass.items():
                vs = [np.mean(cs[(g, v)]) for v in range(nvar) if cs.get((g, v))]
                if vs:
                    tot += m * float(np.mean(vs))
                    wsum += m
            return tot / wsum if wsum else float("nan")
        e = est(cells)
        bs = []
        for _ in range(B):
            bs.append(est({k: list(rng.choice(v, len(v))) for k, v in cells.items()}))
        lo, hi = np.percentile(bs, [5, 95])
        out[P_NAME[tid]] = {"mean": round(e, 1), "ci90": [round(float(lo), 1), round(float(hi), 1)], "n": len(rs),
                            "raw": round(float(np.mean([float(r.get("points") or 0) for r in rs])), 1),
                            "succ": round(float(np.mean([bool(r.get("success")) for r in rs])), 3),
                            "profiles": dict(collections.Counter(profile_group(r) for r in rs))}
    return out


def projected_total(p1: float, p2: float, h: float) -> float:
    return (p1 + p2 + 6.0 * h) / 8.0


# ------------------------------------------------------------------ final-day slice

def wilson(k: int, n: int, z: float = 1.6449) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def final_slice(rows: list[dict]) -> dict:
    rs = [r for r in rows if r.get("jl_tier") == "final"]
    if not rs:
        return {}
    out = {}

    def block(sel):
        k, n = sum(bool(r.get("success")) for r in sel), len(sel)
        pts = [float(r.get("points") or 0) for r in sel]
        return {"succ": round(k / n, 3) if n else None, "wilson90": wilson(k, n), "n": n,
                "pts": round(sum(pts) / n, 1) if n else None}
    for tid in PUBLIC_IDS:
        sel = [r for r in rs if r["task"] == tid]
        if sel:
            out[P_NAME[tid]] = block(sel)
    out["pooled"] = block(rs)
    for v in ("realcell_bright", "realcell_dim"):
        sel = [r for r in rs if r.get("eval_variant") == v]
        if sel:
            out[v] = block(sel)
    return out


# ------------------------------------------------------------------ paired mode

def paired(rows_a: list[dict], rows_b: list[dict], tags: dict, B=2000, seed=1, **kw) -> dict:
    """B minus A on the rows both arms ran (same task, seed, profile, eval variant). Weights from arm A's
    scoring; task-cluster bootstrap for dHLS, rep bootstrap for dP1 / dP2, combined for dTotal."""
    np = _np()
    out = {}
    ka = {row_key(r): r for r in rows_a}
    kb = {row_key(r): r for r in rows_b}
    common = [k for k in kb if k in ka]
    A = [ka[k] for k in common]
    Bv = [kb[k] for k in common]
    out["n_common"] = len(common)
    ra = hls(A, tags, B=10, **kw)
    if ra.get("n"):
        Ra, w = ra["_R"], ra["_w"]
        pos = {r["key"]: i for i, r in enumerate(Ra)}
        yb = np.zeros(len(Ra))
        for r in Bv:
            if row_key(r) in pos:
                yb[pos[row_key(r)]] = float(r.get("points") or 0.0)
        ya = np.array([r["pts"] for r in Ra])
        d = yb - ya
        tasks = sorted({r["task"] for r in Ra})
        idx = collections.defaultdict(list)
        for i, r in enumerate(Ra):
            idx[r["task"]].append(i)
    else:
        tasks = []
    pub = {}
    for tid in PUBLIC_IDS:
        pk = [k for k in common if k[0] == tid and not tier_c(ka[k]) and ka[k].get("jl_tier") != "final"]
        if pk:
            pub[P_NAME[tid]] = np.array([float(kb[k].get("points") or 0) - float(ka[k].get("points") or 0) for k in pk])
    fin = [k for k in common if ka[k].get("jl_tier") == "final"]
    dfin = np.array([float(bool(kb[k].get("success"))) - float(bool(ka[k].get("success"))) for k in fin])
    rng = np.random.default_rng(seed)
    bh, bp, bt, bf = [], collections.defaultdict(list), [], []
    dh = float(w @ d) if tasks else None
    for _ in range(B):
        h = None
        if tasks:
            ii = np.concatenate([idx[t] for t in rng.choice(tasks, len(tasks))])
            h = float(w[ii] @ d[ii] / w[ii].sum()) if w[ii].sum() > 0 else 0.0
            bh.append(h)
        ps = {}
        for name, v in pub.items():
            ps[name] = float(rng.choice(v, len(v)).mean())
            bp[name].append(ps[name])
        if h is not None and len(ps) == 2:
            bt.append(projected_total(ps["P1"], ps["P2"], h))
        if len(dfin):
            bf.append(float(rng.choice(dfin, len(dfin)).mean()))

    def ci(v):
        return [round(float(np.percentile(v, 5)), 1), round(float(np.percentile(v, 95)), 1)] if v else None
    if tasks:
        out["dHLS"] = {"d": round(dh, 1), "ci90": ci(bh), "n": len(Ra), "tasks": len(tasks)}
    for name, v in pub.items():
        out["d" + name] = {"d": round(float(v.mean()), 1), "ci90": ci(bp[name]), "n": len(v)}
    if tasks and len(pub) == 2:
        out["dTotal"] = {"d": round(projected_total(float(pub["P1"].mean()), float(pub["P2"].mean()), dh), 1),
                         "ci90": ci(bt)}
    if len(dfin):
        lo, hi = np.percentile(bf, [5, 95])
        out["dFinalSucc"] = {"d": round(float(dfin.mean()), 3), "ci90": [round(float(lo), 3), round(float(hi), 3)],
                             "n": len(dfin)}
    # decision rule (promote B over A): all three must hold
    c1 = bool(out.get("dHLS") and out["dHLS"]["ci90"][0] > 0)
    c2 = (out["dP2"]["d"] > -5.0) if "dP2" in out else None
    if "dFinalSucc" in out:
        f = out["dFinalSucc"]
        c3 = not (f["d"] < -0.10 and f["ci90"][1] < 0)
    else:
        c3 = None
    out["decision"] = {"dHLS_lo_gt_0": c1, "dP2_gt_-5": c2, "final_slice_no_veto": c3,
                       "promote": bool(c1 and c2 is True and c3 is True),
                       "unchecked": [n for n, v in (("dP2", c2), ("final_slice", c3)) if v is None]}
    return out


# ------------------------------------------------------------------ seeds, rounds

def h32(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], "big") & 0x7FFFFFFF


def hfull(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode()).digest(), "big")


def rep_seed(round_: str, task: str, rep: int, nvar: int = 1, prefix: str = "jlv1") -> int:
    """seed = sha256("jlv1|round|task|rep")[:4] & 0x7fffffff; with variants, the low residue is set to rep % nvar
    so each task's reps cover its variants evenly (the engine plays variant = seed % count)."""
    s = h32(f"{prefix}|{round_}|{task}|{rep}")
    if nvar > 1:
        s = s - s % nvar + rep % nvar
    return s


def eval_reps(round_: str, task: str, n: int, k: int) -> list[int]:
    return sorted(range(n), key=lambda i: hfull(f"eval|{round_}|{task}|{i}"))[:k]


def eval_variant(round_: str, task: str) -> str:
    return "w20" if hfull(f"var|{round_}|{task}") % 10 < 6 else "c35"


def rounds_path() -> Path:
    return JL_DIR / "rounds.jsonl"


def load_rounds() -> dict:
    """round -> latest row (append-only registry; the last row of a round wins)."""
    out = {}
    p = rounds_path()
    if p.is_file():
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["round"]] = r
    return out


def append_round(row: dict) -> None:
    p = rounds_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def used_seeds(dirs, skip_prefix: str = "") -> set[int]:
    out = set()
    for d in dirs:
        for f in sorted(Path(d).glob("*.jsonl")):
            if skip_prefix and f.name.startswith(skip_prefix):
                continue
            for line in f.read_text().splitlines():
                if '"seed"' not in line:
                    continue
                try:
                    out.add(int(json.loads(line)["seed"]))
                except Exception:  # noqa: BLE001
                    continue
    return out


# ------------------------------------------------------------------ eval-only phrasings

BORE_REL = {"bore_m16": ["the smallest hole", "the narrowest hole"], "bore_m24": ["the middle hole", "the mid-sized hole"],
            "bore_m30": ["the largest hole", "the widest hole"]}


def _refs(pid: str, name: str, parts: dict, metric: bool = False) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """Unconditional and conditional (nearest:<id>:tray|robot) references to one part."""
    k = kind(pid)
    same = sorted([(size(p), n) for n, p in parts.items() if kind(p) == k])
    word = k
    cond = []
    if len(same) == 1:
        refs = [f"the {word}"]
    elif len({s for s, _ in same}) < len(same):
        refs = []                                            # two of one size: only position can name it
    else:
        rank = [n for _, n in same].index(name)
        if len(same) == 2:
            refs = ([f"the smaller {word}", f"the smaller of the two {word}s"] + ([f"the shorter {word}"] if k == "bolt" else [])
                    if rank == 0 else
                    [f"the larger {word}", f"the bigger {word}"] + ([f"the longer {word}"] if k == "bolt" else []))
        else:
            refs = ([f"the smallest {word}"] if rank == 0 else [f"the largest {word}", f"the biggest {word}"]
                    if rank == len(same) - 1 else [f"the middle-sized {word}"])
        cond = [(f"the {word} nearer the tray", [f"nearest:{name}:tray"]),
                (f"the {word} nearest the robot", [f"nearest:{name}:robot"])]
    if metric and size(pid):
        refs = refs + [f"the M{size(pid)} {word}"]
    return refs, cond


def _clause(g: dict, parts: dict, pref: str, rng: random.Random, metric: bool, goals: list[dict]) -> str:
    seat = g.get("seat", "")
    f = _form(g, parts)
    if f == "bolt_hole":
        s = rng.choice(["its matching hole", "the hole that matches its size", "its hole", "the hole of its size"])
        v = rng.choice(["Insert {p} into {s}", "Put {p} in {s}", "Seat {p} in {s}", "Place {p} head up in {s}",
                        "Drop {p} into {s}"])
    elif f == "nut_pocket":
        s = rng.choice(["its matching hex pocket", "the hex pocket that matches its size", "its hex pocket",
                        "the pocket of its size"])
        v = rng.choice(["Seat {p} in {s}", "Put {p} in {s}", "Place {p} flat in {s}", "Press {p} into {s}",
                        "Fit {p} into {s}"])
    elif f == "tray_standing":
        s = "the tray"
        v = rng.choice(["Stand {p} on its head in {s}", "Put {p} upright in {s}, head down", "Set {p} head down in {s}",
                        "Place {p} standing on its head in {s}"])
    elif f.startswith("tray_"):
        s = "the tray"
        v = rng.choice(["Put {p} in {s}", "Move {p} to {s}", "Drop {p} into {s}", "Set {p} down in {s}",
                        "Leave {p} in {s}", "Carry {p} over to {s}"])
    elif f == "washer_over_hole":
        through = [x for x in goals if x.get("on") == g["part"]]
        opts = list(BORE_REL.get(seat, []))
        if through:
            opts += ["the hole that matches the bolt", "the hole the bolt fits"]
        if metric or not opts:
            opts += [f"the M{size(seat)} hole"]
        s = rng.choice(opts)
        v = rng.choice(["Lay {p} flat over {s}", "Put {p} over {s}", "Place {p} on top of {s}", "Center {p} over {s}"])
    elif f == "washer_on_bolt":
        s = rng.choice(["the standing bolt", "the upright bolt", "the bolt standing on its head"])
        v = rng.choice(["Slide {p} down onto {s}", "Put {p} on {s}", "Drop {p} over {s}", "Thread {p} over the shank of {s}"])
    elif f == "bolt_through_washer":
        s = rng.choice(["its matching hole", "the hole that matches its size", "its hole"])
        v = rng.choice(["Insert {p} through the washer into {s}", "Push {p} through the washer and into {s}",
                        "Put {p} through the washer into {s}"])
    else:
        raise ValueError(f"no phrasing for form {f}")
    return v.format(p=pref, s=s)


def _lc(s: str) -> str:
    return s[0].lower() + s[1:]


def _sentence(clauses: list[str], ordered: bool, rng: random.Random) -> str:
    if len(clauses) == 1:
        return clauses[0] + "."
    a, b = clauses
    if ordered:
        t = rng.choice(["{A}, then {b}.", "First {a}, then {b}.", "{A} first, then {b}.", "{A}; after that, {b}."])
    else:
        t = rng.choice(["{A}, then {b}.", "{A} and {b}.", "{A}; also {b}.", "{A}, and then {b}."])
    return t.format(A=a, a=_lc(a), b=_lc(b))


def phrase_pool(scene: dict, ordered: bool, seed: str, n: int = 8, metric_max: int = 0, avoid=(), n_cond: int = 2) -> list:
    """n phrasings for one scene: by kind / size (relative) and, conditioned, by position; the first unconditional;
    at most `metric_max` phrasings with an M-number (a washer's seat may be named by size). Returns [] when no
    unconditional reference exists (two goal parts of the same kind and size)."""
    rng = random.Random(seed)
    parts = {p["id"]: p["part"] for p in scene["parts"]}
    goals = list(scene["goals"])
    # a washer stack reads washer-first; order of the remaining goals as written (ordered keeps it)
    if not ordered:
        goals.sort(key=lambda g: 0 if g.get("seat", "").startswith("bore") and kind(parts[g["part"]]) == "washer" else 1)
    refs = {}
    for g in goals:
        u, c = _refs(parts[g["part"]], g["part"], parts)
        if not u:
            return []
        refs[g["part"]] = (u, c)
    avoid = {a.strip() for a in avoid}
    out, texts, n_metric = [], set(), 0
    tries = 0
    want_cond = n_cond if any(refs[g["part"]][1] for g in goals) else 0
    while len(out) < n and tries < 400:
        tries += 1
        use_metric = n_metric < metric_max and len(out) >= 1 and rng.random() < 0.3
        use_cond = (not use_metric and len(out) >= 1 and sum(isinstance(x, dict) for x in out) < want_cond
                    and rng.random() < 0.4)
        when = []
        clauses = []
        for g in goals:
            u, c = refs[g["part"]]
            if use_metric:
                u = _refs(parts[g["part"]], g["part"], parts, metric=True)[0][-1:]
            if use_cond and c and not when:
                ref, w = rng.choice(c)
                when = w
            else:
                ref = rng.choice(u)
            clauses.append(_clause(g, parts, ref, rng, use_metric, goals))
        if not ordered and len(clauses) == 2 and rng.random() < 0.4 and not any(
                g.get("on") for g in goals) and not any(_form(g, parts) == "washer_over_hole" for g in goals):
            clauses.reverse()
        text = _sentence(clauses, ordered, rng)
        if text in texts or text in avoid or MAT.search(text):
            continue
        if bool(METRIC.search(text)) and not use_metric:
            continue
        texts.add(text)
        n_metric += bool(METRIC.search(text))
        out.append({"text": text, "when": when} if when else text)
    return out


# ------------------------------------------------------------------ profiles

ROOMS = ["workshop", "office", "industrial_bay", "real_cell"]
CLUTTER_EVAL = ["nut_m12", "nut_m20", "washer_m16", "washer_m20", "washer_m33"]


def profile_template(name: str) -> dict:
    base = {"profile": "eval", "table_tint": 0.09, "fixture_shade": 0.09, "part_shade": 0.06, "sky_rotation": True,
            "rooms": list(ROOMS)}
    if name == "eval_w20":
        return dict(base, light={"azimuth_deg": 50, "elevation_deg": [48, 80], "intensity": [0.75, 1.25],
                                 "kelvin": [4300, 7200], "ambient": [0.85, 1.15]},
                    camera_jitter={"pos_m": 0.025, "rot_deg": 2.5}, fixture_pose={"xy_m": 0.06, "yaw_deg": 20},
                    clutter={"max": 3, "touching": True})
    if name == "eval_c35":
        return dict(base, light={"azimuth_deg": 50, "elevation_deg": [48, 80], "intensity": [0.65, 1.35],
                                 "kelvin": [4000, 7500], "ambient": [0.85, 1.15]},
                    camera_jitter={"pos_m": 0.04, "rot_deg": 3.0}, fixture_pose={"xy_m": 0.06, "yaw_deg": 35},
                    clutter={"max": 4, "touching": True})
    real = {"profile": "eval", "table_tint": 0.06, "fixture_shade": 0.06, "part_shade": 0.04, "sky_rotation": True,
            "rooms": ["real_cell"], "fixture_pose": {"xy_m": 0.0, "yaw_deg": 0.0},
            "camera_jitter": {"pos_m": 0.03, "rot_deg": 3.0}, "clutter": {"max": 1, "touching": False}}
    if name == "realcell_bright":
        return dict(real, light={"azimuth_deg": 35, "elevation_deg": [55, 78], "intensity": [1.15, 1.45],
                                 "kelvin": [5800, 7000], "ambient": [1.0, 1.2]})
    if name == "realcell_dim":
        return dict(real, light={"azimuth_deg": 35, "elevation_deg": [55, 78], "intensity": [0.55, 0.8],
                                 "kelvin": [3200, 4300], "ambient": [0.7, 0.9]})
    raise ValueError(name)


def clutter_for(doc: dict, pool=CLUTTER_EVAL, cap: int = 4) -> list[dict]:
    """Eval clutter for a task: no part of a kind the task's own parts have (it would make 'the nut' / 'the smaller
    washer' ambiguous), never a bolt, at most 4 (engine CLUTTER_MAX)."""
    kinds = {kind(p["part"]) for sc, _i, _n in _scenes(doc) for p in sc["parts"]}
    own = {c["part"] for c in doc.get("clutter", []) or []}
    ok = [p for p in pool if kind(p) not in kinds and kind(p) != "bolt" and p not in own]
    if len(ok) > cap:
        ok = sorted(ok, key=lambda p: hfull(f"clutter|{doc.get('task_id')}|{p}"))[:cap]
        ok = [p for p in pool if p in ok]
    return [{"part": p} for p in ok]


def eval_instructions(doc: dict, n: int = 8) -> dict:
    """Eval-only phrasing pools for a task: {task_id: pool} or {task_id#i: pool} per variant."""
    tid = doc["task_id"]
    out = {}
    ordered = bool(doc.get("ordered", False))
    if "variants" in doc:
        for i, v in enumerate(doc["variants"]):
            pool = phrase_pool(v, ordered, f"evalphr|{tid}|{i}", n, 0, _texts(v.get("instructions", doc.get("instructions", []))))
            if pool:
                out[f"{tid}#{i}"] = pool
    else:
        pool = phrase_pool(doc, ordered, f"evalphr|{tid}", n, 0, _texts(doc.get("instructions", [])))
        if pool:
            out[tid] = pool
    return out


# ------------------------------------------------------------------ jl-build

def load_manifest(path: str | Path | None = None) -> dict:
    return json.loads(Path(path or JL_DIR / "manifest.json").read_text())


def public_docs(engine_dir: str | Path) -> dict:
    d = Path(engine_dir) / "rc_engine" / "assets" / "tasks"
    return {doc["task_id"]: doc for doc in (json.loads(f.read_text()) for f in sorted(d.glob("*.json")))}


def build_suite(engine_dir: str | Path, manifest: str | Path | None = None) -> dict:
    """Pack dirs (one mounted eval profile each) + meta/cells.json. Returns a summary."""
    import shutil
    man = load_manifest(manifest)
    docs, dropped, files = {}, {}, {}
    for src in man["sources"]:
        for f in sorted((ROOT / src["dir"]).glob("*.json")):
            doc = json.loads(f.read_text())
            if "parts" not in doc and "variants" not in doc:
                continue
            tid = doc.get("task_id", f.stem)
            ex = next((e for e in (exclusion(t) for t in tag_task(doc)) if e), "")
            if ex:
                dropped[tid] = ex
                continue
            if tid in docs:
                raise ValueError(f"duplicate task id {tid} across sources")
            docs[tid] = (src["set"], doc)
            files[tid] = f
    pub = public_docs(engine_dir)
    instr, clut = {}, {}
    for tid, (_s, doc) in list(docs.items()) + [(k, ("public", v)) for k, v in pub.items()]:
        instr.update(eval_instructions(doc))
        c = clutter_for(doc)
        if c:
            clut[tid] = c
    cells = {}
    for tid, (st, doc) in docs.items():
        scenes = tag_task(doc)
        cells[tid] = {"set": st, "variants": len(scenes), "cell": cell(scenes[0]),
                      "scenes": [scene_summary(t) for t in scenes]}
    for tid, doc in pub.items():
        cells[tid] = {"set": "public", "variants": len(doc.get("variants") or [doc]), "cell": "P",
                      "scenes": [scene_summary(t) for t in tag_task(doc)]}
    out = {}
    for name, spec in man["packs"].items():
        d = JL_DIR / spec["dir"]
        if d.exists():
            shutil.rmtree(d)
        (d / "profiles").mkdir(parents=True)
        (d / "meta").mkdir()
        prof = json.loads((JL_DIR / spec["profile"]).read_text())
        prof["profile"] = "eval"
        if spec.get("tasks", True):
            for tid, f in files.items():
                shutil.copyfile(f, d / f"{tid}.json")
            prof["instructions"] = instr
            prof["clutter_parts"] = clut
        (d / "profiles" / "eval.json").write_text(json.dumps(prof, indent=1) + "\n")
        (d / "meta" / "cells.json").write_text(json.dumps(
            {"suite": man["suite"], "pack": name, "dropped": dropped,
             "tasks": cells if spec.get("tasks", True) else {k: v for k, v in cells.items() if v["set"] == "public"}},
            indent=1) + "\n")
        out[name] = {"dir": str(d.relative_to(ROOT)), "tasks": len(files) if spec.get("tasks", True) else 0,
                     "eval_instructions": len(instr) if spec.get("tasks", True) else 0}
    counts = collections.Counter((v["set"], v["cell"]) for v in cells.values())
    return {"packs": out, "dropped": dropped, "cells": {f"{a}:{b}": n for (a, b), n in sorted(counts.items())}}


def validate_pack(pack: str | Path, seeds: int = 4) -> dict:
    """Engine check of one built pack (run in its own interpreter: the eval profile is process-global): load every
    task, mount the eval profile, draw `seeds` episodes per task under eval and public (layout, clutter, eval
    phrasings and their conditions)."""
    import os
    sys_path = [str(ROOT), str(ROOT / "tools")]
    import sys
    for p in sys_path:
        if p not in sys.path:
            sys.path.insert(0, p)
    from tools.fastener_pack import register_pack
    ids = register_pack(pack)
    from rc_engine.tasks import tabletop, variation
    variation.load_eval_profile(pack)
    meta = json.loads((Path(pack) / "meta" / "cells.json").read_text())
    errs = {}
    n = 0
    for tid in list(ids) + list(PUBLIC_IDS):
        try:
            env = tabletop.TabletopEnv(tid)
            for s in range(seeds):
                seed = h32(f"validate|{tid}|{s}")
                env._use_variant(env.task_def.variant_index(seed))
                for prof in ("eval", "public"):
                    env._draw_episode(seed, prof)
                    n += 1
        except Exception as exc:  # noqa: BLE001
            errs[tid] = f"{type(exc).__name__}: {exc}"
    return {"pack": str(pack), "tasks": len(ids) + len(PUBLIC_IDS), "draws": n, "errors": errs,
            "engine": os.environ.get("RC_ENGINE", ""), "in_meta": len(meta["tasks"])}


# ------------------------------------------------------------------ jl-run planning

def _quick_pick(round_: str, cells_meta: dict, per_cell: int) -> list[str]:
    by = collections.defaultdict(list)
    for tid, v in cells_meta.items():
        if v["set"] != "public" and v["cell"] != "X":
            by[v["cell"]].append(tid)
    out = []
    for c, tids in sorted(by.items()):
        def key(t):
            sc = cells_meta[t]["scenes"][0]
            return (sc["off_envelope"], hfull(f"quick|{round_}|{t}"))
        if c in ("M2", "S1"):
            jl = sorted([t for t in tids if cells_meta[t]["set"] == "jl1"], key=key)[: per_cell // 2]
            rest = sorted([t for t in tids if t not in jl], key=key)[: per_cell - len(jl)]
            out += jl + rest
        else:
            out += sorted(tids, key=key)[:per_cell]
    return out


def plan_round(round_: str, tier: str, man: dict) -> list[dict]:
    """Job rows {task, seed, profile, pack, eval_variant, set, jl_tier} for one round (the same for every arm)."""
    jobs = []
    pub_reps = man["reps"]["public"][tier]
    if tier == "final":
        share = man["final"]["bright_share"]
        for tid in PUBLIC_IDS:
            nvar = 2 if tid == "bolt_to_tray" else 1
            order = sorted(range(pub_reps), key=lambda i: hfull(f"light|{round_}|{tid}|{i}"))
            bright = set(order[: round(share * pub_reps)])
            for i in range(pub_reps):
                v = "realcell_bright" if i in bright else "realcell_dim"
                jobs.append({"task": tid, "seed": rep_seed(round_, tid, i, nvar, "jlv1final"), "profile": "eval",
                             "pack": v, "eval_variant": v, "set": "public", "jl_tier": "final"})
        return jobs
    cm = json.loads((JL_DIR / man["packs"]["w20"]["dir"] / "meta" / "cells.json").read_text())["tasks"]
    if tier == "quick":
        tids = _quick_pick(round_, cm, man["quick_per_cell"])
    else:
        tids = sorted(t for t, v in cm.items() if v["set"] != "public" and v["cell"] != "X")
    n = man["reps"]["hidden_like"]
    for tid in tids:
        nvar = cm[tid]["variants"]
        ev = set(eval_reps(round_, tid, n, 1))
        var = eval_variant(round_, tid)
        for i in range(n):
            e = i in ev
            jobs.append({"task": tid, "seed": rep_seed(round_, tid, i, nvar), "profile": "eval" if e else "public",
                         "pack": var if e else "w20", "eval_variant": var if e else "", "set": cm[tid]["set"],
                         "jl_tier": tier})
    for tid in PUBLIC_IDS:
        nvar = 2 if tid == "bolt_to_tray" else 1
        k = pub_reps // 4
        ev = eval_reps(round_, tid, pub_reps, k)
        w20 = set(sorted(ev, key=lambda i: hfull(f"var|{round_}|{tid}|{i}"))[: round(0.6 * k)])
        for i in range(pub_reps):
            e = i in ev
            v = ("w20" if i in w20 else "c35") if e else ""
            jobs.append({"task": tid, "seed": rep_seed(round_, tid, i, nvar), "profile": "eval" if e else "public",
                         "pack": v or "w20", "eval_variant": v, "set": "public", "jl_tier": tier})
    return jobs


def first_look_round(rounds: dict) -> str:
    """The first select round that ran jl1 tasks (quick / full): jl1 counts as unseen there only."""
    sel = sorted((r for r in rounds.values() if r.get("purpose") == "select" and r.get("tier") in ("quick", "full")),
                 key=lambda r: r.get("created_utc", ""))
    return sel[0]["round"] if sel else ""


def labels_for(rows: list[dict]) -> dict:
    rounds = load_rounds()
    fl = first_look_round(rounds)
    rs = {r.get("round") for r in rows if r.get("round")}
    return {"hl1": "stand-in / training-type", "public": "public tasks (seen)",
            "jl1": "jl1 first look" if rs and rs <= {fl} else "stand-in / training-type (jl1 seen before)"}


# ------------------------------------------------------------------ jl-run execution

MODAL_BIN = "/home/deploy/robotics_hack/.venv/bin/modal"
SUITE_FILES = ["tools/eval_suite_fastener.py", "tools/eval_suite_modal.py", "tools/judged_like.py"]
STAGE_TOP_IGNORE = {".git", "results", "notes", ".venv", "runs", "outputs", "data", "weights", ".board"}
STAGE_IGNORE = ("__pycache__", "*.pyc", "*.mp4", ".cache", ".DS_Store")


def stage_repo(repo: Path, dest: Path) -> Path:
    """A copy of the arm's tree with this suite's code and packs laid over it, so every arm runs the same suite and
    nothing writes into a tree while Modal uploads it."""
    import shutil
    if dest.exists():
        shutil.rmtree(dest)
    deep = shutil.ignore_patterns(*STAGE_IGNORE)

    def ignore(src, names):          # top-level only for the data dirs: rc/data is a package
        out = set(deep(src, names))
        if Path(src).resolve() == repo.resolve():
            out |= STAGE_TOP_IGNORE & set(names)
        return out
    shutil.copytree(repo, dest, ignore=ignore, symlinks=False)
    for f in SUITE_FILES:
        (dest / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / f, dest / f)
    tgt = dest / "configs" / "judged_like_v1"
    if tgt.exists():
        shutil.rmtree(tgt)
    shutil.copytree(JL_DIR, tgt, ignore=shutil.ignore_patterns("jobs"))
    return dest


def run_round(round_: str, arm: str, tier: str, engine: str, *, repo: str = "", weights: str = "", cfg: str = "",
              purpose: str = "select", gpu: str = "RTX-PRO-6000,L40S", modal_profile: str = "", state: str = "perception",
              results_dir: str = "/home/deploy/team/results", hl_runs: str = "/home/deploy/team/hl_runs",
              perturb: str = "", dry_run: bool = False, gpus: int = 4, procs: int = 12) -> dict:
    import os
    import shutil
    import subprocess
    import time as _t
    man = load_manifest()
    rounds = load_rounds()
    row = rounds.get(round_)
    if row is not None:
        if row.get("tier") != tier:
            raise SystemExit(f"round {round_} is tier {row.get('tier')}, not {tier}")
        if row.get("retired") and row.get("purpose") == "select" and arm not in row.get("arms", []):
            raise SystemExit(f"round {round_} is a retired select round: start a new round for new arms")
        if row.get("engine") and row["engine"] != engine:
            raise SystemExit(f"round {round_} ran on engine {row['engine']}; all arms of a round share one engine")
    jobs = plan_round(round_, tier, man)
    prefix = f"jlv1_{round_}_"
    seen = used_seeds([results_dir, hl_runs], skip_prefix=prefix)
    clash = sorted({j["seed"] for j in jobs} & seen)
    if clash:
        raise SystemExit(f"{len(clash)} seed(s) of round {round_} already appear in {results_dir} or {hl_runs} "
                         f"(e.g. {clash[:3]}): pick another round name")
    by_pack = collections.defaultdict(list)
    for j in jobs:
        by_pack[j["pack"]].append(j)
    if tier == "final" and not perturb:
        perturb = man["final"]["perturb"]      # needs the PR #20 perturbation layer in the arm's tree
    if perturb == "none":
        perturb = ""
    plan = {"round": round_, "arm": arm, "tier": tier, "jobs": len(jobs),
            "packs": {k: len(v) for k, v in by_pack.items()},
            "profiles": dict(collections.Counter(j["profile"] + (":" + j["eval_variant"] if j["eval_variant"] else "")
                                                 for j in jobs)),
            "tasks": len({j["task"] for j in jobs})}
    if dry_run:
        return plan
    now = _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime())
    new = dict(row or {"round": round_, "purpose": purpose, "arms": [], "tier": tier, "engine": engine,
                       "created_utc": now, "retired": False})
    if arm not in new["arms"]:
        new["arms"] = list(new["arms"]) + [arm]
    new["updated_utc"] = now
    append_round(new)
    stage = stage_repo(Path(repo or ROOT).resolve(), Path(f"/tmp/jlv1-stage/{round_}_{arm}"))
    jdir = stage / "configs" / "judged_like_v1" / "jobs"
    jdir.mkdir(parents=True, exist_ok=True)
    logs = Path("/tmp/jlv1-logs")
    logs.mkdir(exist_ok=True)
    procs_ = {}
    env = dict(os.environ, RC_ENGINE=str(Path(engine).resolve()), RC_MODAL_GPU=gpu, RC_MODAL_GPUS=str(gpus),
               RC_MODAL_PROCS=str(procs))
    if weights:
        env["RC_WEIGHTS_DIR"] = str(Path(weights).resolve())
    if modal_profile:
        env["MODAL_PROFILE"] = modal_profile
    for pack, js in by_pack.items():
        jf = jdir / f"{round_}_{arm}_{pack}.json"
        jf.write_text(json.dumps([[j["task"], j["seed"], j["profile"]] for j in js]))
        out = Path(results_dir) / f"{prefix}{arm}__{pack}.json"
        cmd = [MODAL_BIN, "run", "tools/eval_suite_modal.py", "--state", state,
               "--pack", f"configs/judged_like_v1/{man['packs'][pack]['dir']}",
               "--jobs", str(jf.relative_to(stage)), "--out", str(out)]
        if cfg:
            cmd += ["--cfg", cfg]
        if perturb and tier == "final":
            cmd += ["--perturb", perturb]
        e = dict(env, RC_MODAL_APP=f"jlv1-{round_}-{arm}-{pack}"[:60])
        procs_[pack] = (cmd, e, logs / f"{round_}_{arm}_{pack}.log", out)
    running = {}
    for pack, (cmd, e, log, _out) in procs_.items():
        running[pack] = [subprocess.Popen(cmd, cwd=stage, env=e, stdout=log.open("w"), stderr=subprocess.STDOUT), 0]
        print(f"[jl-run] {pack}: {len(by_pack[pack])} jobs -> {log}", flush=True)
    while running:
        _t.sleep(20)
        for pack in list(running):
            p, tries = running[pack]
            if p.poll() is None:
                continue
            cmd, e, log, _out = procs_[pack]
            if "rate limit exceeded" in log.read_text().lower() and tries < 30:
                _t.sleep(20 + hfull(f"{pack}{tries}") % 40)
                running[pack] = [subprocess.Popen(cmd, cwd=stage, env=e, stdout=log.open("w"),
                                                  stderr=subprocess.STDOUT), tries + 1]
                continue
            print(f"[jl-run] {pack} exited {p.returncode} ({log})", flush=True)
            del running[pack]
    merged = merge_round(round_, arm, jobs, results_dir)
    shutil.rmtree(stage, ignore_errors=True)
    return dict(plan, merged=str(merged))


def merge_round(round_: str, arm: str, jobs: list[dict], results_dir: str) -> Path:
    ann = {(j["pack"], j["task"], int(j["seed"]), j["profile"]): j for j in jobs}
    rows = []
    for pack in sorted({j["pack"] for j in jobs}):
        f = Path(results_dir) / f"jlv1_{round_}_{arm}__{pack}.jsonl"
        if not f.is_file():
            continue
        for r in read_rows(f):
            j = ann.get((pack, r["task"], int(r["seed"]), r.get("profile", "public")))
            if j is None:
                continue
            r.update({k: j[k] for k in ("pack", "eval_variant", "set", "jl_tier")}, round=round_, arm=arm)
            rows.append(r)
    out = Path(results_dir) / f"jlv1_{round_}_{arm}.jsonl"
    out.write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
    return out
