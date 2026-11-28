"""Report for tools/step0_attrib.py rows: step-0 position-error attribution and the size-confusion matrix (#117).

    python tools/step0_attrib_report.py ROWS.jsonl [...] [--md OUT.md] [--dump OUT.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission" / "teacher"))
from ghost import fastener_state as FS  # noqa: E402

F_PX = 0.5 * 360 / math.tan(math.radians(54.9) / 2)       # side-camera focal length (px); wrist 61.1 deg differs a bit


class Cam:
    def __init__(self, d):
        self.pos = np.asarray(d["pos"], float)
        self.mat = np.asarray(d["mat"], float).reshape(3, 3)
        self.f = 0.5 * 360 / math.tan(math.radians(d["fovy"]) / 2)

    def project(self, p):
        pc = (np.asarray(p, float) - self.pos) @ self.mat
        dep = -pc[2]
        return np.array([320 + self.f * pc[0] / dep, 180 - self.f * pc[1] / dep]), dep

    def ray(self, u, v):
        d = np.array([(u - 320) / self.f, -(v - 180) / self.f, -1.0])
        d /= np.linalg.norm(d)
        return self.pos.copy(), self.mat @ d


def tri(rays):
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for o, d in rays:
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    return np.linalg.solve(A, b)


def kp0_world(t, base):
    k = FS.KIT[t["kit"]]
    p = np.asarray(t["pos"], float) + base
    if k.shape == "bolt":
        p = p + (-0.75 * k.head_height) * np.asarray(t["R0"], float)
    return p


def size_of(kit: str) -> str:
    return kit.split("_m")[1].split("x")[0] if "_m" in kit else "?"


def load(paths):
    rows = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if "error" not in r and "dets" in r:
                    r["_src"] = Path(p).stem
                    rows.append(r)
    return rows


def analyse(r):
    """Per true part: final estimate error, planned?, stage attribution, size reads."""
    base = np.asarray(r["base"], float)
    tc = {v: Cam(c) for v, c in r["cams_true"].items()}
    ec = {v: Cam(c) for v, c in r["cams_est"].items()}
    truth = r["truth"]
    est = r["est"]
    tpos = {t["name"]: np.asarray(t["pos"], float) for t in truth}
    # true kp0 uv per view (true cameras)
    tuv = {}
    for t in truth:
        p = kp0_world(t, base)
        for v, c in tc.items():
            uv, dep = c.project(p)
            tuv[(t["name"], v)] = (uv, dep)

    def nearest_truth(pos, shape=None):
        c = [(float(np.linalg.norm(tpos[t["name"]][:2] - np.asarray(pos)[:2])), t["name"]) for t in truth
             if shape is None or t["shape"] == shape]
        return min(c) if c else (1e9, "")

    # planned parts: est name -> true name (nearest same shape)
    est_by = {e["name"]: e for e in est}
    planned = {}
    for g in r["plan"]:
        for role, nm in (("part", g["part"]), ("on", g.get("on") or "")):
            if nm and nm in est_by:
                e = est_by[nm]
                d, tn = nearest_truth(e["pos"], FS.KIT[e["kit"]].shape)
                planned.setdefault(tn, []).append((nm, role, d))
    out = []
    goal_parts = {g["part"] for g in r["goals_true"]} | {g["on"] for g in r["goals_true"] if g.get("on")}
    for t in truth:
        n = t["name"]
        shape = t["shape"]
        same = [(float(np.linalg.norm(np.asarray(e["pos"])[:2] - tpos[n][:2])), e) for e in est
                if FS.KIT[e["kit"]].shape == shape]
        d_near, e_near = min(same, key=lambda x: x[0]) if same else (1e9, None)
        pl = planned.get(n)
        rec = {"task": r["task"], "seed": r["seed"], "profile": r["profile"], "src": r["_src"], "name": n,
               "kit": t["kit"], "shape": shape, "cls": t["cls"], "goal": n in goal_parts, "decoy": t["decoy"],
               "near_mm": round(1000 * d_near, 1) if e_near else None,
               "near_kit": e_near["kit"] if e_near else None, "near_cls": e_near["cls"] if e_near else None,
               "planned": bool(pl), "dist_base": round(float(np.linalg.norm(tpos[n][:2])), 3)}
        for v in ("left", "right", "wrist"):
            x = t["views"].get(v)
            if x:
                rec[f"{v}_depth"] = x["depth"]
                rec[f"{v}_in"] = x["in_frac"]
                rec[f"{v}_vis"] = x["vis"]
                rec[f"{v}_bg"] = x["bg"]
                uv = tuv[(n, v)][0]
                rec[f"{v}_edge_px"] = round(float(min(uv[0], 640 - uv[0], uv[1], 360 - uv[1])), 1)
        # planned estimate's error (the one the teacher will act on)
        if pl:
            nm = pl[0][0]
            e = est_by[nm]
            rec["plan_mm"] = round(1000 * float(np.linalg.norm(np.asarray(e["pos"])[:2] - tpos[n][:2])), 1)
            rec["plan_kit"] = e["kit"]
            rec["plan_cls"] = e["cls"]
            target = e
        else:
            target = e_near if (e_near is not None and d_near < 0.2) else None
        # per-view detections of THIS part (nearest det of the same shape to the true kp0 uv)
        reads = {}
        for v in ("left", "right", "wrist"):
            if (n, v) not in tuv:
                continue
            uv, dep = tuv[(n, v)]
            cands = []
            for dd in r["dets"].get(v, []):
                if dd["kind"] != shape:
                    continue
                k0 = dd["k"][0]
                a = np.array(k0[:2]) if k0[2] >= 0.25 else np.array([(dd["xyxy"][0] + dd["xyxy"][2]) / 2,
                                                                       (dd["xyxy"][1] + dd["xyxy"][3]) / 2])
                inbox = dd["xyxy"][0] - 3 <= uv[0] <= dd["xyxy"][2] + 3 and dd["xyxy"][1] - 3 <= uv[1] <= dd["xyxy"][3] + 3
                cands.append((float(np.linalg.norm(a - uv)), inbox, dd, a))
            if cands:
                dpx, inbox, dd, a = min(cands, key=lambda x: x[0])
                mmpx = 1000 * dep / tc[v].f
                if inbox or dpx * mmpx < 25:
                    reads[v] = {"cls": dd["cls"], "conf": dd["conf"], "px": round(dpx, 1), "mm": round(dpx * mmpx, 1),
                                "a": a.tolist()}
        rec["reads"] = {v: x["cls"] for v, x in reads.items()}
        rec["read_mm"] = {v: x["mm"] for v, x in reads.items()}
        # stage attribution for the acted-on estimate
        if target is not None:
            e = target
            ew = np.asarray(e["pos"], float) + base
            rr = min(r["raw"], key=lambda x: float(np.linalg.norm(np.asarray(x["pos"]) - ew))) if r["raw"] else None
            rec["est_views"] = rr["views"] if rr else []
            rec["raw_post_mm"] = round(1000 * float(np.linalg.norm(np.asarray(rr["pos"])[:2] - ew[:2])), 1) if rr else None
            # whose detection is each cluster view?
            owners = {}
            if rr:
                for v, uvv in (rr.get("uv") or {}).items():
                    best = min(((float(np.linalg.norm(np.asarray(uvv) - tuv[(t2["name"], v)][0])), t2["name"]) for t2 in truth
                                if (t2["name"], v) in tuv), default=(1e9, ""))
                    owners[v] = (best[1], round(best[0], 1))
                rec["owners"] = {v: o[0] for v, o in owners.items()}
                rec["owner_px"] = {v: o[1] for v, o in owners.items()}
                # re-triangulate the cluster anchors with the TRUE cameras (isolates calibration) when >= 2 views
                if len(rr["uv"]) >= 2:
                    try:
                        p_true = tri([tc[v].ray(*rr["uv"][v]) for v in rr["uv"]])
                        p_est = tri([ec[v].ray(*rr["uv"][v]) if v in ec else tc[v].ray(*rr["uv"][v]) for v in rr["uv"]])
                        k0 = kp0_world(t, base)
                        rec["tri_true_mm"] = round(1000 * float(np.linalg.norm(p_true[:2] - k0[:2])), 1)
                        rec["tri_est_mm"] = round(1000 * float(np.linalg.norm(p_est[:2] - k0[:2])), 1)
                    except np.linalg.LinAlgError:
                        pass
        out.append(rec)
    return out


def stage(p) -> str:
    """First failing stage for an estimate >= 20 mm off."""
    if "owners" not in p:
        return "no estimate"
    own = p["owners"]
    if any(o != p["name"] for o in own.values()):
        return "association: cluster holds another part's detection" if len(own) >= 2 else "single view: another part's detection"
    if len(own) == 1:
        v = next(iter(own))
        return f"single view ({v}) plane intersect"
    if p.get("raw_post_mm") is not None and p["raw_post_mm"] > 15:
        return "post-processing (Estimator: snap/along/merge)"
    if p.get("tri_true_mm") is not None and p.get("tri_est_mm") is not None:
        if p["tri_true_mm"] < 12 and p["tri_est_mm"] >= 20:
            return "camera calibration"
        if p["tri_true_mm"] >= 20:
            return "2D keypoints (anchor off) / triangulation"
    return "pose model (kp->origin, z prior)"


def pct(xs, q):
    return float(np.percentile(xs, q)) if xs else float("nan")


def tab(lines, title, rows, key, pred_bad=lambda p: p["plan_mm"] >= 40):
    lines.append(f"\n### {title}\n")
    lines.append("| bin | n planned | median mm | p90 mm | >=40 mm | share |")
    lines.append("|---|---|---|---|---|---|")
    g = defaultdict(list)
    for p in rows:
        g[key(p)].append(p)
    for k in sorted(g, key=str):
        xs = [p["plan_mm"] for p in g[k]]
        nb = sum(pred_bad(p) for p in g[k])
        lines.append(f"| {k} | {len(xs)} | {np.median(xs):.1f} | {pct(xs, 90):.1f} | {nb} | {100 * nb / len(xs):.1f}% |")


def report(rows) -> str:
    parts = [p for r in rows for p in analyse(r)]
    L = []
    srcs = Counter(r["_src"] for r in rows)
    L.append(f"rows {len(rows)} ({dict(srcs)}), true parts {len(parts)}")
    for src in sorted(srcs):
        P = [p for p in parts if p["src"] == src]
        G = [p for p in P if p["goal"] and p["planned"] and p.get("plan_mm") is not None]
        L.append(f"\n## {src}\n")
        reps = [r for r in rows if r["_src"] == src]
        bad_rep = set()
        for p in G:
            if p["plan_mm"] >= 40:
                bad_rep.add((p["task"], p["seed"], p["profile"]))
        L.append(f"reps {len(reps)}; goal parts planned {len(G)}; planned goal part >= 40 mm off: "
                 f"{sum(p['plan_mm'] >= 40 for p in G)} parts in {len(bad_rep)} reps ({100 * len(bad_rep) / max(1, len(reps)):.1f}% of reps); "
                 f">= 20 mm: {sum(p['plan_mm'] >= 20 for p in G)}")
        for prof in ("public", "eval"):
            xs = [p["plan_mm"] for p in G if p["profile"] == prof]
            if xs:
                nrep = len({(r["task"], r["seed"]) for r in reps if r["profile"] == prof})
                nb = len({(p["task"], p["seed"]) for p in G if p["profile"] == prof and p["plan_mm"] >= 40})
                L.append(f"- {prof}: n={len(xs)} median {np.median(xs):.1f} mm, p90 {pct(xs, 90):.1f}, >=40 mm {sum(x >= 40 for x in xs)}"
                         f" ({nb}/{nrep} reps = {100 * nb / max(1, nrep):.1f}%)")
        tab(L, "planned goal part error by kit / pose", G, lambda p: f"{p['kit']}/{p['cls']}")
        tab(L, "by profile", G, lambda p: p["profile"])
        tab(L, "by views used", G, lambda p: "+".join(p.get("est_views") or []) or "-")
        tab(L, "by distance from the robot base (m)", G, lambda p: f"{min(int(p['dist_base'] / 0.1), 9) / 10:.1f}")
        tab(L, "by nearer side-camera depth (m)", G,
            lambda p: f"{min(int(min(p.get('left_depth', 9), p.get('right_depth', 9)) / 0.1), 12) / 10:.1f}")
        tab(L, "by min side-camera visibility (ray-cast)", G,
            lambda p: f"{min(p.get('left_vis', 0), p.get('right_vis', 0)):.1f}")
        tab(L, "by in-image (both side cams fully in)", G,
            lambda p: "both in" if min(p.get("left_in", 0), p.get("right_in", 0)) >= 1 else
            ("one partly out" if max(p.get("left_in", 0), p.get("right_in", 0)) >= 1 else "both partly out"))
        tab(L, "by side views where THIS part has a detection", G,
            lambda p: "+".join(sorted(v for v in p["reads"] if v != "wrist")) or "none")
        tab(L, "by side-view class agreement", G,
            lambda p: ("agree" if p["reads"].get("left") == p["reads"].get("right") else "DISAGREE")
            if "left" in p["reads"] and "right" in p["reads"] else "<2 side reads")
        B = [p for p in G if p["plan_mm"] >= 20]
        L.append(f"\n### stage of the first failure, planned goal parts >= 20 mm off (n={len(B)})\n")
        L.append("| stage | n >=20 | n >=40 | median mm |")
        L.append("|---|---|---|---|")
        sc = defaultdict(list)
        for p in B:
            sc[stage(p)].append(p["plan_mm"])
        for k, xs in sorted(sc.items(), key=lambda kv: -len(kv[1])):
            L.append(f"| {k} | {len(xs)} | {sum(x >= 40 for x in xs)} | {np.median(xs):.1f} |")
        # detail of the >=40 mm cases
        L.append("\n<details><summary>>= 40 mm cases</summary>\n")
        for p in sorted(B, key=lambda p: -p["plan_mm"]):
            if p["plan_mm"] < 40:
                continue
            L.append(f"- {p['task']} s{p['seed']} {p['profile']} {p['kit']}/{p['cls']} -> {p.get('plan_kit')}/{p.get('plan_cls')} "
                     f"{p['plan_mm']} mm; views {p.get('est_views')} owners {p.get('owners')} owner_px {p.get('owner_px')} "
                     f"reads {p['reads']} read_mm {p['read_mm']} tri_true {p.get('tri_true_mm')} tri_est {p.get('tri_est_mm')} "
                     f"post {p.get('raw_post_mm')} vis L{p.get('left_vis')} R{p.get('right_vis')} in L{p.get('left_in')} R{p.get('right_in')} "
                     f"stage: {stage(p)}")
        L.append("\n</details>\n")
        # ---- B. size confusion (nuts and washers, and bolts), every true part with an estimate within 30 mm
        L.append("\n### size confusion: true kit -> read kit (nearest same-shape estimate within 30 mm)\n")
        for shape in ("nut", "washer", "bolt"):
            S = [p for p in P if p["shape"] == shape]
            kits = sorted({p["kit"] for p in S}, key=lambda k: int(size_of(k)))
            L.append(f"\n**{shape}** (rows: true; cols: read; 'miss' = no same-shape estimate within 30 mm)\n")
            cols = kits + ["miss"]
            L.append("| true \\ read | " + " | ".join(size_of(c) if c != "miss" else c for c in cols) + " | n | wrong % |")
            L.append("|---" * (len(cols) + 3) + "|")
            for k in kits:
                c = Counter((p["near_kit"] if p["near_mm"] is not None and p["near_mm"] <= 30 else "miss") for p in S if p["kit"] == k)
                n = sum(c.values())
                wrong = sum(v for kk, v in c.items() if kk not in (k, "miss"))
                L.append(f"| {size_of(k)} | " + " | ".join(str(c.get(x, 0)) for x in cols) + f" | {n} | {100 * wrong / max(1, n - c.get('miss', 0)):.1f}% |")
        # size errors by distance / profile for small nuts
        L.append("\n### nut size read wrong, by distance from base and profile (estimate within 30 mm)\n")
        L.append("| kit | profile | dist bin | n | wrong | read as smaller | read as larger | goal parts wrong |")
        L.append("|---|---|---|---|---|---|---|---|")
        g = defaultdict(list)
        for p in P:
            if p["shape"] in ("nut", "washer") and p["near_mm"] is not None and p["near_mm"] <= 30:
                g[(p["kit"], p["profile"], f"{min(int(p['dist_base'] / 0.15), 6) * 0.15:.2f}")].append(p)
        for k in sorted(g, key=lambda k: (k[0][:3], int(size_of(k[0])), k[1], k[2])):
            xs = g[k]
            w = [p for p in xs if p["near_kit"] != p["kit"]]
            sm = sum(int(size_of(p["near_kit"])) < int(size_of(p["kit"])) for p in w)
            L.append(f"| {k[0]} | {k[1]} | {k[2]} | {len(xs)} | {len(w)} | {sm} | {len(w) - sm} | {sum(p['goal'] for p in w)} |")
        # per-view detector class vs truth (side views): is it the detector or the association?
        L.append("\n### per-view detector size reads for nuts/washers (side cams + wrist)\n")
        L.append("| kit | view | n reads | right | smaller | larger | median bg gray |")
        L.append("|---|---|---|---|---|---|---|")
        g = defaultdict(list)
        for p in P:
            if p["shape"] in ("nut", "washer"):
                for v, c in p["reads"].items():
                    g[(p["kit"], v)].append((c, p.get(f"{v}_bg")))
        for k in sorted(g, key=lambda k: (k[0][:3], int(size_of(k[0])), k[1])):
            xs = g[k]
            ok = sum(c == k[0] for c, _ in xs)
            sm = sum(c != k[0] and int(size_of(c)) < int(size_of(k[0])) for c, _ in xs)
            bgs = [b for _, b in xs if b is not None]
            L.append(f"| {k[0]} | {k[1]} | {len(xs)} | {ok} | {sm} | {len(xs) - ok - sm} | {np.median(bgs) if bgs else float('nan'):.0f} |")
        # goal parts read at the wrong size (what the plan sees)
        GW = [p for p in P if p["goal"] and p["near_mm"] is not None and p["near_mm"] <= 30 and p["near_kit"] != p["kit"]]
        L.append(f"\ngoal parts read at the wrong size: {len(GW)} parts in {len({(p['task'], p['seed'], p['profile']) for p in GW})} reps "
                 f"of {len(reps)} ({100 * len({(p['task'], p['seed'], p['profile']) for p in GW}) / max(1, len(reps)):.1f}%); "
                 + ", ".join(f"{a}->{b}: {c}" for (a, b), c in Counter((p['kit'], p['near_kit']) for p in GW).most_common(12)))
        GM = [p for p in P if p["goal"] and (p["near_mm"] is None or p["near_mm"] > 30)]
        L.append(f"goal parts with no same-shape estimate within 30 mm: {len(GM)} in {len({(p['task'], p['seed'], p['profile']) for p in GM})} reps; "
                 + ", ".join(f"{a}: {c}" for a, c in Counter(f"{p['kit']}/{p['cls']}" for p in GM).most_common(10)))
        GNP = [p for p in P if p["goal"] and not p["planned"]]
        L.append(f"goal parts not in the plan (nearest-truth mapping of planned parts): {len(GNP)} in "
                 f"{len({(p['task'], p['seed'], p['profile']) for p in GNP})} reps")
    return "\n".join(L), parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", nargs="+")
    ap.add_argument("--md", default="")
    ap.add_argument("--dump", default="")
    a = ap.parse_args()
    rows = load(a.rows)
    text, parts = report(rows)
    print(text)
    if a.md:
        Path(a.md).write_text(text + "\n")
    if a.dump:
        Path(a.dump).write_text(json.dumps(parts, default=str))


if __name__ == "__main__":
    main()
