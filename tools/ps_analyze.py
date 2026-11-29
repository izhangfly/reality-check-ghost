"""Analyse the placement-precision / speed sweep rows (tools/ps_trace.py rows from tools/modal_eval_packed.py).

    python tools/ps_analyze.py --cam cam.jsonl --truth truth.jsonl --out DIR

Writes DIR/report.md, DIR/tables.json, DIR/placements.csv (one line per goal part: final error vs tolerance, limiting
measure, error components), DIR/episodes.csv (one line per episode: steps per phase class, wait classes).

Score per completed rep = 70 + Q * (5 + 10 log2(1200 / steps)); contest total = (tray + b&n + 1.5 * sum(hidden)) / 8,
so with the stand-ins as the 4-task hidden proxy: 0.75 * mean(stand-ins) + 0.125 * b&n + 0.125 * tray.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

T = 1200
W = {"standin": 0.75, "bn": 0.125, "tray": 0.125}
Q_IDEAL = 0.25


def qfun(err: float, tol: float) -> float:
    ideal = Q_IDEAL * tol
    if err <= ideal:
        return 1.0
    if err >= tol:
        return 0.0
    return (tol - err) / (tol - ideal)


def bonus(steps: float) -> float:
    return max(0.0, 10.0 * math.log2(T / max(steps, 1.0)))


def load(path: str) -> list[dict]:
    rows = []
    for p in path.split(","):
        if not p:
            continue
        for ln in Path(p).read_text().splitlines():
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def form_of(task: str) -> str:
    m = re.match(r"p[12]_\d\d_(.*)", task)
    return m.group(1) if m else task


def family_of(task: str) -> str:
    f = form_of(task)
    if task == "bolt_and_nut_to_fixture":
        return "b&n"
    if task == "bolt_to_tray":
        return "tray(public)"
    for pre in ("tray_bolt", "tray_nut", "tray_washer", "bore_bolt", "hex_nut", "over_washer", "through_bolt",
                "onbolt_washer", "stand_bolt", "sort_", "size_", "multi2o", "multi2"):
        if f.startswith(pre):
            return pre.rstrip("_")
    return "cov:" + re.sub(r"_(m\d+x?\d*|m\d+)$", "", f)


def group_of(task: str) -> str:
    return "bn" if task == "bolt_and_nut_to_fixture" else "tray" if task == "bolt_to_tray" else "standin"


def kind(ph: str) -> str:
    return ph.partition(":")[0]


# ------------------------------------------------------------------------------------------------ speed
FREE = {"approach", "carry", "lift", "start", "rescan", "relook", "verify"}
CLASS = {"approach": "approach", "descend": "descend", "close": "close/grasp", "lift": "lift", "carry": "carry",
         "lower": "place(lower/insert)", "insert": "place(lower/insert)", "press": "place(lower/insert)",
         "release": "release", "centre": "centre/probe/push", "probe": "centre/probe/push",
         "push": "centre/probe/push", "laydown": "laydown", "relook": "look", "rescan": "look", "verify": "look",
         "redetect": "look", "done": "home/park", "start": "home/park", "none": "home/park"}
STILL_Q, LIM_DQ, LIM_V = 3, 470, 480            # 1e-4 rad; 1e-4 rad; mm/s (flange cap 0.50, clamp 0.05 rad)


def speed_row(r: dict) -> dict | None:
    ps = r.get("ps") or {}
    if not ps.get("ph"):
        return None
    names = ps["phase_names"]
    ph, dq, lag, lagmm, vcm, g = (ps[k] for k in ("ph", "dq", "lag", "lagmm", "vcm", "g"))
    n = len(ph)
    hints = ps.get("hints") or []
    look_steps = set()
    for s, ev, _p in hints:
        if ev in ("hover", "verify", "place_pre"):
            look_steps.update(range(int(s), int(s) + 13))
    out = Counter()
    wasted = 0.0                 # step-equivalents below the binding limit in free-space motion
    attempts = Counter()
    last_ph = None
    retry_steps = 0
    seen_release = defaultdict(int)
    for i in range(n):
        nm = names[ph[i]]
        k, _, part = nm.partition(":")
        cls = CLASS.get(k, "other:" + k)
        if nm != last_ph:
            if k == "approach":
                attempts[part] += 1
            last_ph = nm
        if attempts[part] >= 2 and k not in ("done", "start", "none", "verify", "release"):
            retry_steps += 1
        still = dq[i] <= STILL_Q
        gchg = i > 0 and g[i] != g[i - 1]
        gwait = False
        if still:
            # a gripper wait: the pads are still moving after a gripper command (open/close within 12 steps)
            gwait = any(g[j] != g[j - 1] for j in range(max(1, i - 12), i + 1)) and k in ("close", "release", "lift",
                                                                                          "descend", "lower",
                                                                                          "insert", "centre")
        if still:
            if i in look_steps:
                sub = "still:look"
            elif gwait:
                sub = "still:gripper"
            elif lagmm[i] > 100 or lag[i] > 8:        # > 1 mm / 0.0008 rad behind its command
                sub = "still:servo-wait"
            else:
                sub = "still:other"
        else:
            util = max(dq[i] / 500.0, vcm[i] / 500.0)
            sub = "move:limit" if (dq[i] >= LIM_DQ or vcm[i] >= LIM_V) else ("move:slow" if util < 0.9 else "move:near")
            if k in FREE and sub != "move:limit" and not gchg:
                wasted += max(0.0, 1.0 - min(util, 1.0))
        out[("class", cls)] += 1
        out[("sub", sub)] += 1
        out[("kind_sub", cls, sub)] += 1
    res = {"steps": n, "retry_steps": retry_steps, "wasted_ramp_steps": round(wasted, 1)}
    for (t, *rest), v in out.items():
        res["|".join([t, *rest])] = v
    res["still_servo_mm_gt1"] = sum(1 for i in range(n) if dq[i] <= STILL_Q and lagmm[i] > 100)
    res["still_servo_mm_gt3"] = sum(1 for i in range(n) if dq[i] <= STILL_Q and lagmm[i] > 300)
    res["looks"] = sum(1 for _s, ev, _p in hints if ev in ("hover", "verify"))
    res["events_n"] = len(ps.get("events") or [])
    ev = ps.get("events") or []
    for key, pat in (("ev_attempt", r"attempt (\d+) state"), ("ev_round", r"round \d+ for"), ("ev_reopen", r"wd re-open"),
                     ("ev_missed", r"grasp missed"), ("ev_dropped", r"dropped|slipped out"),
                     ("ev_stalled", r"stalled"), ("ev_laydown", r"laid down"), ("ev_redetect", r"full re-detection"),
                     ("ev_touch", r"touch reads")):
        res[key] = sum(1 for e in ev if re.search(pat, e) and not (key == "ev_attempt" and e.split("attempt ")[1][0] == "1"))
    return res


# ------------------------------------------------------------------------------------------------ precision
def hold_info(r: dict) -> dict | None:
    ps = r.get("ps") or {}
    q = ps.get("qmin")
    if not q or len(q) < 6 or min(q[-5:]) < 0:
        return None
    tail = q[-5:]
    i = int(np.argmin(tail))
    j = len(q) - 5 + i
    lab = ps["qlab_names"][ps["qlab"][j]] if ps["qlab"][j] >= 0 else None
    return {"Q_end": q[-1] / 1000.0, "Q_min": tail[i] / 1000.0, "j": j, "label": lab}


def last_release(ps: dict, part: str) -> dict | None:
    rels = [x for x in (ps.get("releases") or []) if x.get("true_part") == part and x.get("final")]
    return rels[-1] if rels else None


def limiting(meas: list | None):
    if not meas:
        return None
    m = [x for x in meas if "q" in x]
    if not m:
        return None
    return min(m, key=lambda x: (x["q"], -x["err"] / max(x["tol"], 1e-9)))


def components(rel: dict, perc: list) -> dict | None:
    """xy components (mm) of final true part xy - true seat xy: seat perception, in-hand, tracking, aim, release."""
    try:
        S_true = np.array(rel["seat_true_xy_mm"][:2])
        S_est = np.array(rel["seat_est_xy_mm"][:2])
        ar = rel["at_release"]
        P_tr = np.array(ar["true_world_mm"][:2])
        P_b = np.array(ar["belief_world_mm"][:2])
        P_c = np.array(rel["belief_at_cmd_world_mm"][:2])
        P_f = np.array(rel["final"]["true_world_mm"][:2])
    except (KeyError, TypeError):
        return None
    # seat_aim = where the controller really aimed the part (its belief at the commanded flange) vs the true seat: the
    # seat estimate error AND the touch / probe / live-servo corrections the teacher adds on top of it (they cancel part
    # of it), so the two are not separable; the raw seat estimate error is reported separately.
    comp = {"seat_aim": P_c - S_true, "in_hand": P_tr - P_b, "tracking": P_b - P_c, "release": P_f - P_tr}
    total = P_f - S_true
    return {"comp": comp, "total": total, "seat_est_err": float(np.linalg.norm(S_est - S_true)), "at_release_err": float(np.linalg.norm(P_tr - S_true))}


def placements(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        ps = r.get("ps") or {}
        if not ps or "goal_final" not in ps:
            continue
        tg = {g[0]: g for g in (r.get("truth_goals") or [])}
        for gpart, meas in ps["goal_final"].items():
            kit = tg.get(gpart, [None, None, None, None])
            lim = limiting(meas)
            rel = last_release(ps, gpart)
            seat = kit[2] or ""
            seat_kind = None
            if rel and rel.get("goal"):
                seat_kind = rel["goal"].get("seat_kind")
            if seat_kind is None:
                seat_kind = (ps.get("seat_kinds") or {}).get(seat) or ("on_bolt" if kit[3] else "?")
            rec = {"task": r["task"], "form": form_of(r["task"]), "family": family_of(r["task"]), "group": group_of(r["task"]),
                   "profile": r.get("profile", "public"), "seed": r["seed"], "arm": r.get("arm", ""),
                   "success": bool(r.get("success")), "goal_part": gpart, "kit": kit[1], "seat": seat,
                   "seat_kind": seat_kind, "on": kit[3] or "", "steps": r.get("steps"), "Q_ep": r.get("quality"),
                   "limit_label": lim["label"] if lim else None, "limit_what": lim["label"].split(" ", 1)[1] if lim and " " in lim["label"] else None,
                   "limit_err": lim["err"] if lim else None, "limit_tol": lim["tol"] if lim else None,
                   "limit_unit": lim["unit"] if lim else None, "limit_q": lim["q"] if lim else None,
                   "has_release": rel is not None}
            for m in meas or []:
                w = m["label"].split(" ", 1)[-1].replace(" ", "_")
                rec[f"err_{w}"], rec[f"tol_{w}"], rec[f"q_{w}"] = m["err"], m["tol"], m["q"]
            if rel is not None:
                rec["n_release"] = sum(1 for x in ps["releases"] if x.get("true_part") == gpart)
                rec["t_r"] = rel["t_r"]
                ar = rel.get("at_release") or {}
                rec["inhand_xy_mm"] = ar.get("inhand_err_xy_mm")
                rec["inhand_rot_deg"] = ar.get("inhand_rot_deg")
                rec["inhand_z_mm"] = (ar.get("inhand_err_world_mm") or [None, None, None])[2]
                gz = (rel.get("grasp") or {}).get("inhand_err_world_mm")
                rec["inhand_z_at_grasp_mm"] = gz[2] if gz else None
                rec["seat_err_xy_mm"] = float(np.linalg.norm(rel["seat_err_xy_mm"][:2])) if rel.get("seat_err_xy_mm") else None
                rec["lag_flange_mm"] = float(np.linalg.norm(rel["lag_flange_mm"]))
                rec["lag_flange_xy_mm"] = float(np.linalg.norm(rel["lag_flange_mm"][:2]))
                mv = rel.get("moved_since_t_r_mm")
                rec["release_move_xy_mm"] = mv[0] if mv else None
                gr = rel.get("grasp") or {}
                rec["inhand_at_grasp_xy_mm"] = gr.get("inhand_err_xy_mm")
                # perception error just before the grasp: the last `close` entry of this kit before the release
                pc = [p for p in ps.get("perc", []) if p.get("phase") == "close" and p.get("true_part") == rel.get("true_part")
                      and p["step"] <= rel["t_r"]]
                if pc:
                    rec["perc_xy_mm"] = pc[-1].get("xy_mm")
                    rec["perc_axis_deg"] = pc[-1].get("axis_deg", pc[-1].get("yaw60_deg"))
                c = components(rel, ps.get("perc", []))
                if c is not None:
                    tot = c["total"]
                    rec["recon_err_xy_mm"] = float(np.linalg.norm(tot))
                    rec["pre_release_err_xy_mm"] = c["at_release_err"]
                    u = tot / (np.linalg.norm(tot) + 1e-9)
                    for k, v in c["comp"].items():
                        rec[f"c_{k}_norm"] = float(np.linalg.norm(v))
                        rec[f"c_{k}_proj"] = float(v @ u)
                        pos_tol = rec.get("tol_position")
                        if pos_tol:
                            rec[f"q_without_{k}"] = qfun(float(np.linalg.norm(tot - v)), pos_tol)
                    rec["dominant"] = max(c["comp"], key=lambda k: rec[f"c_{k}_proj"])
            out.append(rec)
    return out


def contest(rows: list[dict]) -> dict:
    g = defaultdict(list)
    for r in rows:
        g[group_of(r["task"])].append(float(r.get("points") or 0))
    means = {k: float(np.mean(v)) for k, v in g.items()}
    tot = sum(W[k] * means.get(k, 0.0) for k in W)
    return {"means": means, "n": {k: len(v) for k, v in g.items()}, "contest_total": tot}


def fmt(x, nd=2):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def md_table(head: list[str], body: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for b in body:
        out.append("| " + " | ".join(str(x) for x in b) + " |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", required=True)
    ap.add_argument("--truth", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cam = [r for r in load(a.cam) if not r.get("error")]
    errs = [r for r in load(a.cam) if r.get("error")]
    truth = [r for r in load(a.truth) if not r.get("error")] if a.truth else []
    tables: dict = {}
    rep: list[str] = []

    # ---------------- overall
    c0 = contest(cam)
    tables["overall_cam"] = c0
    rep.append("## Overall (camera, build-sub11)\n")
    succ = {k: np.mean([bool(r["success"]) for r in cam if group_of(r["task"]) == k]) for k in W}
    rep.append(md_table(["group", "n", "success", "mean pts", "weight", "contest pts"],
                        [[k, c0["n"].get(k), fmt(100 * succ[k], 1) + "%", fmt(c0["means"].get(k), 1), W[k],
                          fmt(W[k] * c0["means"].get(k, 0), 2)] for k in W]) + f"\n\ncontest total (stand-in proxy) = **{c0['contest_total']:.2f}**; {len(errs)} episodes lost to errors/disconnects\n")
    if truth:
        t0 = contest(truth)
        tables["overall_truth"] = t0
        rep.append(md_table(["group (truth)", "n", "mean pts"], [[k, t0["n"].get(k), fmt(t0["means"].get(k), 1)] for k in W]) + "\n")
        # paired camera vs truth on the same (task, seed, profile)
        tk = {(r["task"], r["seed"], r.get("profile")): r for r in truth}
        pairs = [(r, tk[(r["task"], r["seed"], r.get("profile"))]) for r in cam if (r["task"], r["seed"], r.get("profile")) in tk]
        if pairs:
            by = defaultdict(list)
            for c, t in pairs:
                by[group_of(c["task"])].append((float(t["points"]) - float(c["points"]), bool(c["success"]), bool(t["success"]),
                                                c.get("quality"), t.get("quality"), c["steps"], t["steps"]))
            body = []
            for k, v in by.items():
                body.append([k, len(v), fmt(np.mean([x[0] for x in v]), 2), fmt(100 * np.mean([x[1] for x in v]), 1),
                             fmt(100 * np.mean([x[2] for x in v]), 1),
                             fmt(np.mean([x[3] or 0 for x in v if x[1]]), 3), fmt(np.mean([x[4] or 0 for x in v if x[2]]), 3),
                             fmt(np.mean([x[5] for x in v if x[1] and x[2]]), 0), fmt(np.mean([x[6] for x in v if x[1] and x[2]]), 0)])
            rep.append("### Paired camera vs truth (same task, seed, profile)\n\n" + md_table(
                ["group", "pairs", "truth - camera pts", "cam ok %", "truth ok %", "cam Q (ok)", "truth Q (ok)", "cam steps (both ok)",
                 "truth steps (both ok)"], body) + "\n")
            tables["paired"] = {k: len(v) for k, v in by.items()}

    # ---------------- precision
    pl = placements(cam)
    pt = placements(truth) if truth else []
    fields = sorted({k for p in pl + pt for k in p})
    with (out / "placements.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for p in pl:
            w.writerow(dict(p, arm=p.get("arm") or "cam"))
        for p in pt:
            w.writerow(dict(p, arm="truth"))
    rep.append("## Precision: final placement error vs tolerance (camera)\n")
    rep.append("Per goal part, final engine measure (the success-hold Q is the minimum over the hold; this is the end of the episode).\n")
    ok = [p for p in pl if p["success"] and p["limit_q"] is not None]
    body = []
    grp = defaultdict(list)
    for p in ok:
        grp[(p["kit"], p["seat_kind"], "on-bolt" if p["on"] and not p["seat"] else "")].append(p)
    for k, v in sorted(grp.items(), key=lambda kv: -sum(1 - x["limit_q"] for x in kv[1])):
        qs = [x["limit_q"] for x in v]
        pos = [x for x in v if x.get("err_position") is not None and x.get("tol_position")]
        lab = Counter(x["limit_what"] for x in v if x["limit_q"] < 0.999).most_common(2)
        body.append([k[0], k[1] + (" " + k[2] if k[2] else ""), len(v), fmt(np.mean(qs), 3),
                     fmt(100 * np.mean([q < 0.95 for q in qs]), 0) + "%",
                     fmt(np.median([x["err_position"] for x in pos]), 2) if pos else "-",
                     fmt(np.median([x["tol_position"] for x in pos]), 2) if pos else "-",
                     fmt(np.median([x["err_position"] / x["tol_position"] for x in pos]), 2) if pos else "-",
                     ", ".join(f"{a}:{b}" for a, b in lab) or "-"])
    rep.append(md_table(["part", "seat kind", "n(ok reps)", "mean Q", "Q<0.95", "med pos err mm", "tol mm", "med err/tol", "limiting measure (Q<1)"], body) + "\n")
    tables["precision_by_part_seat"] = body

    # Q loss -> contest points. The judged Q is the minimum of the engine's measure quality over the 6 success-hold
    # samples; qmin (per step, from ps_trace) reproduces it exactly (min of the last 5 samples + the final one).
    n_by_group = Counter(group_of(r["task"]) for r in cam)
    kit_of_label = lambda lab: lab.split(" ", 1)[0] if lab else None          # noqa: E731
    seatkind_of = {}
    for p in pl:
        seatkind_of[(p["task"], p["seed"], p["profile"], p["kit"])] = p["seat_kind"]
    qloss = defaultdict(lambda: [0, 0.0, 0.0])
    for r in cam:
        hi = hold_info(r)
        if not hi or not r["success"] or float(r["quality"] or 0) > 0.999 or not r.get("steps"):
            continue
        Q = float(r["quality"])
        B5 = 5 + bonus(r["steps"])
        steady = max(0.0, 1 - max(hi["Q_end"], Q)) * B5
        trans = max(0.0, (max(hi["Q_end"], Q) - Q)) * B5
        lab = hi["label"] or "?"
        part, _, what = lab.partition(" ")
        sk = seatkind_of.get((r["task"], r["seed"], r.get("profile", "public"), part), "?")
        k = (group_of(r["task"]), what, sk)
        qloss[k][0] += 1
        qloss[k][1] += steady
        qloss[k][2] += trans
    body = []
    for k, (n_, st_, tr_) in sorted(qloss.items(), key=lambda kv: -W[kv[0][0]] * (kv[1][1] + kv[1][2]) / n_by_group[kv[0][0]]):
        g = k[0]
        body.append([g, k[1], k[2], n_, fmt(W[g] * st_ / n_by_group[g], 3), fmt(W[g] * tr_ / n_by_group[g], 3), fmt(W[g] * (st_ + tr_) / n_by_group[g], 3)])
    rep.append("### Q loss by the engine's limiting measure (contest pts = group weight x mean pts lost per rep)\n\n"
               "steady = loss if Q were the value at the end of the episode (the part's final pose); transient = extra loss because "
               "an earlier sample of the 6-step success hold was worse (the part still settling, a pad dragging it...).\n\n" + md_table(
        ["group", "limiting measure", "seat kind", "n reps", "steady", "transient", "contest pts"], body[:25]) + "\n")
    tables["qloss"] = body
    tot_steady = sum(W[k[0]] * v[1] / n_by_group[k[0]] for k, v in qloss.items())
    tot_trans = sum(W[k[0]] * v[2] / n_by_group[k[0]] for k, v in qloss.items())
    tables["qloss_total_contest"] = tot_steady + tot_trans
    rep.append(f"Total Q loss = **{tot_steady + tot_trans:.2f} contest pts** (steady {tot_steady:.2f}, transient within the hold {tot_trans:.2f}).\n")
    # when does the worst hold sample happen, relative to the pads opening
    tr_rows = []
    for r in cam:
        hi = hold_info(r)
        ps = r.get("ps") or {}
        if not hi or not r["success"] or float(r["quality"] or 0) > 0.999 or hi["Q_end"] - float(r["quality"]) < 0.05:
            continue
        rels = [x for x in ps.get("releases", []) if x.get("opened_step") is not None]
        last = rels[-1] if rels else None
        names = ps["phase_names"]
        tr_rows.append((hi["j"] - (last["opened_step"] if last else hi["j"]), kind(names[ps["ph"][min(hi["j"], len(ps["ph"]) - 1)]]),
                        hi["Q_end"] - float(r["quality"]), r["steps"] - hi["j"]))
    if tr_rows:
        rep.append(f"Transient cases: {len(tr_rows)}; worst sample is a median {np.median([t[0] for t in tr_rows]):.0f} steps after the pads opened "
                   f"({np.median([t[3] for t in tr_rows]):.0f} steps before the episode end); phase at that sample: "
                   + ", ".join(f"{a}:{b}" for a, b in Counter(t[1] for t in tr_rows).most_common(4)) +
                   f"; mean Q gap end-vs-hold {np.mean([t[2] for t in tr_rows]):.2f}.\n")

    # components
    rep.append("## Error components at the release (position-limited placements, xy)\n")
    rep.append("total = true part xy at the end - true seat xy = seat aim (seat estimate error + touch/probe corrections) + in-hand + tracking + release; "
               "'proj' = signed projection of each component on the total error direction (mm); "
               "'dQ' = Q gained if that component were zero (mean over reps with Q<0.999).\n")
    comps = ["seat_aim", "in_hand", "tracking", "release"]
    sel = [p for p in ok if p.get("limit_what") == "position" and p.get("recon_err_xy_mm") is not None and p["limit_q"] < 0.999]
    allpos = [p for p in ok if p.get("limit_what") == "position" and p.get("recon_err_xy_mm") is not None]
    rep.append(f"{len(sel)} low-Q position cases of {len(allpos)} position-limited placements. "
               f"Reconstruction vs engine position error (median |diff|): "
               f"{fmt(np.median([abs(p['recon_err_xy_mm'] - p['err_position']) for p in allpos if p.get('err_position') is not None]), 2)} mm.\n")
    body = []
    dom = Counter()
    for p in sel:
        pr = {c: p.get(f"c_{c}_proj", 0.0) for c in comps}
        dom[max(pr, key=pr.get)] += 1
    for c in comps:
        v = sel
        body.append([c, fmt(np.mean([p[f"c_{c}_norm"] for p in v]), 2) if v else "-", fmt(np.mean([p[f"c_{c}_proj"] for p in v]), 2) if v else "-",
                     fmt(np.mean([p[f"q_without_{c}"] - p["limit_q"] for p in v if f"q_without_{c}" in p]), 3) if v else "-",
                     dom[c], fmt(100 * dom[c] / max(len(sel), 1), 0) + "%"])
    rep.append(md_table(["component", "mean |v| mm", "mean proj mm", "dQ if zero", "dominant in n", "share"], body) + "\n")
    tables["components_all"] = body
    # per form family
    fam = defaultdict(list)
    for p in sel:
        fam[(p["kit"], p["seat_kind"])].append(p)
    body = []
    for k, v in sorted(fam.items(), key=lambda kv: -len(kv[1])):
        row = [k[0], k[1], len(v), fmt(np.mean([p["limit_q"] for p in v]), 2), fmt(np.mean([p["err_position"] / p["tol_position"] for p in v if p.get("tol_position")]), 2),
               fmt(np.median([p["pre_release_err_xy_mm"] for p in v]), 2), fmt(np.median([p["recon_err_xy_mm"] for p in v]), 2)]
        for c in comps:
            row.append(fmt(np.mean([p[f"c_{c}_proj"] for p in v]), 2))
        d = Counter(max(comps, key=lambda c: p.get(f"c_{c}_proj", 0.0)) for p in v)
        row.append(", ".join(f"{a}:{b}" for a, b in d.most_common(2)))
        body.append(row)
    rep.append("### by part x seat kind (mean projection per component, mm)\n\n" + md_table(
        ["part", "seat kind", "n low-Q", "mean Q", "err/tol", "err before release mm (med)", "final err mm (med)"] + comps + ["dominant"], body) + "\n")
    tables["components_by_part_seat"] = body

    # perception before grasp and in-hand
    pc = [p for p in ok if p.get("perc_xy_mm") is not None]
    if pc:
        rep.append("### (a) perception before the grasp and (b) in-hand offset (all placements with a release)\n")
        g2 = defaultdict(list)
        for p in pc:
            g2[p["kit"]].append(p)
        body = []
        for k, v in sorted(g2.items()):
            body.append([k, len(v), fmt(np.median([p["perc_xy_mm"] for p in v]), 2), fmt(np.percentile([p["perc_xy_mm"] for p in v], 90), 2),
                         fmt(np.median([p["inhand_at_grasp_xy_mm"] for p in v if p.get("inhand_at_grasp_xy_mm") is not None] or [float("nan")]), 2),
                         fmt(np.median([p["inhand_xy_mm"] for p in v if p.get("inhand_xy_mm") is not None] or [float("nan")]), 2),
                         fmt(np.percentile([p["inhand_xy_mm"] for p in v if p.get("inhand_xy_mm") is not None] or [float("nan")], 90), 2)])
        rep.append(md_table(["kit", "n", "perception xy med mm (at close)", "p90", "in-hand xy med at lift", "in-hand xy med at release", "p90"], body) + "\n")
        tables["perc_inhand"] = body
    tr = [p for p in ok if p.get("lag_flange_mm") is not None]
    if tr:
        rep.append("### (c)/(d) release disturbance and flange tracking at the release\n")
        g3 = defaultdict(list)
        for p in tr:
            g3[(p["kit"], p["seat_kind"])].append(p)
        body = []
        for k, v in sorted(g3.items()):
            rm = [p["release_move_xy_mm"] for p in v if p.get("release_move_xy_mm") is not None]
            body.append([k[0], k[1], len(v), fmt(np.median(rm), 2) if rm else "-", fmt(np.percentile(rm, 90), 2) if rm else "-",
                         fmt(np.median([p["lag_flange_mm"] for p in v]), 2), fmt(np.percentile([p["lag_flange_mm"] for p in v], 90), 2)])
        rep.append(md_table(["part", "seat kind", "n", "release move xy med mm", "p90", "flange cmd-live med mm", "p90"], body) + "\n")
        tables["release_tracking"] = body

    # ---------------- speed
    srows = []
    for r in cam:
        sr = speed_row(r)
        if sr:
            sr.update(task=r["task"], form=form_of(r["task"]), group=group_of(r["task"]), profile=r.get("profile"), seed=r["seed"],
                      success=bool(r["success"]), points=float(r["points"]), Q=r.get("quality"), arm="cam")
            srows.append(sr)
    for r in truth:
        sr = speed_row(r)
        if sr:
            sr.update(task=r["task"], form=form_of(r["task"]), group=group_of(r["task"]), profile=r.get("profile"), seed=r["seed"],
                      success=bool(r["success"]), points=float(r["points"]), Q=r.get("quality"), arm="truth")
            srows.append(sr)
    keys = sorted({k for s in srows for k in s})
    with (out / "episodes.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for s in srows:
            w.writerow(s)

    def mean(rs, k):
        return float(np.mean([s.get(k, 0) for s in rs])) if rs else float("nan")
    rep.append("## Speed: steps per completed rep by phase class\n")
    classes = ["approach", "descend", "close/grasp", "lift", "carry", "place(lower/insert)", "centre/probe/push", "release", "look", "laydown", "home/park"]
    body = []
    for gname in ("standin", "bn", "tray"):
        for arm in ("cam", "truth"):
            rs = [s for s in srows if s["group"] == gname and s["arm"] == arm and s["success"]]
            if not rs:
                continue
            body.append([gname, arm, len(rs), fmt(mean(rs, "steps"), 0)] + [fmt(mean(rs, f"class|{c}"), 1) for c in classes])
    rep.append(md_table(["group", "arm", "n ok", "steps"] + classes, body) + "\n")
    tables["speed_phase"] = body
    rep.append("### How the steps are spent (per completed rep)\n")
    subs = ["move:limit", "move:near", "move:slow", "still:look", "still:gripper", "still:servo-wait", "still:other"]
    body = []
    for gname in ("standin", "bn", "tray"):
        for arm in ("cam", "truth"):
            rs = [s for s in srows if s["group"] == gname and s["arm"] == arm and s["success"]]
            if rs:
                body.append([gname, arm, fmt(mean(rs, "steps"), 0)] + [fmt(mean(rs, f"sub|{s}"), 1) for s in subs] +
                            [fmt(mean(rs, "still_servo_mm_gt1"), 1), fmt(mean(rs, "still_servo_mm_gt3"), 1), fmt(mean(rs, "wasted_ramp_steps"), 1),
                             fmt(mean(rs, "retry_steps"), 1), fmt(mean(rs, "looks"), 1)])
    rep.append(md_table(["group", "arm", "steps"] + subs + ["still lag>1mm", "still lag>3mm", "ramp waste (step-eq, free space)", "retry-attempt steps", "looks"], body) + "\n")
    tables["speed_sub"] = body
    rep.append("Definitions: move:limit = 0.05 rad clamp or 0.48+ m/s flange; still = joint delta <= 0.0003 rad; still:look = within 12 steps of a hover/verify/place_pre look; "
               "still:gripper = pads moving after a gripper command; still:servo-wait = lag > 1 mm behind the command (arm catching up); "
               "ramp waste = sum over free-space motion steps (approach/carry/lift/look moves) of (1 - utilisation of the binding limit).\n")
    # wait steps by phase kind
    body = []
    for gname in ("standin", "bn", "tray"):
        rs = [s for s in srows if s["group"] == gname and s["arm"] == "cam" and s["success"]]
        if not rs:
            continue
        for c in classes:
            sw = mean(rs, f"kind_sub|{c}|still:servo-wait")
            ot = mean(rs, f"kind_sub|{c}|still:other")
            gw = mean(rs, f"kind_sub|{c}|still:gripper")
            lk = mean(rs, f"kind_sub|{c}|still:look")
            sl = mean(rs, f"kind_sub|{c}|move:slow")
            if sw + ot + gw + lk + sl > 0.3:
                body.append([gname, c, fmt(sw, 1), fmt(gw, 1), fmt(lk, 1), fmt(ot, 1), fmt(sl, 1)])
    rep.append("### Waiting and slow steps by phase (camera, per completed rep)\n\n" + md_table(
        ["group", "phase", "servo-wait", "gripper-wait", "look", "other still", "slow move"], body) + "\n")
    tables["speed_waits"] = body

    # slow reps
    body = []
    for gname in ("standin", "bn", "tray"):
        rs = [s for s in srows if s["group"] == gname and s["arm"] == "cam" and s["success"]]
        if len(rs) < 5:
            continue
        stp = np.array([s["steps"] for s in rs])
        for lo, hi in ((0, 200), (200, 350), (350, 600), (600, 900), (900, 1300)):
            m = [s for s in rs if lo <= s["steps"] < hi]
            if m:
                body.append([gname, f"{lo}-{hi}", len(m), fmt(mean(m, "steps"), 0), fmt(mean(m, "points"), 1), fmt(mean(m, "retry_steps"), 0),
                             fmt(mean(m, "ev_attempt"), 2), fmt(mean(m, "ev_reopen"), 2), fmt(mean(m, "ev_missed"), 2), fmt(mean(m, "ev_dropped"), 2),
                             fmt(mean(m, "looks"), 1)])
    rep.append("### Slow reps (steps bins) and loops\n\n" + md_table(
        ["group", "steps bin", "n", "mean steps", "mean pts", "retry steps", "retries/ep", "re-open/ep", "grasp missed/ep", "dropped/ep", "looks"], body) + "\n")
    tables["speed_bins"] = body

    # ---------------- truth floor of the components (controller only)
    if pt:
        okt = [p for p in pt if p["success"] and p["limit_q"] is not None]
        selt = [p for p in okt if p.get("limit_what") == "position" and p.get("recon_err_xy_mm") is not None and p["limit_q"] < 0.999]
        rep.append("## Same components on TRUTH state (controller floor; perception terms are 0)\n")
        body = []
        domt = Counter(p["dominant"] for p in selt)
        for c in comps:
            body.append([c, fmt(np.mean([p[f"c_{c}_norm"] for p in selt]), 2) if selt else "-", fmt(np.mean([p[f"c_{c}_proj"] for p in selt]), 2) if selt else "-",
                         domt[c]])
        rep.append(f"{len(selt)} low-Q position cases of {len([p for p in okt if p.get('limit_what') == 'position'])}\n\n" + md_table(
            ["component", "mean |v| mm", "mean proj mm", "dominant in n"], body) + "\n")
        tables["components_truth"] = body

    # ---------------- counterfactual fixes -> contest points
    ep_pl = defaultdict(list)
    for p in pl:
        ep_pl[(p["task"], p["seed"], p["profile"])].append(p)
    srow_cam = {(s["task"], s["seed"], s["profile"]): s for s in srows if s["arm"] == "cam"}
    ng = Counter(group_of(r["task"]) for r in cam)
    cf = defaultdict(float)             # fix -> contest pts (sum of group-weighted per-rep gains)
    cf_n = defaultdict(int)

    def add_cf(name, group, gain):
        cf[name] += W[group] * gain / ng[group]
        if gain > 1e-9:
            cf_n[name] += 1
    for r in cam:
        if not r["success"] or r.get("quality") is None:
            continue
        key = (r["task"], r["seed"], r.get("profile", "public"))
        g = group_of(r["task"])
        Q, steps = float(r["quality"]), int(r["steps"])
        gp = ep_pl.get(key, [])
        # --- precision counterfactuals: remove one position-error component
        for comp_ in comps:
            qs = []
            for p in gp:
                q_new = p["limit_q"] if p["limit_q"] is not None else 1.0
                if p.get("limit_what") == "position" and p.get(f"q_without_{comp_}") is not None:
                    # replace the position q; the other measures of the goal stay (use the second-lowest)
                    others = [p.get(k) for k in p if k.startswith("q_") and not k.startswith("q_without") and k not in ("q_position", "q_ep")
                              and isinstance(p.get(k), (int, float))]
                    q_new = min([p[f"q_without_{comp_}"]] + [o for o in others if o is not None])
                qs.append(q_new)
            if qs:
                Q_new = max(Q, min(qs))
                add_cf(f"precision: zero {comp_.replace('_', ' ')}", g, (Q_new - Q) * (5 + bonus(steps)))
        # --- precision: every limiting measure that is not a position error fixed (height / tilt / alignment)
        qs = [(1.0 if p.get("limit_what") != "position" and p["limit_q"] is not None else p["limit_q"] if p["limit_q"] is not None else 1.0) for p in gp]
        if qs:
            add_cf("precision: height/tilt/alignment measures perfect", g, (max(Q, min(qs)) - Q) * (5 + bonus(steps)))
        # --- speed counterfactuals
        s = srow_cam.get(key)
        if s and steps > 60:
            def gain(dsteps):
                dsteps = min(dsteps, steps - 60)
                return Q * 10 * math.log2(steps / (steps - dsteps)) if dsteps > 0 else 0.0
            sw = s.get("sub|still:servo-wait", 0)
            lk = s.get("sub|still:look", 0)
            gw = s.get("sub|still:gripper", 0)
            rw = s.get("wasted_ramp_steps", 0)
            rt = s.get("retry_steps", 0)
            sl = sum(s.get(f"kind_sub|{c}|move:slow", 0) for c in ("centre/probe/push", "place(lower/insert)", "descend"))
            add_cf("speed: servo-wait steps -50%", g, gain(0.5 * sw))
            add_cf("speed: servo-wait steps -100% (ceiling)", g, gain(sw))
            add_cf("speed: look steps -50%", g, gain(0.5 * lk))
            add_cf("speed: gripper waits -30%", g, gain(0.3 * gw))
            add_cf("speed: free-space ramp waste -50%", g, gain(0.5 * rw))
            add_cf("speed: retry-attempt steps removed (loops)", g, gain(rt))
            add_cf("speed: slow precision moves (centre/probe/insert/descend) -25%", g, gain(0.25 * sl))
    body = [[k, cf_n[k], fmt(v, 3)] for k, v in sorted(cf.items(), key=lambda kv: -kv[1])]
    rep.append("## Ranked counterfactual fixes (expected contest points on successful camera reps; upper bounds, not A/Bs)\n\n"
               "Precision rows recompute the engine Q (1 inside 25% of the tolerance, 0 at it) with one error component of the final position removed; "
               "speed rows remove steps and rescore 10 Q log2(steps/new steps). Contest pts = sum over groups of weight x mean gain per rep "
               "(stand-ins 0.75, b&n 0.125, tray 0.125). Failure rows are not included (see the family table).\n\n"
               + md_table(["fix (counterfactual)", "reps affected", "contest pts"], body) + "\n")
    tables["counterfactual"] = body

    # ---------------- total loss accounting vs a perfect rep at the truth teacher's median steps (Alex's reference)
    tform = defaultdict(list)
    tfam = defaultdict(list)
    for s_ in srows:
        if s_["arm"] == "truth" and s_["success"]:
            tform[s_["form"]].append(s_["steps"])
            tfam[family_of(s_["task"])].append(s_["steps"])

    def ref_steps(task):
        v = tform.get(form_of(task)) or tfam.get(family_of(task))
        return float(np.median(v)) if v else None
    acc = defaultdict(lambda: defaultdict(float))
    for r in cam:
        g = group_of(r["task"])
        rs = ref_steps(r["task"])
        if rs is None:
            continue
        ref_pts = 70 + 5 + bonus(rs)
        pts = float(r["points"])
        if r["success"]:
            Q = float(r.get("quality") or 0)
            acc[g]["Q"] += (1 - Q) * (5 + bonus(r["steps"]))
            acc[g]["speed"] += 10 * math.log2(r["steps"] / rs)
        else:
            acc[g]["fail"] += ref_pts - pts
        acc[g]["n"] += 1
    body = []
    tot = defaultdict(float)
    for g in ("standin", "bn", "tray"):
        a_ = acc[g]
        if not a_["n"]:
            continue
        row = [g, int(a_["n"])]
        for k in ("fail", "Q", "speed"):
            row.append(fmt(a_[k] / a_["n"], 2))
            tot[k] += W[g] * a_[k] / a_["n"]
        row.append(fmt((a_["fail"] + a_["Q"] + a_["speed"]) / a_["n"], 2))
        body.append(row)
    rep.append("## Loss vs a perfect rep at the truth teacher's median steps (per rep; contest pts below)\n\n" + md_table(
        ["group", "n", "fail", "Q", "speed (vs truth steps)", "total"], body) + f"\n\ncontest pts lost: fail **{tot['fail']:.2f}**, Q **{tot['Q']:.2f}**, speed vs truth **{tot['speed']:.2f}** "
        f"(speed can be negative: faster than the truth median). The truth teacher itself is the floor for speed here; "
        f"all speed counterfactuals below are changes to the controller, not to perception.\n")
    tables["loss_accounting"] = {k: v for k, v in tot.items()}

    # ---------------- util histogram of moving steps by phase class
    rep.append("### Commanded speed of moving steps (util = max(|dq|/0.05 rad, flange speed/0.5 m/s)), per completed camera rep\n")
    hist = defaultdict(lambda: np.zeros(11))
    ncam = sum(1 for r in cam if r["success"])
    cls2 = {"approach": "approach", "descend": "descend", "close": "close", "lift": "lift", "carry": "carry", "lower": "place", "insert": "place",
            "press": "place", "release": "release", "centre": "centre/probe/push", "probe": "centre/probe/push", "push": "centre/probe/push"}
    for r in cam:
        ps = r.get("ps") or {}
        if not r["success"] or not ps.get("ph"):
            continue
        names = ps["phase_names"]
        for i, pidx in enumerate(ps["ph"]):
            c = cls2.get(kind(names[pidx]))
            if c is None or ps["dq"][i] <= STILL_Q:
                continue
            util = max(ps["dq"][i] / 500.0, ps["vcm"][i] / 500.0)
            hist[c][min(int(util * 10), 10)] += 1
    body = [[c] + [fmt(x / ncam, 1) for x in h] + [fmt(h.sum() / ncam, 1)] for c, h in hist.items()]
    rep.append(md_table(["phase"] + [f"{i/10:.1f}-{(i+1)/10:.1f}" for i in range(10)] + [">=1.0", "moving steps"], body) + "\n")
    tables["util_hist"] = body

    # ---------------- seat perception by profile; tracking: stall vs servo lag
    bp = defaultdict(list)
    for p in pl:
        if p.get("seat_err_xy_mm") is not None and p["seat_kind"] in ("hole_vertical", "hex_pocket", "on_bolt"):
            bp[(p["profile"], p["seat_kind"])].append(p["seat_err_xy_mm"])
    if bp:
        rep.append("### Seat estimate error at the release (the target the teacher aims at vs the true seat, xy mm)\n")
        rep.append(md_table(["profile", "seat kind", "n", "median", "p90"], [[k[0], k[1], len(v), fmt(np.median(v), 2), fmt(np.percentile(v, 90), 2)] for k, v in sorted(bp.items())]) + "\n")
    tl = [p for p in sel if p.get("lag_flange_mm") is not None]
    if tl:
        stall = [p for p in tl if p["lag_flange_mm"] > 8]
        rep.append(f"### Tracking at the release: {len(stall)} of {len(tl)} low-Q position cases have the flange > 8 mm behind its command (a stall against contact or a still-moving arm), "
                   f"the rest {len(tl) - len(stall)} have median lag {fmt(np.median([p['lag_flange_mm'] for p in tl if p['lag_flange_mm'] <= 8]), 2)} mm.\n")
        sk = Counter((p["kit"], p["seat_kind"]) for p in stall)
        rep.append("stalled by part/seat: " + ", ".join(f"{k[0]}/{k[1]}:{v}" for k, v in sk.most_common(6)) + "\n")

    # ---------------- counterfactual per form (top contributors)
    # (precision components only; sum over reps of the family)
    fam_cf = defaultdict(lambda: defaultdict(float))
    for r in cam:
        if not r["success"] or r.get("quality") is None:
            continue
        key = (r["task"], r["seed"], r.get("profile", "public"))
        g = group_of(r["task"])
        Q, steps = float(r["quality"]), int(r["steps"])
        gp = ep_pl.get(key, [])
        for comp_ in comps:
            qs = []
            for p in gp:
                q_new = p["limit_q"] if p["limit_q"] is not None else 1.0
                if p.get("limit_what") == "position" and p.get(f"q_without_{comp_}") is not None:
                    others = [p.get(k) for k in p if k.startswith("q_") and not k.startswith("q_without") and k != "q_position" and isinstance(p.get(k), (int, float))]
                    q_new = min([p[f"q_without_{comp_}"]] + [o for o in others if o is not None])
                qs.append(q_new)
            if qs:
                fam_cf[(g, family_of(r["task"]))][comp_] += W[g] * (max(Q, min(qs)) - Q) * (5 + bonus(steps)) / ng[g]
    body = []
    for k, v in sorted(fam_cf.items(), key=lambda kv: -sum(kv[1].values())):
        body.append([k[0], k[1]] + [fmt(v[c], 3) for c in comps])
    rep.append("### Precision counterfactual per family (contest pts if that component were zero)\n\n" + md_table(
        ["group", "family"] + [c.replace("_", " ") for c in comps], body[:18]) + "\n")
    tables["precision_cf_family"] = body

    # ---------------- by family: points lost vs truth and the score decomposition
    rep.append("## Score decomposition by family (camera)\n")
    tmed = defaultdict(list)
    for s in srows:
        if s["arm"] == "truth" and s["success"]:
            tmed[s["form"]].append(s["steps"])
    fam = defaultdict(list)
    for r in cam:
        fam[(group_of(r["task"]), family_of(r["task"]))].append(r)
    body = []
    for k, v in fam.items():
        n = len(v)
        okr = [r for r in v if r["success"]]
        ref = []
        for r in okr:
            tm = tmed.get(form_of(r["task"]))
            ref.append(np.median(tm) if tm else None)
        fail = sum(max(0.0, 85.0 - float(r["points"])) for r in v if not r["success"]) / n     # lost vs an ~85 reference rep
        qloss_ = sum((1 - float(r.get("quality") or 0)) * (5 + bonus(r["steps"])) for r in okr) / n
        sp = [10 * float(r.get("quality") or 0) * math.log2(r["steps"] / rf) for r, rf in zip(okr, ref) if rf]
        body.append([k[0], k[1], n, fmt(100 * len(okr) / n, 0) + "%", fmt(np.mean([float(r["points"]) for r in v]), 1),
                     fmt(fail, 2), fmt(qloss_, 2), fmt(sum(sp) / n, 2) if sp else "-", fmt(np.mean([r["steps"] for r in okr]), 0) if okr else "-"])
    body.sort(key=lambda b: -(W[b[0]] * (float(b[5]) + float(b[6]) + (float(b[7]) if b[7] != "-" else 0)) * b[2]))
    rep.append("fail = pts lost on failed reps vs an 85-pt rep; Q = (1-Q)(5+B); speed = 10 Q log2(steps / truth-median steps of the same form), positive = slower than truth. All per rep.\n\n" + md_table(
        ["group", "family", "n", "ok", "mean pts", "fail loss", "Q loss", "speed loss vs truth", "mean steps (ok)"], body) + "\n")
    tables["family"] = body
    (out / "report.md").write_text("\n".join(rep))
    (out / "tables.json").write_text(json.dumps(tables, indent=1, default=str))
    print("\n".join(rep))


if __name__ == "__main__":
    main()
