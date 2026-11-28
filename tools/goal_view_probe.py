"""Offline go/no-go for the goal-view parser (submission/teacher/ghost/goal_views.py), step 0 only (no episode).

For each (task, seed, profile) job: reset the engine, build the judged request (step-0 views + goal views), run the
package's perception Estimator at step 0 (its live plan, as on the camera path), then the goal-view parse and the
cross-check. Rows compare both plans with the task's true goals: part identity (the right part, not a decoy or a
phantom), size (kit) and seat.

    python tools/goal_view_probe.py --pack configs/fastener_tasks_hl1 --limit 2             # local
    modal run tools/goal_view_probe.py --pack configs/fastener_tasks_hl1 --out /tmp/gv.jsonl  # Modal fan-out
    python tools/goal_view_probe.py --report /tmp/gv.jsonl

Engine RC_ENGINE, weights RC_WEIGHTS_DIR (det_real_v3), MUJOCO_GL as usual.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "tools"), str(ROOT / "submission" / "teacher"),
           str(ROOT / "submission" / "teacher" / "ghost" / "perception")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_S: dict = {}


def _init(pack: str) -> None:
    import eval_suite_fastener as s
    s.init_worker("perception", pack, False)
    _S["s"] = s
    _S["pack"] = pack


def _truth(env) -> dict:
    import numpy as np
    s = _S["s"]
    parts = s._truth_parts_obs(env)
    goals = [{"part": g.part, "seat": g.seat or "", "on": g.on or "", "pose": getattr(g, "pose", "") or "",
              "kit": env._parts[g.part].part.part_id if g.part in env._parts else ""} for g in env.task.goals]
    on_table = {n: v for n, v in parts.items() if v[1][2] > -0.3}
    return {"parts": on_table, "goals": goals, "ordered": bool(env.task.ordered),
            "decoys": [d.part for d in (*(env.task.decoys or ()), *getattr(env, "_clutter_decoys", ()))],
            "np": np}


def _name_map(est, truth: dict) -> dict:
    """perceived name -> (true name, true kit, xy mm) of the nearest true part (obs frame)."""
    import numpy as np
    out = {}
    st = est._out(est.state)
    for n, p in st.parts.items():
        best = min(truth["parts"].items(), key=lambda kv: float(np.linalg.norm(np.asarray(kv[1][1][:2]) - p.pos[:2])),
                   default=None)
        if best is None:
            out[n] = ("", "", 1e9)
            continue
        d = 1000 * float(np.linalg.norm(np.asarray(best[1][1][:2]) - p.pos[:2]))
        out[n] = (best[0] if d < 40 else "", best[1][0], round(d, 1))
    return out


def _score(goals, parts, nm: dict, truth: dict) -> dict:
    """Plan vs truth: exact goal set, part identity, size."""
    tg = {(g["part"], g["seat"], g["on"]) for g in truth["goals"]}
    tparts = {g["part"] for g in truth["goals"]}
    tkit = {g["part"]: g["kit"] for g in truth["goals"]}
    mapped, kit_ok, part_ok = set(), True, True
    planned_true = set()
    for g in goals:
        tn = nm.get(g.part, ("", "", 0))[0]
        on = nm.get(g.on, ("", "", 0))[0] if g.on else ""
        mapped.add((tn, g.seat or "", on))
        planned_true.add(tn)
        if tn not in tparts:
            part_ok = False
        elif parts[g.part].kit_id != tkit.get(tn):
            kit_ok = False
    return {"exact": mapped == tg, "parts_ok": part_ok and planned_true >= tparts, "kits_ok": kit_ok,
            "n": len(goals), "goals": sorted([list(x) for x in mapped])}


def run_job(job) -> dict:
    task, seed, profile = job[0], int(job[1]), (job[2] if len(job) > 2 else "public")
    s = _S["s"]
    m = s._S["mod"]
    cell = m._W["cell"]
    t0 = time.time()
    row = {"task": task, "seed": seed, "profile": profile, "pack": _S["pack"]}
    try:
        from dataclasses import replace

        from rc.common.types import obs_to_envelope
        env = cell._get(task)
        env.profile = profile
        obs = cell.reset(task, seed)
        env_d = obs_to_envelope(obs, f"{task}-{seed}-p", cameras=("wrist", "left", "right"), goal_camera="goal")
        env_d["step"] = 0
        from ghost import goal_views as GV
        from ghost.perception import Estimator
        est = Estimator()
        t1 = time.perf_counter()
        est.update(env_d, 0)
        row["live_ms"] = round(1000 * (time.perf_counter() - t1), 1)
        truth = _truth(env)
        truth.pop("np")
        nm = _name_map(est, truth)
        live_goals = [replace(g) for g in est.state.goals]
        live_parts = dict(est.state.parts)
        row["instruction"] = str(env_d.get("instruction") or "")
        row["truth"] = truth
        row["seen"] = {n: {"kit": p.kit_id, "cls": p.cls(), "conf": round(float(p.confidence), 3), "true": nm[n][0],
                           "true_kit": nm[n][1], "xy_mm": nm[n][2]} for n, p in live_parts.items()}
        row["live"] = _score(live_goals, live_parts, nm, truth)
        row["live_plan"] = [(g.part, g.seat, g.on) for g in live_goals]
        gv = GV.parse(env_d, est)
        row["gv"] = {k: v for k, v in (gv or {}).items()}
        if gv is not None:
            goals, kits, notes = GV.cross_check(live_goals, bool(est.state.ordered), live_parts, est.state.seats, gv,
                                                est.FS)
            parts = {n: (replace(p, kit_id=kits[n]) if n in kits else p) for n, p in live_parts.items()}
            row["gv_plan"] = [(g.part, g.seat, g.on) for g in goals]
            row["gv_notes"] = notes
            row["xc"] = _score(goals, parts, nm, truth)
            # fallback quality on its own: what the goal views alone would plan
            fb, fkits, fnotes = GV.cross_check([], False, live_parts, est.state.seats, gv, est.FS)
            fparts = {n: (replace(p, kit_id=fkits[n]) if n in fkits else p) for n, p in live_parts.items()}
            row["fb"] = _score(fb, fparts, nm, truth)
            row["fb_notes"] = fnotes
        # moved/still accuracy per perceived part, filled/empty per seat
        tparts = {g["part"] for g in truth["goals"]}
        tseats = {g["seat"] for g in truth["goals"] if g["seat"] and g["seat"] != "tray"}
        if gv is not None:
            row["part_cls"] = [{"name": n, "goal": nm[n][0] in tparts, "real": bool(nm[n][0]), "moved": x["moved"],
                                "still": x["still"], "fr": {v: y["frac"] for v, y in x["views"].items()}}
                               for n, x in gv["parts"].items()]
            row["seat_cls"] = [{"seat": sid, "goal": sid in tseats, "filled": x["filled"], "empty": x["empty"],
                                "fr": {v: y["frac"] for v, y in x["views"].items()}} for sid, x in gv["seats"].items()]
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["trace"] = traceback.format_exc()[-2000:]
    row["wall_s"] = round(time.time() - t0, 1)
    return row


# ------------------------------------------------------------------ report

IDENT = ("decoy_picked", "wrong_size_id", "plan_on_bad_detections", "target_kit_absent", "phantom_or_wrong_instance",
         "kit_confusion", "goal_part_not_detected", "wrong_seat")


def _fail_rows(fp: str) -> list[dict]:
    """Identity-class camera failures: a taxonomy classes .json (list of {task, seed, profile, subclass}) or a camera
    run .jsonl (failed reps whose step-0 plan put a goal on a non-goal part or on a wrongly sized part)."""
    text = Path(fp).read_text()
    if fp.endswith(".json"):
        return [c for c in json.loads(text) if c.get("subclass", "").split("|")[0].split("+")[0] in IDENT]
    out = []
    for x in text.splitlines():
        r = json.loads(x) if x.strip() else None
        if not r or r.get("success") or not r.get("plan") or "goals" not in r["plan"]:
            continue
        tparts = {g["part"]: g["kit"] for g in r.get("truth_goals") or []}
        bad = [g for g in r["plan"]["goals"] if g.get("true") not in tparts]
        size = [g for g in r["plan"]["goals"] if g.get("true") in tparts and g.get("kit") != tparts[g["true"]]]
        miss = set(tparts) - {g.get("true") for g in r["plan"]["goals"]}
        sub = "decoy_or_phantom" if bad else "wrong_size_id" if size else "goal_part_missing" if miss else ""
        if sub:
            out.append({"task": r["task"], "seed": r["seed"], "profile": r.get("profile", "public"), "subclass": sub})
    return out


def report(paths: list[str], fail_rows: str = "") -> str:
    from collections import Counter
    rows = []
    for p in paths:
        rows += [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
    ok = [r for r in rows if "error" not in r and "xc" in r]
    lines = [f"rows {len(rows)}, usable {len(ok)}, errors {len(rows) - len(ok)}"]
    failset = None
    if fail_rows:
        failset = {}
        for fp in fail_rows.split(","):
            for c in _fail_rows(fp):
                failset[(c["task"], int(c["seed"]), c.get("profile", "public"))] = c.get("subclass", "")

    def tab(sub, name):
        n = len(sub)
        if not n:
            return f"| {name} | 0 | | | | |"
        le = sum(r["live"]["exact"] for r in sub)
        xe = sum(r["xc"]["exact"] for r in sub)
        fixed = sum((not r["live"]["exact"]) and r["xc"]["exact"] for r in sub)
        broke = sum(r["live"]["exact"] and not r["xc"]["exact"] for r in sub)
        li = sum(r["live"]["parts_ok"] and r["live"]["kits_ok"] for r in sub)
        xi = sum(r["xc"]["parts_ok"] and r["xc"]["kits_ok"] for r in sub)
        return f"| {name} | {n} | {le} -> {xe} | +{fixed} / -{broke} | {li} -> {xi} |"
    lines.append("| subset | n | exact plan live -> cross-checked | fixed / broken | identity+size ok live -> xc |")
    lines.append("|---|---|---|---|---|")
    lines.append(tab(ok, "all"))
    wrong = [r for r in ok if not (r["live"]["parts_ok"] and r["live"]["kits_ok"])]
    lines.append(tab(wrong, "live identity/size wrong"))
    for k in ("parts_ok", "kits_ok"):
        lines.append(tab([r for r in ok if not r["live"][k]], f"live {k} = False"))
    for prof in sorted({r["profile"] for r in ok}):
        lines.append(tab([r for r in ok if r["profile"] == prof], f"profile {prof}"))
    for pk in sorted({r["pack"] for r in ok}):
        lines.append(tab([r for r in ok if r["pack"] == pk], f"pack {Path(pk).name}"))
    if failset is not None:
        fs = [r for r in ok if (r["task"], r["seed"], r["profile"]) in failset]
        lines.append(tab(fs, "camera-run failures (classes file)"))
        by = Counter(failset[(r["task"], r["seed"], r["profile"])].split("|")[0] for r in fs)
        for c, _ in by.most_common():
            lines.append(tab([r for r in fs if failset[(r["task"], r["seed"], r["profile"])].split("|")[0] == c], c))
    # moved / still and filled / empty readings vs truth
    pc = [x for r in ok for x in r.get("part_cls", [])]
    sc = [x for r in ok for x in r.get("seat_cls", [])]
    g = [x for x in pc if x["goal"]]
    ng = [x for x in pc if not x["goal"]]
    lines.append("")
    lines.append(f"perceived goal parts: moved {sum(x['moved'] for x in g)}/{len(g)}, still (wrong) {sum(x['still'] for x in g)}")
    lines.append(f"perceived non-goal parts (decoys, clutter, phantoms): still {sum(x['still'] for x in ng)}/{len(ng)}, "
                 f"moved (wrong) {sum(x['moved'] for x in ng)}")
    gs_ = [x for x in sc if x["goal"]]
    ns_ = [x for x in sc if not x["goal"]]
    lines.append(f"goal seats: filled {sum(x['filled'] for x in gs_)}/{len(gs_)}, empty (wrong) {sum(x['empty'] for x in gs_)}")
    lines.append(f"other seats: empty {sum(x['empty'] for x in ns_)}/{len(ns_)}, filled (wrong) {sum(x['filled'] for x in ns_)}")
    fb = [r for r in ok if "fb" in r]
    lines.append(f"goal views alone (fallback planner): exact {sum(r['fb']['exact'] for r in fb)}/{len(fb)}, "
                 f"identity+size {sum(r['fb']['parts_ok'] and r['fb']['kits_ok'] for r in fb)}/{len(fb)}")
    ms = sorted(float(r["gv"].get("ms", 0)) for r in ok if r.get("gv"))
    if ms:
        lines.append(f"goal-view parse time: median {ms[len(ms) // 2]:.0f} ms, max {ms[-1]:.0f} ms")
    return "\n".join(lines)


def make_jobs(pack: str, seeds: str = "", profile: str = "public") -> list:
    if seeds:
        from eval_fastener import parse_seeds

        from tools.fastener_pack import pack_ids
        return [[t, s, profile] for t in pack_ids(ROOT / pack) for s in parse_seeds(seeds)]
    return json.loads((ROOT / pack / "meta" / "jobs.json").read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="configs/fastener_tasks_hl1")
    ap.add_argument("--limit", type=int, default=2)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--report", nargs="*")
    ap.add_argument("--fails", default="", help="classes json(l) rows {task, seed, profile, subclass} (comma list)")
    ap.add_argument("--seeds", default="", help="every task of the pack x these seeds (e.g. 800-803)")
    ap.add_argument("--profile", default="public")
    a = ap.parse_args()
    if a.report:
        print(report(a.report, a.fails))
        return
    jobs = make_jobs(a.pack, a.seeds, a.profile)
    if a.tasks:
        jobs = [j for j in jobs if j[0] in a.tasks.split(",")]
    jobs = jobs[: a.limit] if a.limit else jobs
    _init(a.pack)
    out = open(a.out, "a") if a.out else None
    for j in jobs:
        r = run_job(j)
        line = json.dumps(r, default=str)
        print(line[:3000] if not out else f"{r['task']} {r['seed']} {r.get('live', {}).get('exact')} -> "
              f"{r.get('xc', {}).get('exact')} {r.get('gv_notes')} {r.get('error', '')}", flush=True)
        if out:
            out.write(line + "\n")
            out.flush()


if __name__ == "__main__":
    main()
