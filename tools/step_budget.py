"""Step budget of the judged-like teacher package: where do the control steps of a repetition go?

A completed repetition scores 70 + Q x (5 + B), B = 10 x log2(1200 / t), so every halving of t (the steps through the
end of the success hold) is worth 10 x Q points. This tool tags every control step of an episode with the teacher's
phase and the skill primitive that emitted it (its call chain inside `fastener_teacher.py`), so the steps of the
successful reps can be split into transit, hover, look, descend, close, lift, carry, align, insert, release, verify,
waits, and the waste found.

Worker side (used by tools/step_budget_modal.py, or locally for a handful of episodes):

    python tools/step_budget.py run --tasks bolt_to_tray --seeds 2300-2301 --out /tmp/sb.json
    python tools/step_budget.py report /tmp/sb.jsonl [--b /tmp/sb_b.jsonl]

Eval only: the hooks wrap `Teacher._emit` and the step function at runtime and never change an action.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "tools"), str(ROOT / "submission" / "teacher")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_S: dict = {}
PRIMS = ("hold", "gripper", "move", "move_joint", "move_path", "descend_watch", "align_part_xy")


# ------------------------------------------------------------------ hooks (worker side)

def _sig(frame) -> str:
    """Call chain inside the teacher (outermost first, `actions` dropped): 'do_goal:1540>pick_flat_nut:700>...'."""
    out = []
    f = frame
    while f is not None:
        co = f.f_code
        if co.co_filename.endswith("fastener_teacher.py") and co.co_name not in ("_emit", "_emit_tagged", "actions"):
            tag = f"{co.co_name}:{f.f_lineno}"
            if co.co_name in ("move", "hold") and not out:      # leaf primitive: its step cap / count
                ms = f.f_locals.get("max_steps" if co.co_name == "move" else "n")
                tag += f"#{ms}"
            out.append(tag)
        f = f.f_back
    return ">".join(reversed(out))


def install_hooks() -> None:
    import numpy as np
    import ghost.fastener_teacher as ft
    import eval_teacher_submission as m
    from policy.teacher import TeacherPolicy
    if getattr(ft.Teacher, "_sb_hooked", False):
        return
    orig_emit = ft.Teacher._emit

    def _emit_tagged(self, dq, grip):
        tag = (self.phase, _sig(sys._getframe(1)))
        raw = float(np.max(np.abs(np.asarray(dq, float)))) if dq is not None else 0.0
        for act in orig_emit(self, dq, grip):
            sent = float(np.max(np.abs(np.asarray(act[0], float))))
            _S["cur"] = (tag, raw, sent)
            yield act
    ft.Teacher._emit = _emit_tagged
    ft.Teacher._sb_hooked = True

    orig_init = TeacherPolicy.__init__

    def __init__(self, *a, **k):
        orig_init(self, *a, **k)
        _S["pol"] = self
    TeacherPolicy.__init__ = __init__

    orig_step = m._official_step

    def _step(cell, action):
        cur = _S.pop("cur", None)
        res = orig_step(cell, action)
        env = cell.env
        rec = _S.setdefault("rec", {"tags": {}, "steps": []})
        if cur is None:
            pol = _S.get("pol")
            key = ("idle:" + ("pre" if pol is None or pol.ctrl is None else "post"), "")
            raw = sent = 0.0
        else:
            key, raw, sent = cur
        tid = rec["tags"].setdefault("\t".join(key), len(rec["tags"]))
        box = getattr(env, "_box", None)
        v = float(box.speed(env.data)) if box is not None else 0.0
        ev = getattr(env, "last_eval", None)
        met = 0
        if ev is not None:
            for i, g in enumerate(ev.goals):
                if g.met:
                    met |= 1 << i
        gov = 1 if raw > 1e-4 and sent < 0.95 * raw else 0
        # [tag, flange mm/s, goals-met mask, engine hold, governor-scaled, max |dq| sent (mrad), max |dq| asked (mrad),
        #  live arm speed: max |joint vel| (mrad/s)]
        qv = float(np.max(np.abs(env.data.qvel[:6]))) if hasattr(env, "data") else 0.0
        rec["steps"].append([tid, int(round(v * 1000)), met, int(env.hold), gov, int(round(sent * 1000)),
                             int(round(raw * 1000)), int(round(qv * 1000))])
        return res
    m._official_step = _step


def _parse_cfg(text: str) -> dict:
    import dataclasses
    import ghost.fastener_teacher as ft
    kinds = {f.name: type(f.default) for f in dataclasses.fields(ft.TeacherConfig)}
    return {k: kinds[k](v) if kinds[k] is not bool else v.lower() in ("1", "true", "yes")
            for k, v in (kv.split("=", 1) for kv in text.split(",") if kv)}


def _install_cfg() -> None:
    """TeacherConfig overrides per job (both arms of an A/B run in the same worker, one after the other)."""
    import ghost.fastener_teacher as ft
    if getattr(ft.TeacherConfig, "_sb_cfg", False):
        return
    orig = ft.TeacherConfig.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        for name, val in _S.get("over", {}).items():
            setattr(self, name, val)
    ft.TeacherConfig.__init__ = init
    ft.TeacherConfig._sb_cfg = True


def init_worker(packs: str, eval_profile_pack: str = "", cfg: str = "", state: str = "perception") -> None:
    import eval_teacher_submission as m
    first = packs.split(",")[0] if packs else ""
    m._init(state, first, state == "perception", "official", state == "perception", "")
    _install_cfg()
    _S["over"] = _parse_cfg(cfg)
    from tools.fastener_pack import register_pack
    for p in packs.split(",")[1:]:
        if p:
            register_pack(p)
    if eval_profile_pack:
        from rc_engine.tasks import variation
        variation.load_eval_profile(eval_profile_pack)
    install_hooks()
    _S["mod"] = m
    _S["cfg"] = cfg


def run_job(job, cfg: str | None = None) -> dict:
    task, seed, profile = job[0], int(job[1]), (job[2] if len(job) > 2 else "public")
    if cfg is not None:
        _S["over"], _S["cfg"] = _parse_cfg(cfg), cfg
    m = _S["mod"]
    cell = m._W["cell"]
    _S.pop("pol", None)
    _S.pop("cur", None)
    _S["rec"] = {"tags": {}, "steps": []}
    t0 = time.time()
    try:
        env = cell._get(task)
        env.profile = profile
    except Exception as exc:  # noqa: BLE001
        return {"task": task, "seed": seed, "profile": profile, "error": f"setup {exc!r}", "success": False,
                "points": 0.0, "steps": 0}
    r = m.run_one((task, seed, False))
    r["profile"] = profile
    r["cfg"] = _S.get("cfg", "")
    r["wall_s"] = round(time.time() - t0, 1)
    rec = _S.get("rec") or {"tags": {}, "steps": []}
    r["tags"] = [k.split("\t") for k, _ in sorted(rec["tags"].items(), key=lambda kv: kv[1])]
    r["per_step"] = rec["steps"]
    e = cell.env
    try:
        r["first_met"] = [int(x) for x in getattr(e, "_first_met", [])]
        r["truth_goals"] = [{"part": g.part, "seat": g.seat or "", "on": g.on or "", "pose": getattr(g, "pose", "") or "",
                             "kit": e._parts[g.part].part.part_id if g.part in e._parts else ""} for g in e.task.goals]
        r["task_ordered"] = bool(e.task.ordered)
        ps = getattr(e, "protective_stop", None)
        r["protective_stop"] = dict(ps) if ps else r.get("protective_stop")
        r["end_reason"] = ("exception" if r.get("error") else "protective_stop" if r.get("protective_stop") else
                           "success" if r.get("success") else "step_limit" if int(r.get("steps") or 0) >= 1200
                           else "ended_early")
    except Exception as exc:  # noqa: BLE001
        r["meta_error"] = repr(exc)
    pol = _S.get("pol")
    if pol is not None and pol.ctrl is not None:
        tr = pol.ctrl.teacher.trace
        r["phases"] = [list(x) for x in tr.phases]
        r["events_all"] = list(tr.events)
        r["attempts"] = dict(tr.attempts)
    try:
        from ghost import perception as gp
        est = getattr(gp, "_EST", None)
        if est is not None:
            r["perc_log"] = [x for x in est.log if x.get("kind") in ("relook", "relook_nomatch", "full", "resized")]
    except Exception:  # noqa: BLE001
        pass
    return r


# ------------------------------------------------------------------ categories (report side)

def category(phase: str, sig: str) -> str:
    """One bucket per control step from the teacher's phase and the emitting call chain."""
    kind = phase.split(":")[0]
    if kind.startswith("idle"):
        return kind
    chain = [c.split(":")[0] for c in sig.split(">")] if sig else []
    calls = sig.split(">") if sig else []
    chain = [c.split("#")[0] for c in chain]
    leaf = chain[-1] if chain else ""
    has = set(chain)
    if kind == "done":
        return "done_park"
    if "verify_look" in has:
        return "verify"
    if "relook" in has:
        return "relook"
    if kind == "push" or "_push" in has:
        return "push"
    if kind == "centre" or "centre_squeeze" in has:
        return "centre_squeeze"
    if "lay_down" in has or kind == "laydown":
        return "laydown"
    if kind == "approach":
        if "go_high" in has:
            return "approach_transit"
        if "_grasp_at" in has and leaf == "move":
            # _grasp_at: the move to the hover pose (max_steps 200) vs the look (tracking move, max_steps = look)
            ms = calls[-1].split("#")[-1] if "#" in calls[-1] else ""
            return "approach_hover" if ms in ("200", "") else "look_hover"
        return "approach_other"
    if kind == "descend":
        return "descend"
    if kind == "close":
        return "close_grip" if leaf == "gripper" else "close_hold"
    if kind == "lift":
        return "lift" if "lift" in has else "lift_other"
    if kind in ("carry", "lower", "insert", "release"):
        if kind == "release" and "release" not in has:
            # do_goal after release(): settle hold, small lift
            return "post_release_hold" if leaf == "hold" else "post_release_lift"
        if "release" in has:
            if leaf == "gripper":
                return "release_open"
            if leaf == "hold":
                return "release_wait"
            return "release_backoff"
        if "carry_to" in has:
            if leaf == "move_joint":
                return "carry_joint"
            ln = [c for c in calls if c.startswith("carry_to:")]
            return "carry_move|" + (ln[-1].split(":")[1] if ln else "")
        if leaf == "align_part_xy":
            return "align"
        if leaf == "descend_watch":
            return "insert_descend"
        if kind == "lower":
            return "lower"
        if kind == "insert":
            return "insert_move|" + leaf
        if kind == "carry" and leaf == "move":
            return "pre_settle"            # above the seat -> the pre-place pose (settled)
        return f"{kind}_other|{leaf}"
    if kind == "lift" or leaf == "hold":
        return f"{kind}_hold"
    return f"{kind}|{leaf}"


def _goal_type(r: dict) -> str:
    gs = r.get("truth_goals") or []
    if not gs:
        return "?"
    parts = []
    for g in gs:
        kit = g.get("kit", "")
        shape = kit.split("_")[0]
        seat = g.get("seat") or ("on_bolt" if g.get("on") else "?")
        seat = seat.split("_")[0]
        parts.append(f"{shape}->{seat}")
    return f"{len(gs)}g:" + "+".join(sorted(parts))


def _rows(path: str) -> list[dict]:
    p = Path(path)
    if p.suffix == ".jsonl":
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    d = json.loads(p.read_text())
    return d["episodes"] if isinstance(d, dict) else d


def budget(r: dict, end: int | None = None) -> dict:
    """category -> steps, over the scored steps (all of them: a success ends the episode at the hold's end)."""
    tags = r.get("tags") or []
    cats = [category(t[0], t[1] if len(t) > 1 else "") for t in tags]
    out: dict[str, int] = defaultdict(int)
    for s in (r.get("per_step") or [])[:end]:
        out[cats[s[0]]] += 1
    return dict(out)


GROUPS = [
    ("transit", ("approach_transit", "carry_joint", "carry_move")),
    ("hover", ("approach_hover",)),
    ("look", ("look_hover", "relook")),
    ("descend", ("descend",)),
    ("close", ("close_grip", "close_hold", "centre_squeeze")),
    ("lift", ("lift", "lift_other", "lift_hold")),
    ("align", ("align", "pre_settle")),
    ("insert/place", ("insert_descend", "insert_move", "lower")),
    ("release", ("release_open", "release_wait", "release_backoff", "post_release_hold", "post_release_lift")),
    ("verify", ("verify",)),
    ("retry", ("push", "laydown")),
    ("idle", ("idle:pre", "idle:post", "done_park")),
]


def group_of(cat: str) -> str:
    for g, keys in GROUPS:
        for k in keys:
            if cat == k or (k.endswith("|") and cat.startswith(k)) or cat.split("|")[0] == k:
                return g
    if cat.startswith("approach_hover"):
        return "hover"
    if cat.startswith("carry_move"):
        return "transit"
    if cat.startswith("insert_move"):
        return "insert/place"
    return "other"


def report(paths: list[str], top: int = 40, arm: int | None = None) -> str:
    rows = [r for p in paths for r in _rows(p) if arm is None or int(r.get("arm", 0)) == arm]
    ok = [r for r in rows if r.get("success") and r.get("per_step")]
    lines = [f"episodes {len(rows)}, successful with per-step tags {len(ok)}, "
             f"stops {sum(1 for r in rows if r.get('protective_stop'))}"]
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in ok:
        by_type[_goal_type(r)].append(r)
    gnames = [g for g, _ in GROUPS] + ["other"]
    hdr = "| goal type | n | steps | Q | " + " | ".join(gnames) + " |"
    lines += ["", "Mean steps per phase group on successful reps (share of the rep's steps)", "", hdr,
              "|" + "---|" * (len(gnames) + 4)]
    tot_g: dict[str, float] = defaultdict(float)
    for gt, rs in sorted(by_type.items(), key=lambda kv: -len(kv[1])) + [("ALL", ok)]:
        acc: dict[str, float] = defaultdict(float)
        for r in rs:
            for c, n in budget(r).items():
                acc[group_of(c)] += n
        n = len(rs)
        steps = sum(int(r["steps"]) for r in rs) / n
        q = sum(float(r.get("quality") or 0) for r in rs) / n
        cells = [f"{acc[g] / n:.0f} ({100 * acc[g] / max(1, steps * n):.0f}%)" if acc[g] else "-" for g in gnames]
        lines.append(f"| {gt} | {n} | {steps:.0f} | {q:.2f} | " + " | ".join(cells) + " |")
    # fine categories
    acc_c: dict[str, float] = defaultdict(float)
    for r in ok:
        for c, n in budget(r).items():
            acc_c[c] += n
    tot = sum(acc_c.values())
    lines += ["", f"Fine categories over all {len(ok)} successful reps (mean steps / rep, share)", ""]
    for c, n in sorted(acc_c.items(), key=lambda kv: -kv[1])[:top]:
        lines.append(f"  {c:36s} {n / len(ok):6.1f}  {100 * n / tot:5.1f}%")
    return "\n".join(lines)


def _ci90(xs: list[float]) -> tuple[float, float, float]:
    n = len(xs)
    if n == 0:
        return 0.0, 0.0, 0.0
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, n - 1))
    h = 1.645 * sd / math.sqrt(n)
    return m, m - h, m + h


def _suite(task: str) -> str:
    if task in ("bolt_to_tray", "bolt_and_nut_to_fixture"):
        return task
    return "hl1" if task.startswith("tr") else "v3"


def ab(path: str, base: int = 0) -> str:
    """Paired A/B over arms of one step_budget_modal run (same job, same container, back to back)."""
    rows = _rows(path)
    by: dict[tuple, dict[int, dict]] = defaultdict(dict)
    for r in rows:
        by[(r["task"], int(r["seed"]), r.get("profile", "public"))][int(r.get("arm", 0))] = r
    arms = sorted({a for d in by.values() for a in d})
    cfgs = {int(r.get("arm", 0)): r.get("cfg", "") for r in rows}
    out = [f"{path}: {len(by)} jobs, arms {[(a, cfgs.get(a)) for a in arms]}"]
    for a in arms:
        if a == base:
            continue
        pairs = [(d[base], d[a]) for d in by.values() if base in d and a in d and not d[base].get("error")
                 and not d[a].get("error")]
        out.append(f"\n== arm {a} ({cfgs.get(a)!r}) vs arm {base}: {len(pairs)} pairs")
        hdr = "| slice | n | pts A | pts B | diff [90% CI] | succ A | succ B | Q A | Q B | steps A->B (both ok) | speed pts (sum 10Q log2) | stops A/B |"
        out += [hdr, "|" + "---|" * 12]
        slices = defaultdict(list)
        for x, y in pairs:
            slices[_suite(x["task"])].append((x, y))
            slices["ALL"].append((x, y))
        for name in ("bolt_to_tray", "bolt_and_nut_to_fixture", "v3", "hl1", "ALL"):
            ps = slices.get(name, [])
            if not ps:
                continue
            d = _ci90([float(y["points"]) - float(x["points"]) for x, y in ps])
            both = [(x, y) for x, y in ps if x.get("success") and y.get("success")]
            sa = sum(int(x["steps"]) for x, _ in both) / max(1, len(both))
            sbb = sum(int(y["steps"]) for _, y in both) / max(1, len(both))
            spd = sum(10 * float(y.get("quality") or 0) * math.log2(int(x["steps"]) / int(y["steps"])) for x, y in both)
            qa = [float(x.get("quality") or 0) for x, _ in both]
            qb = [float(y.get("quality") or 0) for _, y in both]
            st_a = sum(1 for x, _ in ps if x.get("protective_stop"))
            st_b = sum(1 for _, y in ps if y.get("protective_stop"))
            out.append(f"| {name} | {len(ps)} | {sum(float(x['points']) for x, _ in ps) / len(ps):.2f} | "
                       f"{sum(float(y['points']) for _, y in ps) / len(ps):.2f} | {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}] | "
                       f"{sum(bool(x.get('success')) for x, _ in ps)} | {sum(bool(y.get('success')) for _, y in ps)} | "
                       f"{sum(qa) / max(1, len(qa)):.3f} | {sum(qb) / max(1, len(qb)):.3f} | "
                       f"{sa:.0f} -> {sbb:.0f} (n={len(both)}) | {spd:+.1f} ({spd / max(1, len(ps)):+.2f}/rep) | {st_a}/{st_b} |")
        # contest-style total: (tray + b&n + 6 x hl1) / 8, hl1 tasks with > 2 goals dropped
        def tot(idx):
            def mean(xs):
                return sum(xs) / len(xs) if xs else 0.0
            t = mean([float(p[idx]["points"]) for p in slices.get("bolt_to_tray", [])])
            b = mean([float(p[idx]["points"]) for p in slices.get("bolt_and_nut_to_fixture", [])])
            h = mean([float(p[idx]["points"]) for p in slices.get("hl1", []) if len(p[idx].get("truth_goals") or []) <= 2])
            return (t + b + 6 * h) / 8
        out.append(f"contest-style total (tray + b&n + 6 x hl1<=2 goals)/8: A {tot(0):.2f} -> B {tot(1):.2f} "
                   f"({tot(1) - tot(0):+.2f})")
        flips = [(x["task"], x["seed"], bool(x.get("success")), bool(y.get("success"))) for x, y in ps
                 if bool(x.get("success")) != bool(y.get("success"))] if (ps := slices.get("ALL")) else []
        out.append(f"success flips (task, seed, A, B): {flips[:30]}")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tasks", default="bolt_to_tray,bolt_and_nut_to_fixture")
    r.add_argument("--packs", default="")
    r.add_argument("--seeds", default="2300-2301")
    r.add_argument("--profile", default="public")
    r.add_argument("--cfg", default="")
    r.add_argument("--state", default="perception", choices=["perception", "truth"])
    r.add_argument("--out", required=True)
    rp = sub.add_parser("report")
    rp.add_argument("paths", nargs="+")
    rp.add_argument("--arm", type=int, default=None, help="only rows of this arm (step_budget_modal --arms)")
    ra = sub.add_parser("ab")
    ra.add_argument("path")
    ra.add_argument("--base", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "report":
        print(report(a.paths, arm=a.arm))
        return
    if a.cmd == "ab":
        print(ab(a.path, a.base))
        return
    from eval_fastener import parse_seeds
    init_worker(a.packs, "", a.cfg, a.state)
    with open(a.out, "w") as fh:
        for t in a.tasks.split(","):
            for s in parse_seeds(a.seeds):
                row = run_job((t, s, a.profile))
                fh.write(json.dumps(row, default=str) + "\n")
                fh.flush()
                print(f"{t} s{s} {'OK' if row.get('success') else 'no'} {row.get('points')} {row.get('steps')} st "
                      f"{row.get('error', '')}", flush=True)


if __name__ == "__main__":
    main()
