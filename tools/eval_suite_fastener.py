"""Hidden-like evaluation suite for the fastener teacher: stand-in pack builder, judged-like episode runner with
per-episode diagnostics, and a failure taxonomy report.

Three steps:

1. build: convert a hidden-like task set into the team's task-pack format (one TableTask JSON per task, the layout
   tools/fastener_pack.py mounts) plus a sidecar with every task's factor vector, likelihood band and the job list
   (task, seed, scene profile). The default source is Alex's generator's TRAIN split (fastseat-tasks-v1, 156 tasks,
   already converted to the real-cell layout); it is never a selection pool on Alex's side.

       python tools/eval_suite_fastener.py build --src <fastseat>/runs/tasks/train --out configs/fastener_tasks_hl1

   Pack folder: <out>/*.json (tasks), <out>/profiles/eval.json (the harder scene profile, mounted as the engine's
   "eval" profile: fixture +-4.5 cm / +-22 deg, tripod cameras +-2.5 cm / 2.5 deg, wider light, 3 clutter parts,
   novel phrasings), <out>/meta/index.json (factors, band, weight per task) and <out>/meta/jobs.json.

2. run: episodes through the judged-like package path (tools/eval_teacher_submission.run_one, unchanged), with
   the scene profile per job and extra diagnostics: the package planner's first plan mapped onto the true parts,
   the perceived part list vs truth at plan time, the teacher's full event trace and the /act wall time. Local
   runs (a few episodes) use `run`; fan-out runs use tools/eval_suite_modal.py (same `run_job`).

       python tools/eval_suite_fastener.py run --pack configs/fastener_tasks_hl1 --state truth --limit 4

3. report: join the truth, truth-planner and perception runs on (task, seed, profile) and classify every failed
   or low-scoring perception episode (crash / act budget / planner / perception / controller skill / timeout),
   with points lost, likelihood-weighted totals, a per-factor table and the ranked fixes.

       python tools/eval_suite_fastener.py report --pack configs/fastener_tasks_hl1 \
           --truth T.json --planner P.json --perception C.json --out notes/x.md

4. judged-like suite v1 (JLV1, tools/judged_like.py, notes/JUDGED_LIKE_SUITE.md): the selection yardstick. jl-build
   writes the mounted packs (hl1 + jl1 stand-ins, rule exclusions applied, eval-only phrasings and clutter for every
   task, one eval profile per pack); jl-run plans a round's fresh seeds (3 public : 1 eval rep per task) and fans
   out per pack through tools/eval_suite_modal.py; jl-score gives the hidden-likelihood score (HLS) with a
   task-cluster CI, the judged-like P1 / P2, the projected total and, with two row files, the paired deltas and the
   promote decision.

       python tools/eval_suite_fastener.py jl-build --engine $RC_ENGINE --validate
       python tools/eval_suite_fastener.py jl-run --round r1 --arm champ --repo ../wt-x --weights W --tier quick \
           --engine $RC_ENGINE
       python tools/eval_suite_fastener.py jl-score results/jlv1_r1_champ.jsonl results/jlv1_r1_cand.jsonl

Points are the engine's own (engine-v2). Needs RC_ENGINE for build validation and run.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "tools"), str(ROOT / "submission" / "teacher")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Likelihood prior of a hidden task (Alex's generator, fastseat/tasks/likelihood.py): it peaks slightly above public
# difficulty. Bands are computed by the generator and copied into the sidecar; the weights are fixed here.
BANDS = {"easier": 0.40, "public_level": 0.70, "bit_harder": 1.00, "much_harder": 0.50, "extreme": 0.15}
# Episodes per task by band (more on the likely bands); 3+ goal tasks get extra seeds (few of them in the source).
SEEDS_PER_BAND = {"bit_harder": 2, "public_level": 2, "easier": 2, "much_harder": 2, "extreme": 1}
HARD_SHARE = 0.25          # share of jobs run on the harder scene profile (judged plan: 3/4 normal, 1/4 harder)
SEED_OFFSET = 7000         # seeds = the task's own seed range start + 7000 + k (never used by the source's suites)
ACT_BUDGET_S = 60.0        # judged /act wall-time budget per rep
LOW_FRAC = 0.8             # a success scoring below LOW_FRAC x its truth-run points counts as low-scoring


# ------------------------------------------------------------------ build

def _band(item: dict) -> dict:
    """Likelihood band of a manifest item. Uses the generator's own rule when importable, else its sidecar."""
    try:
        sys.path.insert(0, str(Path(os.environ.get("FASTSEAT_ROOT", "/home/deploy/robotics_hack"))))
        from fastseat.tasks.likelihood import classify_item  # type: ignore
        return classify_item(item)
    except Exception:  # noqa: BLE001
        return {"band": "public_level", "weight": BANDS["public_level"], "elements": [], "extreme": []}


def task_tags(f: dict, band: dict, task: dict) -> dict:
    """Flat factor tags for cutting results (one value per key, lists joined with '+')."""
    poses = sorted({q for qs in (f.get("goal_part_poses") or {}).values() for q in qs})
    forms = sorted(f.get("forms") or [])
    stack = [x for x in forms if x in ("washer_on_bolt", "bolt_through")]
    goal_kits = sorted({g for g in f.get("goal_parts") or []})
    shapes = sorted({k.split("_")[0] for k in goal_kits})
    ref = f.get("ref") or "none"
    return {
        "family": f.get("family") or "?",
        "band": band["band"],
        "n_goals": str(f.get("n_goals") or 1),
        "forms": "+".join(forms) or "none",
        "stack": "+".join(stack) or "none",
        "ordered": "ordered" if f.get("ordered") else "unordered",
        "decoy": f.get("decoy") or "none",
        "ref": "material->plain" if ref == "material" else ref,
        "start_pose": "+".join(sorted(f.get("start_poses") or [])) or "lying",
        "goal_poses": "+".join(poses) or "lying",
        "clutter": f.get("clutter") or "none",
        "goal_shapes": "+".join(shapes),
        "unused_seat": "yes" if set(f.get("seats") or []) - {"tray", "bore_m16", "hex_m30"} else "no",
        "nearest_ref": "yes" if f.get("uses_nearest") else "no",
        "n_parts": str(len(task.get("parts") or [])),
    }


def build(src: Path, out: Path, seeds_per_band: dict | None = None, hard_share: float = HARD_SHARE,
          seed: int = 0) -> dict:
    man = json.loads((src / "manifest.json").read_text())
    excluded = set((man.get("compat8eda78f") or {}).get("excluded") or [])
    pack = src / "pack"
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(exist_ok=True)
    (out / "profiles").mkdir(exist_ok=True)
    for old in out.glob("*.json"):
        old.unlink()
    spb = seeds_per_band or SEEDS_PER_BAND
    index, jobs = {}, []
    for it in man["items"]:
        tid = it["task_id"]
        if tid in excluded:
            continue
        task = json.loads((pack / f"{tid}.json").read_text())
        task["notes"] = (f"Hidden-like stand-in (not organiser content) from Alex's generator fastseat-tasks-v1, "
                         f"split {man.get('split', '?')}, family {it.get('family')}; converted to the real-cell "
                         f"layout. Built by tools/eval_suite_fastener.py.")
        (out / f"{tid}.json").write_text(json.dumps(task, indent=1) + "\n")
        b = _band(it)
        f = it.get("factors") or {}
        n = spb.get(b["band"], 1) + (2 if int(f.get("n_goals") or 1) >= 3 else 0)
        base = int((it.get("seed_range") or [1000000])[0]) + SEED_OFFSET
        index[tid] = {"family": it.get("family"), "band": b["band"], "weight": BANDS[b["band"]],
                      "elements": b.get("elements", []), "extreme": b.get("extreme", []),
                      "factors": f, "tags": task_tags(f, b, task), "source": str(it.get("file", ""))}
        jobs += [[tid, base + k] for k in range(n)]
    # harder scene profile on a fixed share of the jobs, stratified by band
    rng = random.Random(seed)
    by_band = defaultdict(list)
    for j in jobs:
        by_band[index[j[0]]["band"]].append(j)
    for band_jobs in by_band.values():
        rng.shuffle(band_jobs)
        k = round(hard_share * len(band_jobs))
        for i, j in enumerate(band_jobs):
            j.append("eval" if i < k else "public")
    jobs.sort(key=lambda j: (j[0], j[1]))
    prof_src = pack / "profiles" / "eval.json"
    if prof_src.is_file():
        prof = json.loads(prof_src.read_text())
        prof["notes"] = ("Harder scene profile for the hidden-like stand-ins (Alex's generator 'train' ranges): "
                         "mounted as the engine's eval profile. " + str(prof.get("notes", "")))
        (out / "profiles" / "eval.json").write_text(json.dumps(prof, indent=1) + "\n")
    meta = {"format": "ghost-hl-pack-v1", "source": str(src), "generator": man.get("generator"),
            "split": man.get("split"), "n_tasks": len(index), "n_jobs": len(jobs),
            "bands": dict(Counter(v["band"] for v in index.values())), "band_weights": BANDS,
            "seeds_per_band": spb, "hard_share": hard_share, "seed_offset": SEED_OFFSET,
            "profiles": dict(Counter(j[2] for j in jobs)), "tasks": index}
    (out / "meta" / "index.json").write_text(json.dumps(meta, indent=1) + "\n")
    (out / "meta" / "jobs.json").write_text(json.dumps(jobs) + "\n")
    return meta


def load_meta(pack: str | Path) -> tuple[dict, list]:
    p = Path(pack)
    return json.loads((p / "meta" / "index.json").read_text()), json.loads((p / "meta" / "jobs.json").read_text())


# ------------------------------------------------------------------ run (worker side)

_S: dict = {}


def init_worker(state: str, pack: str, phase_errors: bool = True, cfg: str = "", stress: float = 0.0,
                perturb: str = "") -> None:
    """eval_teacher_submission._init plus the pack's harder profile mounted as the engine's eval profile.

    state "truth-pplan": true parts and seats, goals from the JUDGED planner adapter (the camera path's
    `ghost.perception.Estimator._plan`: package planner + through/over/on/pose mapping) on the true part list. It
    isolates planner errors from perception. ("truth-planner" uses TeacherPolicy's fallback adapter
    ghost.goals.plan_goals, which only runs when perception returns no goals.)"""
    import eval_teacher_submission as m
    args = ("truth-planner" if state == "truth-pplan" else state, pack, state == "perception", "official",
            phase_errors, cfg)
    if stress or perturb:   # PR #20 layer (rc/robust/fastener_perturb: scene stress + per-episode perturbations)
        m._init(*args, perturb, float(stress))
    else:
        m._init(*args)
    from rc_engine.tasks import variation
    variation.load_eval_profile(pack)
    from policy.teacher import TeacherPolicy
    if not getattr(TeacherPolicy, "_hl_patched", False):
        orig_init, orig_plan = TeacherPolicy.__init__, TeacherPolicy._plan

        def __init__(self, *a, **k):
            orig_init(self, *a, **k)
            _S["pol"] = self

        def _plan(self, obs):
            if _S.get("state") == "truth-pplan":
                import types
                from ghost import fastener_state as gfs
                from ghost import planner as gpl
                from ghost.perception import Estimator
                fake = types.SimpleNamespace(FS=gfs, PL=gpl, log=[])
                goals, ordered = Estimator._plan(fake, obs, self.state.parts, self.state.seats)
                self.plan_notes = list((fake.log[-1] if fake.log else {}).get("notes") or [])
                if goals:
                    self._goals, self._ordered = goals, ordered
            else:
                orig_plan(self, obs)
            if self._goals and "plan" not in _S:
                _snap(self.state.parts, self._goals, self._ordered, int(obs.get("step", 0)), "teacher._plan")
        TeacherPolicy.__init__, TeacherPolicy._plan = __init__, _plan
        TeacherPolicy._hl_patched = True
        try:                                  # the camera path plans inside perception (Estimator._plan)
            from ghost.perception import Estimator
            orig_eplan = Estimator._plan

            def eplan(self, obs, parts, seats):
                goals, ordered = orig_eplan(self, obs, parts, seats)
                if "plan" not in _S:
                    _snap(parts, goals, ordered, int(obs.get("step", 0)), "perception._plan", seats)
                return goals, ordered
            Estimator._plan = eplan
        except Exception as exc:  # noqa: BLE001
            print(f"[hl] perception plan hook unavailable: {exc!r}", flush=True)
    _S["mod"], _S["state"], _S["stress"], _S["perturb"] = m, state, float(stress or 0.0), perturb


def _snap(parts, goals, ordered, step, where, seats=None) -> None:
    try:
        _S["plan"] = _plan_snapshot(parts, goals, ordered, step, seats)
        _S["plan"]["where"] = where
    except Exception as exc:  # noqa: BLE001
        _S["plan"] = {"error": repr(exc), "where": where}


def _truth_parts_obs(env) -> dict:
    """name -> (kit, obs-frame xyz) for every part body."""
    import numpy as np
    try:
        base = np.asarray(env.data.xpos[env.model.body("base_link").id], float)
    except Exception:  # noqa: BLE001
        base = np.zeros(3)
    out = {}
    for n in env.part_body:
        pos, _ = env.part_pose(n)
        out[n] = (env._parts[n].part.part_id, (np.asarray(pos, float) - base).tolist())
    return out


def _nearest(truth: dict, pos) -> tuple[str, str, float]:
    import numpy as np
    best = min(truth.items(), key=lambda kv: float(np.linalg.norm(np.asarray(kv[1][1][:2]) - np.asarray(pos[:2]))))
    return best[0], best[1][0], float(np.linalg.norm(np.asarray(best[1][1][:2]) - np.asarray(pos[:2])))


def _plan_snapshot(parts: dict, goals, ordered, step: int, seats: dict | None = None) -> dict:
    env = _S["mod"]._W["cell"].env
    truth = _truth_parts_obs(env)
    seat_err = {}
    if seats:
        import numpy as np
        try:
            base = np.asarray(env.data.xpos[env.model.body("base_link").id], float)
        except Exception:  # noqa: BLE001
            base = np.zeros(3)
        for sid, st in seats.items():
            if sid in env.seats:
                d = np.asarray(st.xy, float)[:2] - (np.asarray(env.seats[sid].xy, float)[:2] - base[:2])
                seat_err[sid] = round(1000 * float(np.linalg.norm(d)), 1)
    seen = []
    for name, p in parts.items():
        tn, tk, d = _nearest(truth, list(p.pos))
        seen.append({"name": name, "kit": p.kit_id, "pose": p.cls(), "true": tn, "true_kit": tk,
                     "xy_mm": round(1000 * d, 1)})
    out = []
    for g in goals or []:
        p = parts.get(g.part)
        tn = tk = ""
        d = None
        if p is not None:
            tn, tk, d = _nearest(truth, list(p.pos))
        on_true = ""
        if g.on and g.on in parts:
            on_true = _nearest(truth, list(parts[g.on].pos))[0]
        out.append({"part": g.part, "kit": p.kit_id if p is not None else "", "seat": g.seat, "on": g.on,
                    "pose": getattr(g, "pose", ""),
                    "true": tn, "true_kit": tk, "on_true": on_true, "xy_mm": None if d is None else round(1000 * d, 1)})
    return {"step": step, "goals": out, "ordered": bool(ordered), "seen": seen, "seat_err_mm": seat_err,
            "truth": {n: v[0] for n, v in truth.items()}}


def run_job(job) -> dict:
    """One episode: job = (task, seed, profile)."""
    task, seed, profile = job[0], int(job[1]), (job[2] if len(job) > 2 else "public")
    m = _S["mod"]
    cell = m._W["cell"]
    _S.pop("pol", None)
    _S.pop("plan", None)
    t0 = time.time()
    try:
        env = cell._get(task)
        env.profile = profile
    except Exception as exc:  # noqa: BLE001
        return {"task": task, "seed": seed, "profile": profile, "error": f"setup {type(exc).__name__}: {exc}",
                "trace": traceback.format_exc()[-1500:], "points": 0.0, "success": False, "steps": 0}
    r = m.run_one((task, seed, False))
    r["profile"] = profile
    r["state"] = _S.get("state")
    r["stress"] = _S.get("stress", 0.0)
    r["perturb"] = _S.get("perturb", "")
    r["wall_s"] = round(time.time() - t0, 1)
    r["act_total_s"] = round(float(r.get("act_ms_mean") or 0) * int(r.get("steps") or 0) / 1000.0, 2)
    pol = _S.get("pol")
    try:
        last = getattr(cell, "last", None)
        if last is not None:
            r["doneness"] = round(float(getattr(last, "doneness", 0.0) or 0.0), 4)
        ps = getattr(cell.env, "protective_stop", None)       # engine a4979fc+: safety box / speed stop
        r["protective_stop"] = dict(ps) if ps else None
        r["end_reason"] = ("exception" if r.get("error") else "protective_stop" if ps else
                           "success" if r.get("success") else
                           "step_limit" if int(r.get("steps") or 0) >= 1200 else "ended_early")
    except Exception as exc:  # noqa: BLE001
        r["end_reason_error"] = repr(exc)
    try:
        e = cell.env
        r["instruction"] = str(getattr(cell._obs, "instruction", "") or "") if cell._obs is not None else ""
        r["truth_goals"] = [{"part": g.part, "seat": g.seat or "", "on": g.on or "", "pose": getattr(g, "pose", "") or "",
                             "kit": e._parts[g.part].part.part_id if g.part in e._parts else ""}
                            for g in e.task.goals]
        r["decoys"] = [d.part for d in (*(e.task.decoys or ()), *getattr(e, "_clutter_decoys", ()))]
        r["task_ordered"] = bool(e.task.ordered)
    except Exception as exc:  # noqa: BLE001
        r["meta_error"] = repr(exc)
    if pol is not None:
        r["act_max_ms"] = round(1000 * max(pol.act_times), 1) if pol.act_times else None
        r["act_total_s"] = round(sum(pol.act_times), 2) if pol.act_times else r["act_total_s"]
        if pol.ctrl is not None:
            tr = pol.ctrl.teacher.trace
            r["events_all"] = list(tr.events)[-60:]
            r["n_events"] = len(tr.events)
            r["attempts"] = dict(tr.attempts)
            r["phases_tail"] = [list(x) for x in tr.phases[-12:]]
            r["n_phases"] = len(tr.phases)
    if "plan" in _S:
        r["plan"] = _S["plan"]
    return r


# ------------------------------------------------------------------ report

def _gkey(g: dict) -> tuple:
    return (g["part"], g["seat"]) if g.get("seat") else (g["part"], "on:" + (g.get("on") or ""))


def plan_check(r: dict) -> dict:
    """Compare the package planner's first plan (mapped onto the true parts) with the engine's task goals."""
    plan = r.get("plan")
    tg = r.get("truth_goals") or []
    if not plan or "goals" not in plan:
        return {"status": "no_plan"}
    want = {_gkey(g) for g in tg}
    got = set()
    issues = []
    decoys = set(r.get("decoys") or [])
    goal_parts = {g["part"] for g in tg}
    for g in plan["goals"]:
        part = g.get("true") or g["part"]
        if g.get("seat"):
            got.add((part, g["seat"]))
        else:
            got.add((part, "on:" + (g.get("on_true") or g.get("on") or "")))
        if part in decoys:
            issues.append("decoy_picked")
        elif part not in goal_parts:
            issues.append("non_goal_part_picked")
        if g.get("kit") and g.get("true_kit") and g["kit"] != g["true_kit"]:
            issues.append("wrong_kit_id")
    # a bolt-through-washer goal carries both seat and on: compare on (part, seat) only
    missing, extra = want - got, got - want
    if missing or extra:
        if any(str(g.get("seat", "")).startswith("through:") for g in plan["goals"]):
            issues.append("through_dest_unhandled")
        if len(plan["goals"]) != len(tg):
            issues.append(f"n_goals {len(plan['goals'])} vs {len(tg)}")
        mp = {k[0] for k in missing}
        if any(k[0] in mp for k in extra) and not any(i.startswith("through") for i in issues):
            issues.append("wrong_seat")
        if not issues:
            issues.append("seat_or_target_mismatch")
    # tray goals with pose "standing": the plan must carry the pose (the package GoalState has `pose`)
    if "tray_standing" in (r.get("_forms") or []) and not missing and not extra:
        if not any(g.get("pose") == "standing" for g in plan["goals"]):
            issues.append("standing_pose_dropped")
            extra = {("pose", "standing")}
    order_bad = False
    if r.get("task_ordered") and not missing and not extra:
        seq_want = [_gkey(g) for g in tg]
        seq_got = [((g.get("true") or g["part"]), g["seat"]) if g.get("seat")
                   else ((g.get("true") or g["part"]), "on:" + (g.get("on_true") or g.get("on") or ""))
                   for g in plan["goals"]]
        if seq_got != seq_want:
            order_bad = True
            issues.append("wrong_order")
    ok = not missing and not extra and not order_bad
    return {"status": "ok" if ok else "wrong", "issues": sorted(set(issues)), "missing": sorted(map(str, missing)),
            "extra": sorted(map(str, extra))}


def perception_misses(r: dict) -> list[str]:
    """Perceived vs true part list at plan time: missed goal parts, size/kit confusions."""
    plan = r.get("plan") or {}
    seen = plan.get("seen") or []
    truth = plan.get("truth") or {}
    out = []
    goal_parts = {g["part"] for g in r.get("truth_goals") or []}
    matched = {s["true"] for s in seen if s["xy_mm"] is not None and s["xy_mm"] < 30}
    for gp in goal_parts:
        if gp not in matched:
            out.append(f"goal_part_not_detected:{truth.get(gp, gp)}")
    for s in seen:
        if s["xy_mm"] < 30 and s["kit"] != s["true_kit"]:
            out.append(f"kit_confusion:{s['true_kit']}->{s['kit']}")
    return out


CTRL_PATTERNS = [
    ("grasp_miss", ("grasp missed", "dropped on lift", "head grasp caught the shank", "laid down for a re-grasp")),
    ("insert_place_fail", ("stalled on the bore rim", "stalled on the shank", "stalled on the pocket",
                           "no IK for hole insert", "no collision-free tray pose")),
    ("push_loop", ("pushes: grasp it as is",)),
    ("skill_error", ("skill error",)),
]


def controller_subclass(r: dict) -> str:
    ev = " | ".join(r.get("events_all") or r.get("events") or [])
    hits = [name for name, pats in CTRL_PATTERNS if any(p in ev for p in pats)]
    n_att = max((r.get("attempts") or {}).values(), default=0)
    if "skill_error" in hits:
        return "skill_error"
    if "push_loop" in hits:
        return "push_loop"
    if "insert_place_fail" in hits:
        return "insert_place_fail"
    if "grasp_miss" in hits:
        return "grasp_miss"
    if n_att >= 3:
        return "repeated_attempts"
    if int(r.get("steps") or 0) >= 1200:
        return "slow_step_limit"
    return "placed_out_of_tolerance"


GEO_ORDER = ["target_kit_absent", "phantom_or_wrong_instance", "bolt_axis_error", "pose_error_8_50mm", "pose_ok"]  # + near_miss_seat_offset


def geom_subclass(r: dict) -> str:
    """Perception symptom of a failed camera rep whose truth run succeeded.

    near_miss_seat_offset: every unmet goal ended within 20 mm of its seat (the teacher placed it relative to the
    perceived seat/fixture, or declared it placed on its own estimate). Otherwise the most severe error of a target
    at its FIRST grasp (first descend/close per kit), vs the nearest true part of the same kit
    (tools/eval_teacher_submission._phase_error; its z is frame-offset, unused): target_kit_absent (no true part of
    the perceived kit: size misread or phantom), phantom_or_wrong_instance (> 50 mm), bolt_axis_error (> 30 deg),
    pose_error_8_50mm (xy > 8 mm, flat-nut yaw > 8 deg, bolt axis > 10 deg), else pose_ok."""
    unmet = [g for g in r.get("goals") or [] if not g.get("met")]
    if unmet and all(float(g.get("distance") or 9) < 0.020 for g in unmet):
        return "near_miss_seat_offset"
    worst = len(GEO_ORDER) - 1
    seen_close = set()
    for e in r.get("phase_errors") or []:
        if e.get("phase") not in ("descend", "close"):
            continue
        kit = e.get("kit")
        if kit in seen_close:
            continue
        if e.get("phase") == "close":
            seen_close.add(kit)
        if e.get("wrong_kit"):
            k = 0
        elif (e.get("xy_mm") or 0) > 50:
            k = 1
        elif (e.get("axis_deg") or 0) > 30:
            k = 2
        elif (e.get("xy_mm") or 0) > 8 or (e.get("axis_deg") or 0) > 10 or (
                e.get("cls") == "flat" and (e.get("yaw60_deg") or 0) > 8):
            k = 3
        else:
            k = 4
        worst = min(worst, k)
    return GEO_ORDER[worst]


def classify(c: dict, t: dict | None, p: dict | None, ref_pts: float) -> tuple[str, str, float] | None:
    """(class, subclass, points lost) for a perception rep that failed or scored low; None if it is fine.

    Order: crash -> act budget -> planner (planner on truth parts already wrong) -> perception-induced plan error
    -> controller (truth run fails too) -> perception (truth run fine) -> timeout split as a subclass.
    Points lost: vs the paired truth run when that run succeeded, else vs the family's reference points."""
    cp = float(c.get("points") or 0.0)
    tp = float(t.get("points") or 0.0) if t else None
    t_ok = bool(t and t.get("success"))
    target = tp if (t_ok and tp is not None) else ref_pts
    low = c.get("success") and t_ok and tp is not None and cp < LOW_FRAC * tp
    failed = not c.get("success")
    crashed = bool(c.get("error")) or int(c.get("policy_errors") or 0) > 0
    over_budget = float(c.get("act_total_s") or 0) > ACT_BUDGET_S
    if not (failed or low or crashed or over_budget):
        return None
    lost = max(0.0, target - cp)
    if c.get("error"):
        return "crash", "exception: " + str(c["error"])[:60], max(lost, target)
    if c.get("protective_stop"):
        ps = c["protective_stop"]
        lim = str(ps.get("limit"))
        both = bool(t and t.get("protective_stop"))
        return "protective_stop", lim.split(":")[0] + (" (truth run too)" if both else " (camera only)"), lost
    if over_budget and failed:
        return "timeout", "act_budget_60s", lost
    pc = plan_check(c)
    pp = plan_check(p) if p else {"status": "n/a"}
    if p is not None and pp["status"] == "wrong" and pc["status"] != "ok":
        return "planner", "+".join(pp["issues"]) or "misparse", lost
    if pc["status"] == "wrong":
        iss = pc["issues"]
        sub = ("decoy_picked" if "decoy_picked" in iss else "wrong_size_id" if "wrong_kit_id" in iss
               else "non_goal_part" if "non_goal_part_picked" in iss else "plan_on_bad_detections")
        return "perception", sub, lost
    if pc["status"] == "no_plan" and c.get("state") == "perception" and failed:
        miss = perception_misses(c)
        return "perception", "no_plan:" + (miss[0].split(":")[0] if miss else "no_goals"), lost
    if crashed and failed:
        return "crash", f"policy_errors={c.get('policy_errors')}", lost
    if t is not None and not t_ok:
        sub = controller_subclass(t)
        cls = "timeout" if sub == "slow_step_limit" else "controller"
        return cls, ("truth:" + sub), lost
    if failed or low:
        geo = geom_subclass(c)
        sym = ("step_limit:" if int(c.get("steps") or 0) >= 1200 and not c.get("success") else
               "low:" if low else "early:") + controller_subclass(c)
        misses = perception_misses(c)
        if geo == "pose_ok" and misses:
            geo = misses[0].split(":")[0]
        if geo == "pose_ok" and low:
            geo = "low_quality"
        return "perception", f"{geo}|{sym}", lost
    if over_budget:
        return "timeout", "act_budget_60s(success)", 0.0
    if crashed:
        return "crash", f"policy_errors={c.get('policy_errors')}(success)", 0.0
    return None


def _key(r: dict) -> tuple:
    return (r["task"], int(r["seed"]), r.get("profile", "public"))


def _load_rows(path: str | None) -> dict:
    if not path:
        return {}
    rows = {}
    for p in path.split(","):
        doc = json.loads(Path(p).read_text())
        for r in doc.get("episodes", doc if isinstance(doc, list) else []):
            rows[_key(r)] = r
    return rows


def _ci(xs: list[float]) -> str:
    import numpy as np
    if not xs:
        return "-"
    a = np.asarray(xs, float)
    if len(a) < 2:
        return f"{a.mean():.1f}"
    rng = np.random.default_rng(0)
    bs = rng.choice(a, size=(2000, len(a))).mean(1)
    return f"{a.mean():.1f} [{np.percentile(bs, 2.5):.1f}, {np.percentile(bs, 97.5):.1f}]"


def _wmean(rows: list[dict], meta: dict) -> float:
    w = [meta["tasks"][r["task"]]["weight"] for r in rows]
    return sum(wi * float(r.get("points") or 0) for wi, r in zip(w, rows)) / max(sum(w), 1e-9)


def pair_summary(cam: str, truth: str, name: str) -> list[str]:
    """Coarse taxonomy for runs of tools/modal_eval.py (no profile, no plan snapshot): per task camera vs truth;
    a camera failure with a successful truth run is 'camera path' (perception or planning on detections)."""
    import numpy as np
    C = {(r["task"], int(r["seed"])): r for r in json.loads(Path(cam).read_text())["episodes"]}
    T = {(r["task"], int(r["seed"])): r for r in json.loads(Path(truth).read_text())["episodes"]} if truth else {}
    out = [f"## Second pack: {name}\n", f"camera `{cam}`, truth `{truth}`.\n",
           "| task | n | camera success | camera pts | truth success | truth pts | classes of camera failures |",
           "|---|---|---|---|---|---|---|"]
    tot = Counter()
    for task in sorted({k[0] for k in C}):
        ks = sorted(k for k in C if k[0] == task)
        cs, ts = [C[k] for k in ks], [T[k] for k in ks if k in T]
        cls = Counter()
        for k in ks:
            c, t = C[k], T.get(k)
            if c.get("success") and not (t and t.get("success") and c["points"] < LOW_FRAC * t["points"]):
                continue
            through = any(str(g[1]).startswith("through:") for g in c.get("planned") or [] if isinstance(g, (list, tuple)))
            if c.get("error"):
                cl = "crash"
            elif through:
                cl = "planner:through_dest_unhandled"
            elif t is not None and not t.get("success"):
                cl = "controller(truth fails too)"
            elif int(c.get("steps") or 0) >= 1200:
                cl = "camera_path:step_limit"
            else:
                cl = "camera_path" + (":low" if c.get("success") else "")
            cls[cl] += 1
            tot[cl] += 1
        out.append(f"| {task} | {len(cs)} | {sum(bool(r.get('success')) for r in cs)}/{len(cs)} | "
                   f"{np.mean([r['points'] for r in cs]):.1f} | {sum(bool(r.get('success')) for r in ts)}/{len(ts)} | "
                   f"{np.mean([r['points'] for r in ts]) if ts else float('nan'):.1f} | "
                   f"{', '.join(f'{a} {b}' for a, b in cls.most_common())} |")
    cs, ts = list(C.values()), list(T.values())
    out.append(f"| **all** | {len(cs)} | {sum(bool(r.get('success')) for r in cs)}/{len(cs)} | "
               f"{_ci([r['points'] for r in cs])} | {sum(bool(r.get('success')) for r in ts)}/{len(ts)} | "
               f"{_ci([r['points'] for r in ts])} | {', '.join(f'{a} {b}' for a, b in tot.most_common())} |")
    out.append("")
    return out


def report(pack: str, truth: str, planner: str, perception: str, out: str, extra_cam: str = "",
           extra_truth: str = "") -> str:
    meta, jobs = load_meta(pack)
    T, P, C = _load_rows(truth), _load_rows(planner), _load_rows(perception)
    lines = []
    w = lines.append
    w(f"# Hidden-like camera-path eval: taxonomy ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())})\n")
    w(f"Pack `{pack}`: {meta['n_tasks']} tasks, {meta['n_jobs']} jobs, bands {meta['bands']}, profiles "
      f"{meta['profiles']}. Points are engine-v2 per rep. Weighted = likelihood-weighted mean (bands {BANDS}).\n")

    def summary(name, rows):
        rs = list(rows.values())
        if not rs:
            return
        succ = sum(bool(r.get("success")) for r in rs)
        err = sum(bool(r.get("error")) for r in rs)
        w(f"| {name} | {len(rs)} | {succ}/{len(rs)} ({100 * succ / len(rs):.0f}%) | {_ci([r.get('points') or 0 for r in rs])} "
          f"| {_wmean(rs, meta):.1f} | {err} |")
    w("## Headline\n")
    w("| path | n | success | mean points [95% CI] | weighted | exceptions |")
    w("|---|---|---|---|---|---|")
    summary("truth (engine goals, true state)", T)
    summary("truth-pplan (true state, judged planner adapter)", P)
    summary("perception (camera path, judged-like)", C)
    for prof in ("public", "eval"):
        sub = {k: v for k, v in C.items() if k[2] == prof}
        summary(f"perception, profile {prof}", sub)
        sub = {k: v for k, v in T.items() if k[2] == prof}
        summary(f"truth, profile {prof}", sub)
    w("")
    w("End reasons per path:\n")
    for name, rows in (("truth", T), ("truth-pplan", P), ("perception", C)):
        if rows:
            er = Counter(r.get("end_reason", "?") for r in rows.values())
            lim = Counter(str((r.get("protective_stop") or {}).get("limit")) for r in rows.values()
                          if r.get("protective_stop"))
            w(f"- {name}: {dict(er)}" + (f"; protective stops by limit {dict(lim)}" if lim else ""))
    w("")
    # family reference points: median truth points over successful reps of the family
    fam_ok = defaultdict(list)
    for k, r in T.items():
        if r.get("success"):
            fam_ok[meta["tasks"][k[0]]["family"]].append(float(r["points"]))
    allok = [x for v in fam_ok.values() for x in v] or [80.0]
    import numpy as np
    ref = {f: float(np.median(v)) for f, v in fam_ok.items()}
    gref = float(np.median(allok))
    for rows in (T, P, C):
        for k, r in rows.items():
            r["_forms"] = meta["tasks"][k[0]]["factors"].get("forms") or []
    cls_rows = []
    for k, c in sorted(C.items()):
        f = meta["tasks"][k[0]]
        res = classify(c, T.get(k), P.get(k), ref.get(f["family"], gref))
        if res is None:
            continue
        cls_rows.append((k, res, f["weight"]))
    n_c = len(C)
    w("## Failure taxonomy (perception path; failed, low-scoring (< 0.8 x truth points), crashed or over the 60 s /act budget)\n")
    w(f"{len(cls_rows)} of {n_c} camera-path reps classified. Points lost = paired truth-run points minus camera "
      f"points (truth success), else the family's median truth-success points minus camera points. "
      f"Weighted lost = sum of lost x likelihood weight; per-rep share = weighted lost / sum of all weights "
      f"(= points the weighted mean would gain if the class were fixed).\n")
    wsum = sum(meta["tasks"][k[0]]["weight"] for k in C) or 1.0
    by = defaultdict(list)
    for k, (cl, sub, lost), wt in cls_rows:
        by[cl].append((k, sub, lost, wt))
    w("| class | reps | share of reps | mean pts lost | total lost | weighted lost | gain on weighted mean |")
    w("|---|---|---|---|---|---|---|")
    for cl, items in sorted(by.items(), key=lambda kv: -sum(x[2] * x[3] for x in kv[1])):
        tl = sum(x[2] for x in items)
        wl = sum(x[2] * x[3] for x in items)
        w(f"| {cl} | {len(items)} | {100 * len(items) / max(n_c, 1):.1f}% | {tl / len(items):.1f} | {tl:.0f} | "
          f"{wl:.0f} | +{wl / wsum:.2f} |")
    w("")
    w("### Subclasses\n")
    w("| class | subclass | reps | mean pts lost | weighted lost | gain on weighted mean | example reps (task seed profile) |")
    w("|---|---|---|---|---|---|---|")
    sub = defaultdict(list)
    for k, (cl, s, lost), wt in cls_rows:
        sub[(cl, s.split("|")[0] if "|" in s else
             s.split(":")[0] + (":" + s.split(":")[1] if s.startswith(("truth:", "no_plan:")) else ""))].append((k, lost, wt))
    ranked = sorted(sub.items(), key=lambda kv: -sum(x[1] * x[2] for x in kv[1]))
    for (cl, s), items in ranked:
        wl = sum(x[1] * x[2] for x in items)
        ex = ", ".join(f"{k[0]} {k[1]} {k[2]}" for k, _, _ in items[:3])
        w(f"| {cl} | {s} | {len(items)} | {sum(x[1] for x in items) / len(items):.1f} | {wl:.0f} | +{wl / wsum:.2f} | {ex} |")
    w("")
    # per-factor table
    w("## Per-factor table (camera path vs truth, mean points per rep; n = camera reps)\n")
    keys = ["band", "family", "n_goals", "stack", "ordered", "decoy", "ref", "goal_poses", "start_pose", "clutter",
            "unused_seat", "nearest_ref", "goal_shapes"]
    for fk in keys:
        groups = defaultdict(list)
        for k, c in C.items():
            groups[meta["tasks"][k[0]]["tags"].get(fk, "?")].append(k)
        groups_p = defaultdict(list)
        for k in C:
            groups_p[k[2]].append(k)
        w(f"**{fk}**\n")
        w("| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |")
        w("|---|---|---|---|---|---|---|---|")
        for val, ks in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            cs = [C[k] for k in ks]
            ts = [T[k] for k in ks if k in T]
            ps = [P[k] for k in ks if k in P]
            cpts = [float(r.get("points") or 0) for r in cs]
            tpts = [float(r.get("points") or 0) for r in ts]
            ppts = [float(r.get("points") or 0) for r in ps]
            w(f"| {val} | {len(cs)} | {sum(bool(r.get('success')) for r in cs)}/{len(cs)} | {_ci(cpts)} | "
              f"{sum(bool(r.get('success')) for r in ts)}/{len(ts)} | {np.mean(tpts) if tpts else float('nan'):.1f} | "
              f"{np.mean(ppts) if ppts else float('nan'):.1f} | "
              f"{(np.mean(tpts) - np.mean(cpts)) if tpts and cpts else float('nan'):.1f} |")
        w("")
    w("**scene profile**\n")
    w("| profile | n | camera success | camera pts [95% CI] | truth success | truth pts | gap |")
    w("|---|---|---|---|---|---|---|")
    for prof in ("public", "eval"):
        ks = [k for k in C if k[2] == prof]
        cs, ts = [C[k] for k in ks], [T[k] for k in ks if k in T]
        cp = [float(r.get("points") or 0) for r in cs]
        tp = [float(r.get("points") or 0) for r in ts]
        if cs:
            w(f"| {prof} | {len(cs)} | {sum(bool(r.get('success')) for r in cs)}/{len(cs)} | {_ci(cp)} | "
              f"{sum(bool(r.get('success')) for r in ts)}/{len(ts)} | {np.mean(tp) if tp else float('nan'):.1f} | "
              f"{(np.mean(tp) - np.mean(cp)) if tp and cp else float('nan'):.1f} |")
    w("")
    # timing
    acts = [float(r.get("act_total_s") or 0) for r in C.values()]
    if acts:
        w(f"/act wall time per rep (camera path, Modal containers, NOT the judged GPU): median {np.median(acts):.1f} s, "
          f"p90 {np.percentile(acts, 90):.1f} s, max {max(acts):.1f} s; reps over 60 s: {sum(a > 60 for a in acts)}.\n")
    # every classified rep
    w("## Every classified rep\n")
    w("| task | seed | profile | class | subclass | camera pts | truth pts | planner pts | steps | weight |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for k, (cl, s, lost), wt in sorted(cls_rows, key=lambda x: (x[1][0], x[1][1])):
        t, p = T.get(k), P.get(k)
        w(f"| {k[0]} | {k[1]} | {k[2]} | {cl} | {s} | {C[k].get('points')} | {t.get('points') if t else '-'} | "
          f"{p.get('points') if p else '-'} | {C[k].get('steps')} | {wt} |")
    w("")
    if extra_cam:
        lines.extend(pair_summary(extra_cam, extra_truth, "configs/fastener_tasks_v3 (team stand-ins)"))
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text)
        cls_json = [{"task": k[0], "seed": k[1], "profile": k[2], "class": cl, "subclass": s, "lost": round(lost, 2),
                     "weight": wt} for k, (cl, s, lost), wt in cls_rows]
        Path(out).with_suffix(".classes.json").write_text(json.dumps(cls_json, indent=1))
    return text


# ------------------------------------------------------------------ gate summary (sub3 measurement gate)

def zero_progress_class(r: dict) -> str:
    """A failed rep with doneness <= 0.05: why nothing got done (from the plan snapshot and the teacher events)."""
    if r.get("error"):
        return "crash"
    if r.get("protective_stop"):
        return "protective_stop:" + str(r["protective_stop"].get("limit"))
    pc = plan_check(r) if r.get("state") != "truth" else {"status": "ok", "issues": []}   # truth: engine goals
    if pc["status"] == "no_plan":
        return "detection_miss(no plan)" if r.get("state") == "perception" else "planner(no plan)"
    if pc["status"] == "wrong" and r.get("state") == "perception" and not (r.get("plan") or {}).get("goals"):
        return "detection_miss(plan empty: goal parts not detected)"
    if pc["status"] == "wrong":
        iss = pc["issues"]
        if r.get("state") == "perception" and ("decoy_picked" in iss or "wrong_kit_id" in iss
                                               or "non_goal_part_picked" in iss):
            return "detection_miss(wrong part/size)"
        return "planner(" + "+".join(iss) + ")"
    if perception_misses(r) and r.get("state") == "perception":
        return "detection_miss(goal part not seen)"
    ev = " | ".join(r.get("events_all") or [])
    if any(p in ev for p in ("grasp missed", "dropped on lift", "laid down for a re-grasp", "caught the shank")):
        return "grasp"
    if any(p in ev for p in ("stalled on", "no IK", "no collision-free")):
        return "place/insert"
    if "estimate suspect" in ev:
        return "detection_miss(target not where perceived)"
    if not ev:
        return "no_attempt"
    return "other"


def _rows(path: str) -> list[dict]:
    doc = json.loads(Path(path).read_text())
    return doc.get("episodes", doc if isinstance(doc, list) else [])


def _n_goals(pack: str | None, task: str, cache: dict) -> int:
    if not pack:
        return 0
    if task not in cache:
        n = 0
        for f in Path(pack).glob("*.json"):
            d = json.loads(f.read_text())
            for t in ([d] if "task_id" in d else d.get("tasks", [])):
                if t["task_id"] == task:
                    n = len(t.get("goals") or (t.get("variants") or [{}])[0].get("goals") or [])
        cache[task] = n
    return cache[task]


def gate_summary(runs: list[tuple[str, str, str, str]], hl_pack: str = "") -> str:
    """runs: (name, camera json, truth json or '', pack dir). Markdown: success/points, end_reason by limit type,
    step-limit counts, n<=2-goal view, the hidden-like likelihood-weighted score (hl packs), zero-progress classes."""
    import numpy as np
    meta = load_meta(hl_pack)[0] if hl_pack else None
    out = ["| run | n | success | mean pts [95% CI] | n<=2-goal pts (n) | 3+-goal pts (n) | hidden-like weighted (n<=2) | "
           "protective stops (by limit) | step_limit | exceptions |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    zp = []
    for name, cam, truth, pack in runs:
        for label, path in ((name + " camera", cam), (name + " truth", truth)):
            if not path or not Path(path).is_file():
                continue
            rs = _rows(path)
            cache: dict = {}
            ng = [_n_goals(pack, r["task"], cache) for r in rs]
            le2 = [float(r.get("points") or 0) for r, n in zip(rs, ng) if n <= 2]
            ge3 = [float(r.get("points") or 0) for r, n in zip(rs, ng) if n >= 3]
            stops = Counter(str((r.get("protective_stop") or {}).get("limit")) for r in rs if r.get("protective_stop"))
            steplim = sum(1 for r in rs if not r.get("success") and int(r.get("steps") or 0) >= 1200)
            wtxt = "-"
            if meta is not None and all(r["task"] in meta["tasks"] for r in rs):
                sel = [(meta["tasks"][r["task"]]["weight"], float(r.get("points") or 0)) for r, n in zip(rs, ng) if n <= 2]
                if sel:
                    wtxt = f"{sum(w * p for w, p in sel) / sum(w for w, _ in sel):.1f}"
            out.append(f"| {label} | {len(rs)} | {sum(bool(r.get('success')) for r in rs)}/{len(rs)} | "
                       f"{_ci([float(r.get('points') or 0) for r in rs])} | "
                       f"{np.mean(le2) if le2 else float('nan'):.1f} ({len(le2)}) | {np.mean(ge3) if ge3 else float('nan'):.1f} ({len(ge3)}) | "
                       f"{wtxt} | {sum(stops.values())} {dict(stops) if stops else ''} | {steplim} | "
                       f"{sum(bool(r.get('error')) for r in rs)} |")
            for r in rs:
                if not r.get("success") and float(r.get("doneness", 1.0) if r.get("doneness") is not None else 1.0) <= 0.05:
                    zp.append((label, r))
    out.append("")
    out.append("Zero-progress reps (failed, final doneness <= 0.05), classified from the plan snapshot and events_all:\n")
    out.append("| run | class | reps | examples (task seed) |")
    out.append("|---|---|---|---|")
    grp = defaultdict(list)
    for label, r in zp:
        grp[(label, zero_progress_class(r))].append(r)
    for (label, cl), rs in sorted(grp.items(), key=lambda kv: (kv[0][0], -len(kv[1]))):
        ex = ", ".join(str(r["task"]) + " " + str(r["seed"]) for r in rs[:3])
        out.append(f"| {label} | {cl} | {len(rs)} | {ex} |")
    out.append("")
    return "\n".join(out)


# ------------------------------------------------------------------ judged-like suite v1 (tools/judged_like.py)

def _fmt(x) -> str:
    return "-" if x is None else f"{x}"


def jl_report(rows: list[dict], name: str, p1=None, p2=None, tilts: bool = False) -> dict:
    """Single-arm JLV1 summary: HLS (90% task-cluster CI, ESS), raw, weighted success, per cell / profile / set,
    P1 / P2 judged-like, projected total, failure classes, protective stops by limit, /act p95, errors, tier C."""
    import numpy as np
    import judged_like as J
    tags = J.load_tags(J.default_sources())
    h = J.hls(rows, tags)
    pub = J.public_block(rows)
    sets = {r.get("set") or (tags[r["task"]]["set"] if r.get("task") in tags else "public") for r in rows}
    lab = {k: v for k, v in J.labels_for(rows).items() if k in sets}
    P1 = pub.get("P1", {}).get("mean", p1)
    P2 = pub.get("P2", {}).get("mean", p2)
    out = {"file": name, "labels": lab, "hls": {k: v for k, v in h.items() if not k.startswith("_")}, "public": pub}
    if h.get("n") and P1 is not None and P2 is not None:
        out["projected_total"] = round(J.projected_total(P1, P2, h["hls"]), 1)
        out["projected_inputs"] = {"P1": P1, "P2": P2, "P_source": "rows" if "P1" in pub else "--p1/--p2"}
    if tilts and h.get("n"):
        out["sensitivity"] = {
            "no_envelope_downweight": J.hls(rows, tags, env_mult=1.0, B=200)["hls"],
            "hard_tilt": J.hls(rows, tags, cells=J.TILTS["hard"], B=200)["hls"],
            "easy_tilt": J.hls(rows, tags, cells=J.TILTS["easy"], B=200)["hls"],
            "eval_share_0": J.hls(rows, tags, eval_share=0.0, B=200)["hls"],
            "eval_share_1": J.hls(rows, tags, eval_share=1.0, B=200)["hls"],
            "prototype_rules_only": J.hls(rows, tags, rules=J.RULES_REF, B=200)["hls"]}
    main = [r for r in rows if not J.tier_c(r) and r.get("jl_tier") != "final"]
    fails = [r for r in main if not r.get("success")]
    out["failure_classes"] = dict(Counter(zero_progress_class(r) if float(r.get("doneness") or 0) <= 0.05 else
                                          ("step_limit" if int(r.get("steps") or 0) >= 1200 else "partial")
                                          for r in fails).most_common())
    out["protective_stops"] = dict(Counter(str((r.get("protective_stop") or {}).get("limit"))
                                           for r in main if r.get("protective_stop")))
    acts = [float(r["act_max_ms"]) for r in main if r.get("act_max_ms") is not None]
    out["act_max_ms_p95"] = round(float(np.percentile(acts, 95)), 1) if acts else None
    out["errors"] = sum(bool(r.get("error")) for r in main)
    tc = [r for r in rows if J.tier_c(r)]
    if tc:
        out["tier_c"] = {"n": len(tc), "raw": round(float(np.mean([float(r.get("points") or 0) for r in tc])), 1),
                         "hls": J.hls([dict(r, stress=0, perturb="", jl_tier="") for r in tc], tags, B=200).get("hls"),
                         "note": "robustness only, never HLS"}
    fs = J.final_slice(rows)
    if fs:
        out["final_slice"] = fs
    return out


def _print_report(o: dict) -> None:
    h = o["hls"]
    lab = o["labels"]
    print(f"== {o['file']}  [{', '.join(f'{k}: {v}' for k, v in lab.items())}]")
    if h.get("n"):
        print(f"HLS {h['hls']} 90% [{h['ci90'][0]}, {h['ci90'][1]}]  ESS {h['ess']}  n={h['n']} reps / {h['n_tasks']} tasks "
              f"(excluded {h['n_excl']}, off-envelope {h['n_off']})  raw {h['raw']}  weighted success {h['succ']}")
        print("  cells:   " + "  ".join(f"{c} {_fmt(v['hls'])} (n={v['n']})" for c, v in h["cells"].items()))
        print("  profile: " + "  ".join(f"{g} {v['hls']} (n={v['n']}, raw {v['raw']})" for g, v in h["profiles"].items()))
        print("  sets:    " + "  ".join(f"{g} {_fmt(v['hls'])} (n={v['n']}, mass {v['mass']})" for g, v in h["sets"].items()))
    for k, v in o["public"].items():
        print(f"{k} judged-like {v['mean']} 90% [{v['ci90'][0]}, {v['ci90'][1]}]  n={v['n']} {v['profiles']}  "
              f"raw {v['raw']}  success {v['succ']}")
    if "projected_total" in o:
        print(f"projected total (P1 + P2 + 6 x HLS) / 8 = {o['projected_total']}  inputs {o['projected_inputs']}")
    if "sensitivity" in o:
        print("sensitivity HLS: " + json.dumps(o["sensitivity"]))
    print(f"failures {o['failure_classes']}  stops {o['protective_stops']}  act_max p95 {o['act_max_ms_p95']} ms  "
          f"errors {o['errors']}")
    if "tier_c" in o:
        print(f"tier C (robustness, not HLS): {o['tier_c']}")
    if "final_slice" in o:
        print("final-day slice: " + json.dumps(o["final_slice"]))


def jl_main(a) -> None:
    import judged_like as J
    if a.cmd == "jl-build":
        if not a.engine:
            raise SystemExit("--engine (or RC_ENGINE) is required: the public tasks are read from it")
        summ = J.build_suite(a.engine)
        print(json.dumps(summ, indent=1))
        if a.validate:
            import subprocess
            man = J.load_manifest()
            bad = 0
            for name, spec in man["packs"].items():
                p = subprocess.run([sys.executable, __file__, "jl-validate", str(J.JL_DIR / spec["dir"]),
                                    "--seeds", str(a.seeds)], capture_output=True, text=True,
                                   env=dict(os.environ, RC_ENGINE=a.engine))
                print(p.stdout.strip() or p.stderr[-2000:])
                bad += p.returncode != 0
            if bad:
                raise SystemExit(f"{bad} pack(s) failed validation")
    elif a.cmd == "jl-validate":
        r = J.validate_pack(a.pack, a.seeds)
        print(json.dumps(r))
        if r["errors"]:
            raise SystemExit(1)
    elif a.cmd == "jl-run":
        r = J.run_round(a.round, a.arm, a.tier, a.engine, repo=a.repo, weights=a.weights, cfg=a.cfg,
                        purpose=a.purpose, gpu=a.gpu, gpus=a.gpus, modal_profile=a.modal_profile, state=a.state,
                        results_dir=a.results, perturb=a.perturb, dry_run=a.dry_run)
        print(json.dumps(r, indent=1))
        if not a.dry_run:
            rows = J.read_rows(r["merged"])
            o = jl_report(rows, Path(r["merged"]).name)
            _print_report(o)
            Path(r["merged"]).with_suffix(".json").write_text(json.dumps(o, indent=1, default=str))
    elif a.cmd == "jl-score":
        ra = J.read_rows(a.rows[0])
        fa = [r for f in a.final[:1] for r in J.read_rows(f)]
        oa = jl_report(ra + fa, Path(a.rows[0]).name, a.p1, a.p2, a.tilts)
        _print_report(oa)
        res = {"A": oa}
        if len(a.rows) > 1:
            rb = J.read_rows(a.rows[1])
            fb = [r for f in a.final[1:2] for r in J.read_rows(f)]
            ob = jl_report(rb + fb, Path(a.rows[1]).name, a.p1, a.p2, a.tilts)
            _print_report(ob)
            d = J.paired(ra + fa, rb + fb, J.load_tags(J.default_sources()))
            res.update(B=ob, paired=d)
            print(f"== paired {Path(a.rows[1]).name} - {Path(a.rows[0]).name} (n common {d['n_common']}):")
            for k in ("dHLS", "dP1", "dP2", "dTotal", "dFinalSucc"):
                if k in d:
                    print(f"  {k} {d[k]['d']:+} 90% [{d[k]['ci90'][0]:+}, {d[k]['ci90'][1]:+}]"
                          + (f"  n={d[k]['n']}" if "n" in d[k] else ""))
            print(f"  decision: {d['decision']}")
        if a.json:
            Path(a.json).write_text(json.dumps(res, indent=1, default=str))
    elif a.cmd == "jl-retire":
        rows = J.load_rounds()
        if a.round not in rows:
            raise SystemExit(f"no round {a.round}")
        r = dict(rows[a.round], retired=True, retired_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        J.append_round(r)
        print(json.dumps(r))
    elif a.cmd == "jl-anchor":
        row = {"artifact": a.artifact, "round": a.round, "hls": a.hls, "lb_hidden_aggregate": a.lb_hidden,
               "lb_total": a.lb_total, "note": a.note, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        p = Path(a.log)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        print(json.dumps(row))
        if len(rows) >= 2:
            import numpy as np
            x = np.array([r["hls"] for r in rows])
            y = np.array([r["lb_hidden_aggregate"] for r in rows])
            dx, dy = np.diff(x), np.diff(y)
            print(f"{len(rows)} anchors; residual (LB - HLS) mean {float((y - x).mean()):+.1f}; paired-delta slope "
                  f"dLB/dHLS {float((dx @ dy) / max(dx @ dx, 1e-9)):.2f} over {len(dx)} steps "
                  "(each LB hidden aggregate is 16 reps, about +-17: change weights only on a consistent slope)")


# ------------------------------------------------------------------ CLI

def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("--src", default="/home/deploy/robotics_hack/runs/tasks/train")
    b.add_argument("--out", default=str(ROOT / "configs" / "fastener_tasks_hl1"))
    b.add_argument("--hard-share", type=float, default=HARD_SHARE)
    b.add_argument("--validate", action="store_true", help="load every task with the engine (needs RC_ENGINE)")
    r = sp.add_parser("run")
    r.add_argument("--pack", default=str(ROOT / "configs" / "fastener_tasks_hl1"))
    r.add_argument("--state", default="truth", choices=["truth", "truth-planner", "truth-pplan", "perception"])
    r.add_argument("--limit", type=int, default=4)
    r.add_argument("--tasks", default="")
    r.add_argument("--out", default="")
    rp = sp.add_parser("report")
    rp.add_argument("--pack", default=str(ROOT / "configs" / "fastener_tasks_hl1"))
    rp.add_argument("--truth", default="")
    rp.add_argument("--planner", default="")
    rp.add_argument("--perception", required=True)
    rp.add_argument("--out", default="")
    rp.add_argument("--extra-cam", default="", help="a tools/modal_eval.py camera run (e.g. the v3 pack)")
    rp.add_argument("--extra-truth", default="")
    g = sp.add_parser("gate")
    g.add_argument("--run", action="append", default=[], help="NAME:CAM.json:TRUTH.json:PACKDIR (truth may be empty)")
    g.add_argument("--hl-pack", default="")
    jb = sp.add_parser("jl-build", help="JLV1 packs (configs/judged_like_v1/build/*) from the manifest")
    jb.add_argument("--engine", default=os.environ.get("RC_ENGINE", ""))
    jb.add_argument("--validate", action="store_true", help="engine episode draws per task, every pack")
    jb.add_argument("--seeds", type=int, default=4)
    jv = sp.add_parser("jl-validate", help="engine check of one built pack (own process)")
    jv.add_argument("pack")
    jv.add_argument("--seeds", type=int, default=4)
    jr = sp.add_parser("jl-run", help="one arm of a JLV1 round on Modal")
    jr.add_argument("--round", required=True)
    jr.add_argument("--arm", required=True)
    jr.add_argument("--tier", default="quick", choices=["quick", "full", "final"])
    jr.add_argument("--engine", required=True, help="engine dir (60b22ac or later)")
    jr.add_argument("--repo", default="", help="the arm's worktree (default: this tree)")
    jr.add_argument("--weights", default="", help="RC_WEIGHTS_DIR for the arm")
    jr.add_argument("--cfg", default="", help="TeacherConfig overrides (JSON) for the arm")
    jr.add_argument("--purpose", default="select", choices=["select", "debug"])
    jr.add_argument("--gpu", default=os.environ.get("RC_MODAL_GPU", "RTX-PRO-6000,L40S"))
    jr.add_argument("--gpus", type=int, default=4)
    jr.add_argument("--modal-profile", default=os.environ.get("MODAL_PROFILE", ""))
    jr.add_argument("--state", default="perception", choices=["perception", "truth", "truth-pplan"])
    jr.add_argument("--results", default="/home/deploy/team/results")
    jr.add_argument("--perturb", default="", help="final tier: PR #20 spec (default: the manifest's); 'none' = off")
    jr.add_argument("--dry-run", action="store_true")
    js = sp.add_parser("jl-score", help="HLS / P1 / P2 / projected total; paired with a second file")
    js.add_argument("rows", nargs="+", help="ROWS_A [ROWS_B] (.jsonl or .json)")
    js.add_argument("--final", nargs="*", default=[], help="final-tier rows (A [B]) for the final-day slice")
    js.add_argument("--p1", type=float, default=None, help="P1 when the rows carry no public block")
    js.add_argument("--p2", type=float, default=None)
    js.add_argument("--tilts", action="store_true", help="also report the sensitivity variants")
    js.add_argument("--json", default="", help="write the summary here")
    jt = sp.add_parser("jl-retire", help="mark a round retired (its rows become debug / training data)")
    jt.add_argument("--round", required=True)
    ja = sp.add_parser("jl-anchor", help="log one scored submission: HLS vs the leaderboard AGGREGATE hidden mean")
    ja.add_argument("--artifact", required=True)
    ja.add_argument("--round", required=True)
    ja.add_argument("--hls", type=float, required=True)
    ja.add_argument("--lb-hidden", type=float, required=True, help="aggregate mean over the hidden tasks, never per id")
    ja.add_argument("--lb-total", type=float, required=True)
    ja.add_argument("--note", default="")
    ja.add_argument("--log", default="/home/deploy/team/results/jlv1_anchors.jsonl")
    a = ap.parse_args()
    if a.cmd.startswith("jl-"):
        jl_main(a)
        return
    if a.cmd == "gate":
        print(gate_summary([tuple(x.split(":")) for x in a.run], a.hl_pack))
        return
    if a.cmd == "build":
        meta = build(Path(a.src), Path(a.out), hard_share=a.hard_share)
        print(json.dumps({k: v for k, v in meta.items() if k != "tasks"}, indent=1))
        if a.validate:
            from tools.fastener_pack import load_pack
            print("validated", len(load_pack(a.out)), "tasks with the engine")
    elif a.cmd == "run":
        meta, jobs = load_meta(a.pack)
        if a.tasks:
            jobs = [j for j in jobs if j[0] in a.tasks.split(",")]
        jobs = jobs[: a.limit]
        init_worker(a.state, a.pack)
        rows = []
        for j in jobs:
            row = run_job(j)
            rows.append(row)
            print(f"[hl] {row['task']:28s} s{row['seed']} {row['profile']:6s} {'OK ' if row.get('success') else 'no '} "
                  f"{row.get('points', 0):6.1f} pts {row.get('steps', 0):4d} st {row.get('error', '')}", flush=True)
        if a.out:
            Path(a.out).write_text(json.dumps({"episodes": rows}, indent=1, default=str))
    else:
        print(report(a.pack, a.truth, a.planner, a.perception, a.out, a.extra_cam, a.extra_truth))


if __name__ == "__main__":
    main()
