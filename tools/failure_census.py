"""Failure census: large-N, clustered failure analysis of the shipping teacher on hidden-like stand-ins.

Three steps (episodes run through PR #55's tools/eval_suite_modal.py, i.e. `eval_suite_fastener.run_job`, the
judged-like package path with plan snapshots mapped onto the true parts):

1. packs (Modal, one container per generator seed): fresh v4 stand-in packs from tools/gen_standins.py (with its
   seated-goal feasibility check), renamed `c<seed>_<i>_<family>` and merged into one pack folder with the v3
   tasks, plus meta/jobs.json = (task, seed, profile) with 3/4 public and 1/4 wide (`eval`) profile jobs.

       modal run tools/failure_census.py::packs --gen-seeds 30-59 --ep-seeds 3000-3003 \
           --v3-seeds 3000-3007 --out configs/census_v4

2. run (not in this file): tools/eval_suite_modal.py --pack configs/census_v4 --state perception|truth
   writes <out>.jsonl rows (end_reason, protective_stop, events_all, phases_tail, plan_notes, plan, goals, steps).

3. cluster: join camera rows with truth rows on (task, seed, profile), give every failed / low-scoring camera
   episode a signature (goal kind x part kind/pose x end_reason x last skill/event x perception-vs-truth error),
   rank clusters by points lost, 3 repro (task, seed, profile) each, owning lane, perception-vs-controller label.

       python tools/failure_census.py cluster --cam results/census_cam.jsonl --truth results/census_truth.jsonl \
           --out notes/FAILURE_CENSUS.md

Points are the engine's own (engine-v2). "Lost" = reference points - camera points, reference = the best score
seen for that task family (success-level ~100) or 100 when unknown; see `ref_points`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SMALL_KITS = {"nut_m12", "washer_m12", "washer_m16", "washer_m20"}   # main ce1f7b5 cannot grasp these even on truth
REF_SUCCESS = 100.0       # nominal points of a clean success (engine-v2 scores ~95-110 on a success)

# ------------------------------------------------------------------ 1. packs (Modal)
try:
    import modal
except ImportError:  # noqa: SIM105  (cluster runs without modal)
    modal = None

if modal is not None:
    ENGINE = Path(os.environ.get("RC_ENGINE", "/home/deploy/team/pack-60b22ac/x/reality-check-practice/engine"))
    IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "notes", "configs/census*"]
    gen_image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0")
        .pip_install("mujoco==4.0.1", "numpy==2.5.5", "scipy==1.18.1", "pyyaml==6.0.4", "pillow==13.0.0",
                     "opencv-python-headless==5.1.0.95")
        .env({"RC_ENGINE": "/engine", "RC_STORE": "/tmp/rc", "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa",
              "OMP_NUM_THREADS": "1"})
        .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
        .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
    )
    app = modal.App("ghost-failure-census", image=gen_image)

    @app.function(cpu=1.0, memory=2048, timeout=1800, retries=1)
    def gen_pack(seed: int) -> dict:
        import subprocess
        out = f"/tmp/pack_{seed}"
        p = subprocess.run([sys.executable, "/repo/tools/gen_standins.py", "--seed", str(seed), "--out", out],
                           cwd="/repo", capture_output=True, text=True)
        files = {f.name: f.read_text() for f in Path(out).glob("*.json")} if p.returncode == 0 else {}
        prof = Path(out) / "profiles" / "eval.json"
        return {"seed": seed, "rc": p.returncode, "files": files, "profile": prof.read_text() if prof.exists() else "",
                "log": p.stdout[-3000:] + p.stderr[-3000:]}

    @app.local_entrypoint()
    def packs(gen_seeds: str = "30-59", ep_seeds: str = "3000-3003", v3_seeds: str = "3000-3007",
              out: str = "configs/census_v4", wide_every: int = 4, v3_dir: str = "configs/fastener_tasks_v3"):
        seeds = _parse_seeds(gen_seeds)
        res = list(gen_pack.map(seeds, order_outputs=False, return_exceptions=True))
        build_pack(res, Path(out), _parse_seeds(ep_seeds), _parse_seeds(v3_seeds), wide_every, Path(v3_dir))


def _parse_seeds(text: str) -> list[int]:
    out = []
    for part in str(text).split(","):
        if not part:
            continue
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def build_pack(results: list, out: Path, ep_seeds: list[int], v3_seeds: list[int], wide_every: int,
               v3_dir: Path) -> None:
    """Merge generated packs into one folder (ids c<seed>_...), copy the v3 tasks, write meta/jobs.json.

    Profile per job: every `wide_every`-th (task, seed) job of the generated tasks (by a stable index) runs on the
    wide profile ('eval'), the rest on 'public'; v3 jobs are all public (comparable with earlier v3 numbers)."""
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.json"):
        old.unlink()
    (out / "profiles").mkdir(exist_ok=True)
    (out / "meta").mkdir(exist_ok=True)
    gen_ids, profile = [], ""
    for r in results:
        if isinstance(r, Exception) or not r.get("files"):
            print("[census] pack failed:", r if isinstance(r, Exception) else (r["seed"], r["rc"], r["log"][-800:]))
            continue
        profile = profile or r["profile"]
        for name, text in sorted(r["files"].items()):
            doc = json.loads(text)
            tid = re.sub(r"^v4_", f"c{r['seed']}_", doc["task_id"])[:32].rstrip("_")
            doc["task_id"] = tid
            doc["description"] = doc.get("description", "") + f" [gen seed {r['seed']}]"
            (out / f"{tid}.json").write_text(json.dumps(doc, indent=1) + "\n")
            gen_ids.append(tid)
    (out / "profiles" / "eval.json").write_text(profile)
    v3_ids = []
    for p in sorted(v3_dir.glob("*.json")):
        doc = json.loads(p.read_text())
        (out / p.name).write_text(p.read_text())
        v3_ids.append(doc["task_id"])
    jobs, k = [], 0
    for t in sorted(gen_ids):
        for s in ep_seeds:
            jobs.append([t, s, "eval" if wide_every > 0 and k % wide_every == wide_every - 1 else "public"])
            k += 1
    jobs += [[t, s, "public"] for t in v3_ids for s in v3_seeds]
    (out / "meta" / "jobs.json").write_text(json.dumps(jobs))
    print(f"[census] {len(gen_ids)} generated + {len(v3_ids)} v3 tasks, {len(jobs)} jobs "
          f"({sum(j[2] == 'eval' for j in jobs)} wide) -> {out}")


def split_jobs(pack: Path, shares: dict[str, float], truth_n: int = 0, seed: int = 0) -> None:
    """Write sibling packs <pack>_<name> (same tasks, own meta/jobs.json) so separate modal runs (CPU / GPU / truth)
    take disjoint (camera) or sampled (truth) job subsets. Deterministic interleave, so every shard has the same mix."""
    import random
    import shutil
    jobs = json.loads((pack / "meta" / "jobs.json").read_text())
    names = list(shares)
    acc = {n: 0.0 for n in names}
    parts = {n: [] for n in names}
    for j in jobs:                       # largest-remainder interleave
        for n in names:
            acc[n] += shares[n]
        n = max(names, key=lambda x: acc[x])
        acc[n] -= 1.0
        parts[n].append(j)
    if truth_n:
        parts["truth"] = random.Random(seed).sample(jobs, min(truth_n, len(jobs)))
    for n, js in parts.items():
        d = pack.parent / f"{pack.name}_{n}"
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(pack, d)
        (d / "meta" / "jobs.json").write_text(json.dumps(js))
        print(f"[census] {d}: {len(js)} jobs")


# ------------------------------------------------------------------ 3. cluster

def load_rows(paths: list[str]) -> dict:
    rows = {}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rows[(r["task"], int(r["seed"]), r.get("profile", "public"))] = r
    return rows


def goal_kind(g: dict, ordered: bool, n: int) -> str:
    seat, on = g.get("seat") or "", g.get("on") or ""
    if seat.startswith("bore") and on:
        k = "bolt_through_washer"
    elif on:
        k = "washer_on_bolt"
    elif seat.startswith("bore"):
        k = "washer_over_hole" if "washer" in (g.get("kit") or g.get("part") or "") else "bolt_in_hole"
    elif seat.startswith("hex"):
        k = "nut_in_pocket"
    elif seat == "tray" and g.get("pose"):
        k = "tray_standing"
    else:
        k = "tray"
    return k


def task_class(r: dict) -> str:
    tg = r.get("truth_goals") or []
    n = len(tg)
    o = "ordered" if r.get("task_ordered") else "unordered"
    decoy = "+decoy" if r.get("decoys") else ""
    return f"{n}goal-{o}{decoy}" if n > 1 else f"1goal{decoy}"


def start_pose(r: dict, kit: str) -> str:
    """The perceived start pose class of a goal part at plan time (camera run), else ''."""
    plan = r.get("plan") or {}
    for s in plan.get("seen") or []:
        if s.get("true_kit") == kit or s.get("kit") == kit:
            return s.get("pose") or ""
    return ""


def failing_goal(r: dict) -> dict | None:
    """The first unmet engine goal, joined with its truth goal record (kit, seat, on, pose)."""
    goals = r.get("goals") or []
    tg = {g["part"]: g for g in (r.get("truth_goals") or [])}
    for g in goals:
        if not g.get("met"):
            t = dict(tg.get(g["part"], {}))
            t.setdefault("part", g["part"])
            t["distance"] = g.get("distance")
            return t
    return None


EVENT_TAGS = [   # (regex on the teacher event text, tag), in diagnostic priority order (first tag present wins)
    (r"skill error", "skill_error"), (r"no IK", "no_ik"), (r"dropped", "dropped"), (r"watchdog", "watchdog"),
    (r"stalled on the shank", "shank_stall"), (r"stalled on the pocket", "pocket_stall"),
    (r"laid down for a re", "regrasp_laydown"), (r"still 'on_edge' after", "on_edge_unflipped"),
    (r"grasp missed", "grasp_miss"), (r"estimate suspect", "suspect_skip"),
    (r"placed \(own estimate; perception stale\)", "placed_stale"), (r"stale", "stale_track"),
    (r"carry path blocked", "path_blocked"), (r"protective|safety|governor", "safety"),
    (r"centred by", "squeeze"), (r"round \d+ for", "retry_round"), (r"attempt \d+ state", "attempt"),
]


def event_counts(r: dict) -> Counter:
    c = Counter()
    for e in r.get("events_all") or r.get("events") or []:
        t = str(e)
        for pat, tag in EVENT_TAGS:
            if re.search(pat, t):
                c[tag] += 1
                break
    return c


def last_event_tag(r: dict) -> str:
    """The most diagnostic event of the episode (priority order of EVENT_TAGS); grasp misses bucketed by count."""
    c = event_counts(r)
    if not c:
        return "none"
    for _, tag in EVENT_TAGS:
        if c.get(tag):
            if tag == "grasp_miss":
                return "grasp_miss" + ("x3+" if c[tag] >= 3 else "")
            return tag
    return "other"


def last_phase(r: dict) -> str:
    ph = r.get("phases_tail") or []
    return str(ph[-1][1]).split(":")[0] if ph else "nophase"


def max_attempts(r: dict) -> int:
    a = r.get("attempts") or {}
    return max([int(v) for v in a.values()] or [0])


def perception_error(r: dict) -> str:
    """Perception-vs-truth label at plan time from the camera run's plan snapshot."""
    plan = r.get("plan")
    if not plan:
        return "noplan"
    if plan.get("error"):
        return "plan_err"
    tg = r.get("truth_goals") or []
    goals = plan.get("goals") or []
    true_kits = sorted(g.get("kit", "") for g in tg)
    if len(goals) < len(tg):
        return "goal_missing"
    bad_kit = [g for g in goals if g.get("kit") and g.get("true_kit") and g["kit"] != g["true_kit"]]
    if bad_kit:
        return "wrong_kit"
    planned_true = sorted(g.get("true_kit", "") for g in goals)
    if planned_true != true_kits:
        return "wrong_part"
    tseat = {(g.get("kit"), g.get("seat") or "", g.get("on") or "") for g in tg}
    for g in goals:
        on_kit = ""
        if g.get("on_true"):
            on_kit = (plan.get("truth") or {}).get(g["on_true"], "")
        if (g.get("true_kit"), g.get("seat") or "", on_kit) not in tseat and \
           (g.get("true_kit"), g.get("seat") or "", "") not in tseat:
            return "wrong_seat"
    xy = [g.get("xy_mm") or 0 for g in goals]
    if xy and max(xy) > 25:
        return "pos_err>25mm"
    seen_kits = [s.get("true_kit") for s in plan.get("seen") or []]
    dup = [k for k, c in Counter(seen_kits).items() if c > 1]
    if dup:
        return "dup_track"
    se = plan.get("seat_err_mm") or {}
    if se and max(se.values()) > 8:
        return "seat_err>8mm"
    return "ok"


def signature(r: dict) -> dict:
    fg = failing_goal(r) or {}
    kit = fg.get("kit") or fg.get("part") or ""
    shape = kit.split("_")[0] if kit else "-"
    gk = goal_kind(fg, bool(r.get("task_ordered")), len(r.get("truth_goals") or [])) if fg else "allmet"
    er = r.get("end_reason") or ("exception" if r.get("error") else "?")
    stop = (r.get("protective_stop") or {}).get("limit", "") if isinstance(r.get("protective_stop"), dict) else ""
    return {"goal_kind": gk, "part": shape, "kit": kit, "pose": start_pose(r, kit) or "?", "end_reason": er,
            "stop": stop, "event": last_event_tag(r), "phase": last_phase(r), "perc": perception_error(r),
            "task_class": task_class(r), "attempts": max_attempts(r), "perturb": r.get("perturb") or ""}


def cluster_key(sig: dict) -> tuple:
    er = sig["end_reason"] + (f"/{sig['stop']}" if sig["stop"] else "")
    perc = sig["perc"] if sig["perc"] not in ("ok",) else "perc_ok"
    return (sig["goal_kind"], sig["part"], sig["pose"], er, sig["phase"], sig["event"], perc, sig["kit"])


def owner(sig: dict, truth_ok: bool | None) -> str:
    """Owning lane. truth_ok: the same (task, seed, profile) under --state truth (true parts, engine goals) succeeded
    (True), failed (False) or was not run (None). Camera fail + truth ok = perception/planner side."""
    gk, ev, pose, perc, kit = sig["goal_kind"], sig["event"], sig["pose"], sig["perc"], sig["kit"]
    if sig["end_reason"] == "exception" or ev == "skill_error":
        return "Ian (runtime/skill exception)"
    if truth_ok:
        if perc in ("goal_missing", "wrong_seat"):
            return "planner (Ian)"
        if ev in ("placed_stale", "stale_track"):
            return "Alex (stale-track reset)"
        if kit == "bolt_m30x100":
            return "Alex (M30 lying bolt) / Ian (perception)"
        return "Ian (perception)"
    if truth_ok is None and perc in ("goal_missing", "wrong_seat"):
        return "planner (Ian)? (no truth twin)"
    if truth_ok is None and perc in ("wrong_kit", "wrong_part", "dup_track", "pos_err>25mm"):
        return "Ian (perception)? (no truth twin)"
    if sig["end_reason"] == "protective_stop":
        return "Ian (safety governor)"
    if gk == "washer_on_bolt" or ev == "shank_stall":
        return "Alex (washer-on-bolt)"
    if kit == "bolt_m30x100":
        return "Alex (M30 lying bolt)"
    if ev in ("placed_stale", "stale_track"):
        return "Alex (stale-track reset)"
    if gk == "bolt_through_washer":
        return "Tejas G1 (bolt-through-washer)"
    if pose in ("leaning", "on_edge", "tilted") or ev == "on_edge_unflipped":
        return "Tejas G1 (on-edge/leaning pickup)"
    if ev in ("dropped", "regrasp_laydown", "no_ik"):
        return "Tejas G1 (drop-regrasp)"
    if ev.startswith("grasp_miss") or ev in ("suspect_skip", "retry_round"):
        return "Tejas G1 (small-part grasp) + Alex (watchdog: stop looping)"
    if ev == "pocket_stall":
        return "Tejas G1 (pocket seating)"
    if sig["task_class"].startswith(("3goal", "2goal-ordered")):
        return "Tejas G1 (sort/ordered multi-goal)"
    return "Tejas G1 (best-effort placement)"


def ref_points(rows_truth: dict, key) -> float:
    t = rows_truth.get(key)
    if t is not None and t.get("success"):
        return max(float(t.get("points") or 0.0), REF_SUCCESS * 0.9)
    return REF_SUCCESS


def is_failure(r: dict, ref: float) -> bool:
    return (not r.get("success")) or float(r.get("points") or 0.0) < 0.6 * ref


def clusters(cam: dict, truth: dict) -> tuple[list[dict], dict]:
    cl = defaultdict(lambda: {"n": 0, "lost": 0.0, "rows": [], "truth_ok": 0, "truth_n": 0, "sig": None,
                              "owners": Counter()})
    tot = {"n": len(cam), "succ": 0, "pts": 0.0, "lost": 0.0, "fail": 0}
    for key, r in cam.items():
        ref = ref_points(truth, key)
        pts = float(r.get("points") or 0.0)
        tot["succ"] += bool(r.get("success"))
        tot["pts"] += pts
        if not is_failure(r, ref):
            continue
        tot["fail"] += 1
        sig = signature(r)
        ck = cluster_key(sig)
        t = truth.get(key)
        tok = None if t is None else bool(t.get("success"))
        c = cl[ck]
        c["n"] += 1
        lost = max(0.0, ref - pts)
        c["lost"] += lost
        tot["lost"] += lost
        c["rows"].append((lost, key, sig))
        c["sig"] = c["sig"] or sig
        if tok is not None:
            c["truth_n"] += 1
            c["truth_ok"] += tok
        c["owners"][owner(sig, tok)] += 1
    out = []
    for ck, c in cl.items():
        c["key"] = ck
        c["rows"].sort(key=lambda x: -x[0])
        _cluster_owner(c)
        out.append(c)
    out.sort(key=lambda c: -c["lost"])
    return out, tot


def coarse(c: dict) -> tuple:
    """Coarser grouping for the headline table: goal kind x part x end_reason x perception label."""
    gk, part, pose, er, ph, ev, perc, kit = c["key"]
    return (gk, kit or part, er.split("/")[0], ev.replace("x3+", ""))


def label(c: dict) -> str:
    if c["truth_n"] == 0:
        return "unknown (no truth row)"
    f = c["truth_ok"] / c["truth_n"]
    if f >= 0.7:
        return f"PERCEPTION (truth ok {c['truth_ok']}/{c['truth_n']})"
    if f <= 0.3:
        return f"CONTROLLER (truth fails {c['truth_n'] - c['truth_ok']}/{c['truth_n']})"
    return f"MIXED (truth ok {c['truth_ok']}/{c['truth_n']})"


def _repros(c: dict, k: int = 3) -> str:
    seen, out = set(), []
    for lost, key, sig in c["rows"]:
        if key[0] in seen:
            continue
        seen.add(key[0])
        out.append(f"{key[0]} s{key[1]}{' wide' if key[2] == 'eval' else ''}"
                   f"{' [' + sig['perturb'] + ']' if sig.get('perturb') else ''}")
        if len(out) == k:
            break
    return "; ".join(out)


def merge_coarse(fine: list[dict]) -> list[dict]:
    m = {}
    for c in fine:
        k = coarse(c)
        d = m.setdefault(k, {"key": k, "n": 0, "lost": 0.0, "rows": [], "truth_ok": 0, "truth_n": 0,
                             "owners": Counter(), "fine": Counter(), "events": Counter(), "phases": Counter(),
                             "poses": Counter(), "percs": Counter()})
        d["n"] += c["n"]
        d["lost"] += c["lost"]
        d["rows"] += c["rows"]
        d["truth_ok"] += c["truth_ok"]
        d["truth_n"] += c["truth_n"]
        d["owners"] += c["owners"]
        d["fine"][c["key"]] += c["n"]
        for _, _, sig in c["rows"]:
            d["events"][sig["event"]] += 1
            d["phases"][sig["phase"]] += 1
            d["poses"][sig["pose"]] += 1
            d["percs"][sig["perc"]] += 1
    out = sorted(m.values(), key=lambda d: -d["lost"])
    for d in out:
        d["rows"].sort(key=lambda x: -x[0])
        _cluster_owner(d)
    return out


def _cluster_owner(c: dict) -> None:
    """Owner from the cluster's truth label (rows without a truth twin inherit it), majority over its rows."""
    tok = None
    if c["truth_n"]:
        f = c["truth_ok"] / c["truth_n"]
        tok = True if f >= 0.7 else False if f <= 0.3 else None
    c["owners"] = Counter(owner(sig, tok) for _, _, sig in c["rows"])


def _top(cnt: Counter, k: int = 3) -> str:
    return ", ".join(f"{a} {b}" for a, b in cnt.most_common(k))


def table(cs: list[dict], tot: dict, top: int, title: str) -> list[str]:
    L = [f"### {title}", "",
         "| # | goal kind | part | end_reason | key event | perception@plan (top) | n | pts lost | % of lost | truth label | "
         "last phase (top) | start pose | owner | repro (task seed) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, c in enumerate(cs[:top], 1):
        gk, part, er, ev = c["key"]
        L.append(f"| {i} | {gk} | {part} | {er} | {ev} | {_top(c['percs'], 2)} | {c['n']} | {c['lost']:.0f} | "
                 f"{100 * c['lost'] / max(tot['lost'], 1e-9):.1f} | {label(c)} | {_top(c['phases'], 2)} | "
                 f"{_top(c['poses'], 2)} | {c['owners'].most_common(1)[0][0]} | "
                 f"{_repros(c)} |")
    return L


def by_factor(cam: dict) -> list[str]:
    acc = defaultdict(lambda: [0, 0, 0.0])
    for key, r in cam.items():
        fs = [f"profile={key[2]}", f"class={task_class(r)}", f"pack={'v4' if re.match(r'c[0-9]+_', key[0]) else 'v3'}"]
        if r.get("perturb"):
            fs.append(f"perturb={r['perturb']}")
        small = any((g.get("kit") or "") in SMALL_KITS for g in r.get("truth_goals") or [])
        fs.append(f"small_part_goal={'yes' if small else 'no'}")
        for f in fs:
            a = acc[f]
            a[0] += 1
            a[1] += bool(r.get("success"))
            a[2] += float(r.get("points") or 0)
    L = ["| factor | n | success | mean pts |", "|---|---|---|---|"]
    for f in sorted(acc):
        n, s, p = acc[f]
        L.append(f"| {f} | {n} | {100 * s / n:.1f}% | {p / n:.1f} |")
    return L


def goal_table(cam: dict, truth: dict | None = None) -> list[str]:
    """Goal-level met rate per (goal kind, kit): camera rows, and every truth-state row (its own random subset)."""
    def tally(rows: dict) -> dict:
        acc = defaultdict(lambda: [0, 0])
        for r in rows.values():
            tg = {g["part"]: g for g in (r.get("truth_goals") or [])}
            for g in r.get("goals") or []:
                tr = dict(tg.get(g["part"], {"part": g["part"]}))
                a = acc[(goal_kind(tr, False, 0), tr.get("kit") or g["part"])]
                a[0] += 1
                a[1] += bool(g.get("met"))
        return acc
    ca, ta = tally(cam), tally(truth or {})
    L = ["| goal kind | kit | goals (camera) | met (camera) | goals (truth state) | met (truth state) |",
         "|---|---|---|---|---|---|"]
    for k in sorted(ca, key=lambda k: ca[k][1] / ca[k][0]):
        n, m = ca[k]
        tn, tm = ta.get(k, (0, 0))
        L.append(f"| {k[0]} | {k[1]} | {n} | {100 * m / n:.0f}% | {tn} | {f'{100 * tm / tn:.0f}%' if tn else '-'} |")
    return L


def _ci(xs: list[float]) -> str:
    import statistics as st
    if len(xs) < 2:
        return "n<2"
    m = st.mean(xs)
    h = 1.96 * st.stdev(xs) / len(xs) ** 0.5
    return f"{m:.1f} [{m - h:.1f}, {m + h:.1f}]"


def report(cam_paths: list[str], truth_paths: list[str], out: str, top: int, title: str,
           base_cam: list[str] | None = None, exclude_small: bool = False) -> str:
    cam = load_rows(cam_paths)
    truth = load_rows(truth_paths) if truth_paths else {}
    if exclude_small:
        cam = {k: r for k, r in cam.items()
               if not any((g.get("kit") or "") in SMALL_KITS for g in r.get("truth_goals") or [])}
    fine, tot = clusters(cam, truth)
    cs = merge_coarse(fine)
    pts = [float(r.get("points") or 0) for r in cam.values()]
    er = Counter(r.get("end_reason") or ("exception" if r.get("error") else "?") for r in cam.values())
    tr_join = [k for k in cam if k in truth]
    L = [f"## {title}", "",
         f"- camera episodes: {tot['n']}; success {tot['succ']}/{tot['n']} ({100 * tot['succ'] / max(tot['n'], 1):.1f}%); "
         f"mean points {_ci(pts)} (95% CI, n={len(pts)})",
         f"- failures (unsuccessful or < 0.6 x reference points): {tot['fail']}; points lost {tot['lost']:.0f} "
         f"({tot['lost'] / max(tot['n'], 1):.1f} per episode)",
         f"- end_reason: {dict(er.most_common())}",
         f"- truth rows joined: {len(tr_join)} (truth success "
         f"{sum(bool(truth[k].get('success')) for k in tr_join)}/{len(tr_join)})", "",
         "Factor breakdown:", "", *by_factor(cam), "",
         "Goal-level met rate (worst first):", "", *goal_table(cam, truth), "",
         *table(cs, tot, top, f"Top {top} clusters by points lost (goal kind x part kit x end_reason x key event; perception@plan as a column)"),
         ""]
    if base_cam:
        base = load_rows(base_cam)
        bf, bt = clusters(base, truth)
        bkeys = {coarse(c) for c in bf}
        only = [c for c in cs if c["key"] not in bkeys]
        L += [f"Clusters that appear ONLY under stress (absent from the base census): {len(only)}, "
              f"{sum(c['lost'] for c in only):.0f} pts lost", ""]
        L += table(only, tot, min(top, len(only)), "Stress-only clusters") if only else []
        # per-cluster rate comparison
        bmap = {c["key"]: c for c in merge_coarse(bf)}
        L += ["", "Rate per 100 episodes, hard vs base (top hard clusters):", "",
              "| cluster | hard n/100 | base n/100 | hard lost/ep | base lost/ep |", "|---|---|---|---|---|"]
        for c in cs[:top]:
            b = bmap.get(c["key"])
            L.append(f"| {' x '.join(c['key'])} | {100 * c['n'] / tot['n']:.2f} | "
                     f"{100 * (b['n'] if b else 0) / max(bt['n'], 1):.2f} | {c['lost'] / tot['n']:.2f} | "
                     f"{(b['lost'] if b else 0) / max(bt['n'], 1):.2f} |")
        L.append("")
    L += [f"### Fine clusters (top {2 * top}: + start pose x last phase x perception@plan)", "",
          "| # | signature | n | pts lost | truth label | owner | repro |", "|---|---|---|---|---|---|---|"]
    for i, c in enumerate(fine[:2 * top], 1):
        L.append(f"| {i} | {' x '.join(str(x) for x in c['key'])} | {c['n']} | {c['lost']:.0f} | {label(c)} | "
                 f"{c['owners'].most_common(1)[0][0]} | {_repros(c)} |")
    L.append("")
    text = "\n".join(L)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text + "\n")
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split")
    s.add_argument("--pack", required=True)
    s.add_argument("--shares", default="cpu:0.8,gpu:0.2", help="name:share,... of the camera jobs")
    s.add_argument("--truth-n", type=int, default=600)
    c = sub.add_parser("cluster")
    c.add_argument("--cam", action="append", required=True)
    c.add_argument("--truth", action="append", default=[])
    c.add_argument("--base-cam", action="append", default=[], help="base census rows (for the stress-only table)")
    c.add_argument("--top", type=int, default=10)
    c.add_argument("--title", default="Failure census")
    c.add_argument("--out", default="")
    c.add_argument("--exclude-small", action="store_true", help="drop episodes with a small-part goal (SMALL_KITS)")
    a = ap.parse_args()
    if a.cmd == "split":
        shares = {k: float(v) for k, v in (x.split(":") for x in a.shares.split(","))}
        split_jobs(Path(a.pack), shares, a.truth_n)
    else:
        print(report(a.cam, a.truth, a.out, a.top, a.title, a.base_cam or None, a.exclude_small))


if __name__ == "__main__":
    main()
