"""Integration matrix: ONE fixed camera-path suite and paired arms (main + candidate branches), so candidate changes
are compared on the same reps and stacked only when they prove out together.

    python tools/intmatrix.py suite                        # (re)write configs/integration_suite_v1.json
    python tools/intmatrix.py materialise                  # suite task files -> $IM_ROOT/suite (hash-checked)
    python tools/intmatrix.py arm BASE                     # merged tree + built package for an arm (arms file)
    python tools/intmatrix.py report BASE A1 A2 ...        # results table (paired vs BASE and vs the previous arm)

Eval-only. The harness (cell, scoring, end_reason / protective_stop) is THIS tree; an arm only changes the judged
package (`tools/build_teacher_submission.py` of the arm's merged tree) and the detector weights. Runs on Modal:
tools/intmatrix_modal.py. IM_ROOT (default /home/deploy/team/intmatrix) holds suite/, trees/, pkgs/, runs/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "configs" / "integration_suite_v1.json"
ARMS = ROOT / "configs" / os.environ.get("IM_ARMS_FILE", "integration_arms_v1.json")
IM = Path(os.environ.get("IM_ROOT", "/home/deploy/team/intmatrix"))
GIT = ["git", "-C", str(ROOT)]

# suite v1 definition (frozen once written: a new suite is a new file)
SOURCES = {"v3": {"ref": "ce1f7b5", "path": "configs/fastener_tasks_v3", "note": "main ce1f7b5, 26 stand-ins"},
           "v4": {"ref": "d5d0eb3", "path": "configs/fastener_tasks_v4",
                  "note": "origin/hidden-standins-v4 d5d0eb3 (tools/gen_standins.py seed 0), 54 stand-ins + "
                          "profiles/eval.json (team wide profile)"}}
PUBLIC = ["bolt_to_tray", "bolt_and_nut_to_fixture"]
SEEDS = list(range(2000, 2008))
WIDE_PER_TASK = 2           # of 8 seeds: 1/4 of reps on the wide ('eval') profile, as the judged plan (1 of 4)


def task_weight(doc: dict) -> tuple[float, str]:
    """Hidden-like likelihood weight: 2 goals highest, single-goal tray lowest (the hidden tasks are expected to be
    a bit harder than the public ones; 3+ goals less likely)."""
    goals = doc["goals"]
    n = len(goals)
    if n >= 3:
        return 0.5, "3+ goals"
    if n == 2:
        return 1.0, "2 goals"
    g = goals[0]
    if g.get("seat") == "tray" and not g.get("pose") and not g.get("on"):
        return 0.4, "1 goal, tray"
    return 0.7, "1 goal, seat/pose"


def _git_show(ref: str, path: str) -> bytes:
    return subprocess.run(GIT + ["show", f"{ref}:{path}"], check=True, capture_output=True).stdout


def _git_ls(ref: str, path: str) -> list[str]:
    out = subprocess.run(GIT + ["ls-tree", "-r", "--name-only", ref, path], check=True, capture_output=True,
                         text=True).stdout
    return [x for x in out.splitlines() if x.endswith(".json")]


def build_suite() -> dict:
    files, tasks = {}, []
    for pack, src in SOURCES.items():
        for path in _git_ls(src["ref"], src["path"]):
            raw = _git_show(src["ref"], path)
            rel = path[len(src["path"]) + 1:]
            files[f"{pack}/{rel}"] = hashlib.sha256(raw).hexdigest()
            if "/" in rel:              # profiles/eval.json
                continue
            doc = json.loads(raw)
            w, band = task_weight(doc)
            tasks.append({"task": doc["task_id"], "pack": pack, "n_goals": len(doc["goals"]), "weight": w,
                          "band": band, "decoys": bool(doc.get("decoys")), "ordered": bool(doc.get("ordered"))})
    for t in PUBLIC:
        tasks.append({"task": t, "pack": "public", "n_goals": 1 if t == "bolt_to_tray" else 2, "weight": 0.0,
                      "band": "public (reported separately)", "decoys": False, "ordered": False})
    ids = [t["task"] for t in tasks]
    assert len(ids) == len(set(ids)), "duplicate task ids across packs"
    jobs = []
    for t in tasks:
        wide = set(random.Random(f"intmatrix-v1|{t['task']}").sample(SEEDS, WIDE_PER_TASK))
        jobs += [[t["task"], s, "eval" if s in wide else "public"] for s in SEEDS]
    return {
        "suite": "integration_suite_v1",
        "issue": 58,
        "state": "perception (camera path: the package's own ghost.perception, judged-like request envelope)",
        "harness": "tools/intmatrix_modal.py -> tools/eval_teacher_submission.run_one (official engine limits), "
                   "this branch's tree; only the built package + detector weights vary per arm",
        "engine": "/home/deploy/team/pack-60b22ac/x/reality-check-practice/engine (60b22ac)",
        "seeds": SEEDS, "seed_note": "fresh, reserved for the integration matrix (never used for tuning)",
        "profiles": "public, or 'eval' = v4 profiles/eval.json (team wide profile, not the organisers') on "
                    f"{WIDE_PER_TASK}/{len(SEEDS)} seeds per task (fixed draw per task id)",
        "nudge": "none (the 60b22ac real-cell engine has no nudge option)",
        "weights_rule": "hidden-like weighted score over stand-ins only: 2 goals 1.0, 1 goal seat/pose 0.7, "
                        "3+ goals 0.5, 1 goal tray 0.4; public tasks weight 0 (reported as public mean)",
        "sources": SOURCES, "files_sha256": files, "tasks": tasks, "jobs": jobs,
    }


def materialise(suite: dict, out: Path) -> Path:
    """Write the suite's task files to out/{v3,v4}/ from git and check every hash."""
    for key, sha in suite["files_sha256"].items():
        pack, rel = key.split("/", 1)
        src = suite["sources"][pack]
        raw = _git_show(src["ref"], f"{src['path']}/{rel}")
        if hashlib.sha256(raw).hexdigest() != sha:
            raise SystemExit(f"hash mismatch {key}")
        p = out / pack / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)
    for p in out.rglob("*.json"):
        k = str(p.relative_to(out))
        if k not in suite["files_sha256"]:
            raise SystemExit(f"stray file in {out}: {k}")
    print(f"materialised {len(suite['files_sha256'])} files -> {out}")
    return out


# ------------------------------------------------------------------ arms

def load_arms() -> dict:
    return {a["name"]: a for a in json.loads(ARMS.read_text())["arms"]}


def build_arm(name: str) -> dict:
    """Detached worktree at the arm's base, merge its refs in order (conflicts recorded, arm marked unbuildable),
    then build the judged package with the arm tree's own tools/build_teacher_submission.py."""
    arm = load_arms()[name]
    tree = IM / "trees" / name
    pkg = IM / "pkgs" / name
    subprocess.run(GIT + ["fetch", "-q", "origin"], check=True)
    if tree.exists():
        subprocess.run(GIT + ["worktree", "remove", "--force", str(tree)], check=False)
    subprocess.run(GIT + ["worktree", "add", "--detach", "-f", str(tree), arm["base"]], check=True,
                   capture_output=True)
    g = ["git", "-C", str(tree)]
    rec = {"name": name, "base": subprocess.run(g + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "merges": [], "weights": arm["weights"], "conflicts": []}
    for ref in arm.get("merge", []):
        sha = subprocess.run(g + ["rev-parse", ref], capture_output=True, text=True).stdout.strip()
        r = subprocess.run(g + ["merge", "--no-edit", "--no-ff", "-m", f"intmatrix {name}: merge {ref}", sha],
                           capture_output=True, text=True)
        entry = {"ref": ref, "sha": sha, "ok": r.returncode == 0}
        if r.returncode != 0:
            files = subprocess.run(g + ["diff", "--name-only", "--diff-filter=U"], capture_output=True,
                                   text=True).stdout.split()
            entry["conflict_files"] = files
            if ref in arm.get("union", []) and _union_resolve(tree, files):
                # reviewed by hand: independent hunks on both sides (keep ours, then theirs); local only
                subprocess.run(g + ["commit", "--no-edit", "-q"], check=True)
                entry["ok"], entry["resolved"] = True, "union (both sides kept; intmatrix-local, not upstream)"
                rec.setdefault("resolved", []).append({"ref": ref, "files": files, "how": "union"})
            else:
                rec["conflicts"].append({"ref": ref, "files": files})
                subprocess.run(g + ["merge", "--abort"], check=False)
        rec["merges"].append(entry)
    rec["head"] = subprocess.run(g + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if rec["conflicts"] and not arm.get("allow_conflicts"):
        rec["built"] = False
    else:
        r = subprocess.run([sys.executable, "tools/build_teacher_submission.py", "--out", str(pkg)], cwd=tree,
                           capture_output=True, text=True)
        rec["built"] = r.returncode == 0
        rec["build_log"] = (r.stdout + r.stderr)[-1500:]
        if rec["built"]:
            h = hashlib.sha256()
            for p in sorted(pkg.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    h.update(str(p.relative_to(pkg)).encode())
                    h.update(p.read_bytes())
            rec["pkg_sha256"] = h.hexdigest()
    (IM / "arms").mkdir(parents=True, exist_ok=True)
    (IM / "arms" / f"{name}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k != "build_log"}, indent=1))
    return rec


def _union_resolve(tree: Path, files: list[str]) -> bool:
    """git merge-file --union on every conflicted file (ours first, then theirs); every .py must still compile."""
    g = ["git", "-C", str(tree)]
    for f in files:
        parts = {}
        for stage in (1, 2, 3):
            r = subprocess.run(g + ["show", f":{stage}:{f}"], capture_output=True)
            if r.returncode != 0:
                return False
            p = tree / f".im_stage{stage}"
            p.write_bytes(r.stdout)
            parts[stage] = p
        subprocess.run(["git", "merge-file", "--union", str(parts[2]), str(parts[1]), str(parts[3])], check=False)
        (tree / f).write_bytes(parts[2].read_bytes())
        for p in parts.values():
            p.unlink()
        if f.endswith(".py"):
            r = subprocess.run([sys.executable, "-m", "py_compile", str(tree / f)], capture_output=True)
            if r.returncode != 0:
                return False
        subprocess.run(g + ["add", f], check=True)
    return True


# ------------------------------------------------------------------ report

def _rows(name: str) -> dict:
    p = IM / "runs" / f"{name}.jsonl"
    out = {}
    if p.exists():
        for line in p.read_text().splitlines():
            r = json.loads(line)
            out[(r["task"], int(r["seed"]), r.get("profile", "public"))] = r
    return out


def _wmean(vals, ws):
    s = sum(ws)
    return sum(v * w for v, w in zip(vals, ws)) / s if s else float("nan")


def _paired_ci(da: dict, db: dict, keys: list, weight: dict, n_boot: int = 4000) -> tuple[float, float, float, int]:
    """Weighted mean of (a - b) over common keys and a 90% cluster bootstrap CI (clusters = tasks)."""
    common = [k for k in keys if k in da and k in db]
    if not common:
        return float("nan"), float("nan"), float("nan"), 0
    by_task: dict = {}
    for k in common:
        by_task.setdefault(k[0], []).append(float(da[k].get("points") or 0) - float(db[k].get("points") or 0))
    tasks = sorted(by_task)

    def stat(ts):
        num = sum(weight[t] * sum(by_task[t]) for t in ts)
        den = sum(weight[t] * len(by_task[t]) for t in ts)
        return num / den if den else 0.0
    est = stat(tasks)
    rng = random.Random(0)
    boots = sorted(stat([rng.choice(tasks) for _ in tasks]) for _ in range(n_boot))
    return est, boots[int(0.05 * n_boot)], boots[int(0.95 * n_boot) - 1], len(common)


def report(names: list[str], base: str) -> str:
    suite = json.loads(SUITE.read_text())
    meta = {t["task"]: t for t in suite["tasks"]}
    keys = [(j[0], int(j[1]), j[2]) for j in suite["jobs"]]
    hid = [k for k in keys if meta[k[0]]["pack"] != "public"]
    pub = [k for k in keys if meta[k[0]]["pack"] == "public"]
    wt = {t: m["weight"] for t, m in meta.items()}
    one = {t: 1.0 for t in meta}
    data = {n: _rows(n) for n in names}
    arms = {}
    for n in names:
        p = IM / "arms" / f"{n}.json"
        arms[n] = json.loads(p.read_text()) if p.exists() else {}
    L = ["| arm | merged | reps | hidden-like weighted | unweighted | public mean | success | wide-profile mean | "
         "protective stops (type: n) | step_limit | exceptions | d weighted vs BASE [90% CI] | d unweighted vs BASE "
         "[90% CI] | d public vs BASE [90% CI] | d weighted vs parent stack [90% CI] |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    cfg = load_arms()
    for n in names:
        prev = (cfg.get(n) or {}).get("parent")
        d = data[n]
        if not d:
            L.append(f"| {n} | (pending) |" + " |" * 13)
            continue
        hk = [k for k in hid if k in d]
        pk = [k for k in pub if k in d]
        wk = [k for k in keys if k in d and k[2] == "eval"]
        pts = lambda ks: [float(d[k].get("points") or 0) for k in ks]  # noqa: E731
        stops: dict = {}
        for k in keys:
            if k in d and d[k].get("protective_stop"):
                lim = (d[k]["protective_stop"] or {}).get("limit", "?")
                stops[lim] = stops.get(lim, 0) + 1
        nstep = sum(1 for k in keys if k in d and d[k].get("end_reason") == "step_limit")
        nexc = sum(1 for k in keys if k in d and d[k].get("error"))
        succ = sum(1 for k in keys if k in d and d[k].get("success"))
        merged = arms[n].get("merges", [])
        mtxt = " + ".join(f"{m['ref'].replace('origin/', '')}@{m['sha'][:7]}{'' if m['ok'] else ' CONFLICT'}"
                          for m in merged) or "main"
        mtxt += f" ({arms[n].get('weights', '?')})"

        def ci(other, ks, w):
            if other is None or other == n or not data.get(other):
                return "-"
            e, lo, hi, m = _paired_ci(d, data[other], ks, w)
            return f"{e:+.1f} [{lo:+.1f}, {hi:+.1f}] n={m}"
        L.append(f"| {n} | {mtxt} | {len([k for k in keys if k in d])}/{len(keys)} | "
                 f"{_wmean(pts(hk), [wt[k[0]] for k in hk]):.1f} | {_wmean(pts(hk), [1.0] * len(hk)):.1f} | "
                 f"{_wmean(pts(pk), [1.0] * len(pk)):.1f} | {succ}/{len([k for k in keys if k in d])} | "
                 f"{_wmean(pts(wk), [1.0] * len(wk)):.1f} | "
                 f"{', '.join(f'{a}: {b}' for a, b in sorted(stops.items())) or '0'} | {nstep} | {nexc} | "
                 f"{ci(base, hid, wt)} | {ci(base, hid, one)} | {ci(base, pub, one)} | "
                 f"{(prev + ': ' + ci(prev, hid, wt)) if prev and prev != base else '-'} |")
    # breakdown by band and profile (stand-ins + public), mean points and success
    bands = sorted({m["band"] for m in meta.values()}, key=lambda b: (b.startswith("public"), b))
    cols = bands + ["profile public", "profile eval"]
    L += ["", "By band / profile (mean pts, success):", "",
          "| arm | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for n in names:
        d = data[n]
        if not d:
            continue
        cells = []
        for c in cols:
            if c.startswith("profile "):
                ks = [k for k in keys if k in d and k[2] == c.split()[1]]
            else:
                ks = [k for k in keys if k in d and meta[k[0]]["band"] == c]
            if not ks:
                cells.append("-")
                continue
            m = sum(float(d[k].get("points") or 0) for k in ks) / len(ks)
            cells.append(f"{m:.1f} ({sum(bool(d[k].get('success')) for k in ks)}/{len(ks)})")
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def notes(names: list[str], base: str, extra: str = "") -> Path:
    """notes/INTEGRATION_MATRIX.md: suite, arms (with merged SHAs and conflicts), the results table."""
    suite = json.loads(SUITE.read_text())
    cfg = load_arms()
    L = ["# Integration matrix (issue #58)", "",
         "One fixed camera-path suite for every candidate stack: `configs/integration_suite_v1.json` "
         f"({len(suite['tasks'])} tasks, {len(suite['jobs'])} reps per arm: v3 26 + v4 54 stand-ins + 2 public, "
         f"seeds {suite['seeds'][0]}-{suite['seeds'][-1]} (fresh), 1/4 of reps on the wide `eval` profile, "
         "engine 60b22ac). Every arm runs the same reps, so differences are paired. Harness = this branch "
         "(`tools/intmatrix_modal.py` -> `tools/eval_teacher_submission.run_one`, official engine limits); "
         "an arm only changes the built judged package (`tools/build_teacher_submission.py` of its merged "
         "tree) and the detector weights.", "",
         f"Weights: {suite['weights_rule']}. CIs: 90% cluster bootstrap over tasks of the paired per-rep "
         "point difference. Points are engine-v2 per rep (0-~110).", "",
         "## Results", "", report(names, base), ""]
    if extra:
        L += [extra, ""]
    L += ["## Arms", "", "| arm | base | merges (sha) | weights | built | conflicts / resolution | note |",
          "|---|---|---|---|---|---|---|"]
    for n in names:
        p = IM / "arms" / f"{n}.json"
        rec = json.loads(p.read_text()) if p.exists() else {}
        c = cfg.get(n, {})
        merges = ", ".join(f"{m['ref'].replace('origin/', '')}@{m['sha'][:8]}" for m in rec.get("merges", [])) or "-"
        conf = "; ".join(f"{x['ref'].replace('origin/', '')}: {', '.join(x['files'])}" for x in rec.get("conflicts", []))
        res = "; ".join(f"{x['ref'].replace('origin/', '')}: {x['how']}" for x in rec.get("resolved", []))
        L.append(f"| {n} | {c.get('base', '?')}@{rec.get('base', '')[:8]} | {merges} | {rec.get('weights', '?')} | "
                 f"{rec.get('built', '?')} | {conf or '-'}{(' / resolved ' + res) if res else ''} | {c.get('note', '')} |")
    out = ROOT / "notes" / "INTEGRATION_MATRIX.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    return out


# ------------------------------------------------------------------ v2 yardstick (CONTEXT UPDATE 17:25)

def _rows2(name: str) -> dict:
    out = {}
    for p in sorted((IM / os.environ.get("IM_RUNS", "runs2")).glob(f"{name}.jsonl*")):
        for line in p.read_text().splitlines():
            r = json.loads(line)
            out[(r["task"], int(r["seed"]))] = r
    return out


def _total(d: dict, keys_by: dict) -> dict:
    m = {}
    for comp, ks in keys_by.items():
        v = [float(d[k].get("points") or 0) for k in ks if k in d]
        m[comp] = sum(v) / len(v) if v else float("nan")
    m["total"] = (m["tray"] + m["bn"] + 6 * m["hl1"]) / 8
    return m


def _paired_total(da: dict, db: dict, keys_by: dict, n_boot: int = 4000) -> dict:
    """a - b per component on common keys; 90% bootstrap CI (hl1 tasks and public seeds resampled independently)."""
    diffs = {c: [float(da[k].get("points") or 0) - float(db[k].get("points") or 0) for k in ks if k in da and k in db]
             for c, ks in keys_by.items()}
    if not all(diffs.values()):
        return {}
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    est = {c: mean(v) for c, v in diffs.items()}
    est["total"] = (est["tray"] + est["bn"] + 6 * est["hl1"]) / 8
    rng = random.Random(0)
    boots = {c: [] for c in ("tray", "bn", "hl1", "total")}
    for _ in range(n_boot):
        b = {c: mean([rng.choice(v) for _ in v]) for c, v in diffs.items()}
        b["total"] = (b["tray"] + b["bn"] + 6 * b["hl1"]) / 8
        for c in boots:
            boots[c].append(b[c])
    ci = {}
    for c, v in boots.items():
        v.sort()
        ci[c] = (est[c], v[int(0.05 * n_boot)], v[int(0.95 * n_boot) - 1], len(diffs.get(c, diffs["hl1"])))
    return ci


HLS_MASS = {"T1": 0.10, "S1": 0.25, "W1": 0.10, "M2": 0.28, "O2": 0.12, "K2": 0.15}   # PR #89 cell masses


def hl1_cells() -> dict:
    """hl1 task -> PR #89 cell from its factor vector (no phrasing exclusions: hl1 uses material words in 142/156)."""
    raw = subprocess.run(GIT + ["show", "6542750:configs/fastener_tasks_hl1/meta/index.json"], capture_output=True,
                         check=True).stdout
    out = {}
    for tid, v in json.loads(raw)["tasks"].items():
        f = v["factors"]
        forms, n = set(f["forms"]), f["n_goals"]
        washer = bool(forms & {"washer_hole", "washer_on_bolt", "bolt_through"})
        if n == 1:
            out[tid] = "W1" if washer else "T1" if forms <= {"tray", "tray_standing"} else "S1"
        elif n == 2:
            out[tid] = "K2" if washer else "O2" if f.get("ordered") else "M2"
    return out


def _hls(d: dict, keys: list, cells: dict) -> float:
    by: dict = {}
    for k in keys:
        if k in d and k[0] in cells:
            by.setdefault(cells[k[0]], []).append(float(d[k].get("points") or 0))
    tot = sum(HLS_MASS[c] for c in by)
    return sum(HLS_MASS[c] * sum(v) / len(v) for c, v in by.items()) / tot if tot else float("nan")


def _paired_hls(da, db, keys, cells, n_boot=4000):
    ks = [k for k in keys if k in da and k in db and k[0] in cells]
    if not ks:
        return 0.0, 0.0, 0.0
    est = _hls(da, ks, cells) - _hls(db, ks, cells)
    rng = random.Random(1)
    bs = []
    for _ in range(n_boot):
        s = [rng.choice(ks) for _ in ks]
        # duplicate keys -> weight by multiplicity through a list-based mean
        by: dict = {}
        for k in s:
            by.setdefault(cells[k[0]], []).append(float(da[k].get("points") or 0) - float(db[k].get("points") or 0))
        tot = sum(HLS_MASS[c] for c in by)
        bs.append(sum(HLS_MASS[c] * sum(v) / len(v) for c, v in by.items()) / tot if tot else 0.0)
    bs.sort()
    return est, bs[int(0.05 * n_boot)], bs[int(0.95 * n_boot) - 1]


def report2(names: list[str], base: str) -> str:
    suite = json.loads((ROOT / "configs" / os.environ.get("IM_SUITE", "integration_suite_v2.json")).read_text())
    keys = [(j[0], int(j[1])) for j in suite["jobs"]]
    prof = {(j[0], int(j[1])): j[2] for j in suite["jobs"]}
    _groups: dict = {}
    for t in suite["tasks"]:
        if t.get("pack") in ("onbolt", "thinwasher", "smallnut", "ordered", "jl1", "loopcells", "nutpocket", "closedecoy"):
            _groups.setdefault(t["pack"], set()).add(t["task"])
    _extra = set().union(*_groups.values()) if _groups else set()   # extra cells, reported separately
    _tall = set(suite.get("tall_hl1") or [])      # hl1 tasks re-run on extra seeds (>= 3400): their own group
    _tallk = {(j[0], int(j[1])) for j in suite["jobs"] if j[0] in _tall and int(j[1]) >= 3400}
    keys_by = {"tray": [k for k in keys if k[0] == "bolt_to_tray"],
               "bn": [k for k in keys if k[0] == "bolt_and_nut_to_fixture"],
               "hl1": [k for k in keys if not k[0].startswith("bolt_") and k[0] not in _extra and k not in _tallk]}
    cfg = load_arms()
    data = {n: _rows2(n) for n in names}
    common = [k for k in keys if all(k in data[n] for n in names)]
    # judge timing (#120): drop a pair when a wall-clock guard fired in any arm's row (rows without the field kept)
    fired = [k for k in common if any((data[n][k].get("guard_fires") or {}).get("any") for n in names)]
    if os.environ.get("IM_KEEP_GUARDS") != "1":
        common = [k for k in common if k not in set(fired)]
    kb = {c: [k for k in ks if k in set(common)] for c, ks in keys_by.items()}
    f = lambda t: f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"  # noqa: E731
    L = [f"Guard-fired pairs dropped: {len(fired)}. Common reps (every arm has them): {len(common)}/{len(keys)} "
         f"(hl1 {len(kb['hl1'])}, b&n {len(kb['bn'])}, tray {len(kb['tray'])}).", "",
         "| arm | contest total | hl1 | b&n | tray | success | stops (type: n) | step_limit | exceptions | "
         "d total vs base [90% CI] | d hl1 vs base | d b&n vs base | d total vs parent [90% CI] | d b&n vs parent |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        d = {k: data[n][k] for k in common}
        if not d:
            L.append(f"| {n} | (pending) |" + " |" * 12)
            continue
        m = _total(d, kb)
        stops: dict = {}
        for r in d.values():
            if r.get("protective_stop"):
                lim = r["protective_stop"].get("limit", "?")
                stops[lim] = stops.get(lim, 0) + 1
        nstep = sum(1 for r in d.values() if r.get("end_reason") == "step_limit")
        nexc = sum(1 for r in d.values() if r.get("error"))
        succ = sum(1 for r in d.values() if r.get("success"))
        vb = _paired_total(d, data[base], kb) if n != base else {}
        par = (cfg.get(n) or {}).get("parent")
        vp = _paired_total(d, data[par], kb) if par and par in data and par != base else {}
        L.append(f"| {n} | {m['total']:.1f} | {m['hl1']:.1f} | {m['bn']:.1f} | {m['tray']:.1f} | {succ}/{len(d)} | "
                 f"{', '.join(f'{a}: {b}' for a, b in sorted(stops.items())) or '0'} | {nstep} | {nexc} | "
                 f"{f(vb['total']) if vb else '-'} | {f(vb['hl1']) if vb else '-'} | {f(vb['bn']) if vb else '-'} | "
                 f"{(par + ': ' + f(vp['total'])) if vp else '-'} | {f(vp['bn']) if vp else '-'} |")
    L += ["", "Profile split (mean pts over common reps): public / eval-like", ""]
    for n in names:
        d = {k: data[n][k] for k in common}
        if not d:
            continue
        pv = [float(d[k].get("points") or 0) for k in d if prof[k] == "public"]
        ev = [float(d[k].get("points") or 0) for k in d if prof[k] == "eval"]
        L.append(f"- {n}: {sum(pv) / max(len(pv), 1):.1f} (n={len(pv)}) / {sum(ev) / max(len(ev), 1):.1f} (n={len(ev)})")
    _gk = {g: [k for k in keys if k[0] in gs] for g, gs in _groups.items()}
    if _tallk:
        _gk["onbolt_tall (hl1 tasks, extra seeds)"] = [k for k in keys if k in _tallk]
    for gname, gkeys in sorted(_gk.items()):
      xk = [k for k in gkeys if all(k in data[n] for n in names)]
      if xk:
        L += ["", f"Extra cells ({gname}), n={len(xk)} paired: mean pts / success, paired d vs base [90% CI], "
                  "episodes with a wrong-size part moved / with est!=true kit at a grasp:", ""]
        for n in names:
            v = [float(data[n][k].get("points") or 0) for k in xk]
            sc = sum(bool(data[n][k].get("success")) for k in xk)
            dd = ""
            if n != base:
                diffs = [float(data[n][k].get("points") or 0) - float(data[base][k].get("points") or 0) for k in xk]
                rng = random.Random(2)
                bs = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(4000))
                dd = f" | d {sum(diffs) / len(diffs):+.1f} [{bs[200]:+.1f}, {bs[3799]:+.1f}]"
            wm = sum(1 for k in xk if data[n][k].get("wrong_size_moved"))
            km = sum(1 for k in xk if data[n][k].get("kit_mismatch"))
            L.append(f"- {n}: {sum(v) / len(v):.1f} / {sc}/{len(xk)}{dd} | wrong-size moved {wm}, kit mismatch {km}")
    L += ["", "Max single /act (ms) per arm over all rows (act_ms_max):", ""]
    for n in names:
        am = [float(r.get("act_ms_max") or 0) for r in data[n].values()]
        L.append(f"- {n}: max {max(am) if am else 0:.0f} ms (n={len(am)})")
    cells = hl1_cells()
    L += ["", "HLS-lite (PR #89 cell masses T1 .10 / S1 .25 / W1 .10 / M2 .28 / O2 .12 / K2 .15 on hl1 rows; no phrasing "
          "exclusions) and projected total = (tray + b&n + 6 x HLS-lite)/8:", "",
          "| arm | HLS-lite | projected total | d HLS-lite vs base [90% CI] | d HLS-lite vs parent [90% CI] |", "|---|---|---|---|---|"]
    for n in names:
        d = {k: data[n][k] for k in common}
        if not d:
            continue
        h = _hls(d, kb["hl1"], cells)
        m = _total(d, kb)
        tot = (m["tray"] + m["bn"] + 6 * h) / 8
        vb = _paired_hls(d, data[base], kb["hl1"], cells) if n != base else None
        par = (cfg.get(n) or {}).get("parent")
        vp = _paired_hls(d, data[par], kb["hl1"], cells) if par and par in data and par != base else None
        L.append(f"| {n} | {h:.1f} | {tot:.1f} | {f(vb) if vb else '-'} | {(par + ': ' + f(vp)) if vp else '-'} |")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("suite")
    m = sub.add_parser("materialise")
    m.add_argument("--out", default=str(IM / "suite"))
    a = sub.add_parser("arm")
    a.add_argument("name")
    r = sub.add_parser("report")
    r.add_argument("names", nargs="+")
    r.add_argument("--base", default="BASE")
    nt = sub.add_parser("notes")
    nt.add_argument("names", nargs="+")
    nt.add_argument("--base", default="BASE")
    nt.add_argument("--extra", default="", help="markdown file appended after the table (findings)")
    r2 = sub.add_parser("report2")
    r2.add_argument("names", nargs="+")
    r2.add_argument("--base", default="X0_S3")
    x = ap.parse_args()
    if x.cmd == "suite":
        s = build_suite()
        SUITE.write_text(json.dumps(s, indent=1) + "\n")
        print(f"wrote {SUITE}: {len(s['tasks'])} tasks, {len(s['jobs'])} jobs")
    elif x.cmd == "materialise":
        materialise(json.loads(SUITE.read_text()), Path(x.out))
    elif x.cmd == "arm":
        build_arm(x.name)
    elif x.cmd == "report":
        print(report(x.names, x.base))
    elif x.cmd == "report2":
        print(report2(x.names, x.base))
    elif x.cmd == "notes":
        print("wrote", notes(x.names, x.base, Path(x.extra).read_text() if x.extra else ""))


if __name__ == "__main__":
    main()
