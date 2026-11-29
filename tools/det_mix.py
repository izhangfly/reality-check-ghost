"""Small-part oversampling plan for tools/modal_gen_det.py (`--mix smallparts`): no engine needed.

Detector recall gap = flat washers (M12/M16/M20/M33) and small nuts (M12/M16/M20, lying and on edge). A scene labels every
part in view, so the part mix is set by WHICH tasks are rendered and how often. Each task gets a weight

    0.5 + 2 per small part among the task's parts + 1 per small part among its clutter + 1 per small nut starting on_edge

and the scene budget is split by weight over the train-like packs below, half under the public profile and half under the
eval-cap profile (fixture +-6 cm / +-35 deg, tripods +-3 cm, up to 4 clutter parts, some touching a task part; the
widest the engine allows). Never planned: tasks of configs/champion_gate, or any id starting hl1 / jl1 / champion.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKS = ("configs/fastener_tasks_v3", "configs/fastener_tasks_v4")      # v3 = cov, cov2, cov3; v4 minus champion_gate
PROFILE_DIR = "configs/det_profiles/eval_cap"
PUBLIC_TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")             # the public pack (pack "")
SMALL = ("washer_m12", "washer_m16", "washer_m20", "washer_m33", "nut_m12", "nut_m16", "nut_m20")
FORBIDDEN_PREFIX = ("hl1", "jl1", "champion")


def champion_ids(root: Path = ROOT) -> set[str]:
    out = set()
    for p in (root / "configs" / "champion_gate").rglob("*.json"):
        doc = json.loads(p.read_text())
        for e in ([doc] if "task_id" in doc else doc.get("tasks", [])):
            out.add(e["task_id"])
    return out


def _entries(path: Path) -> list[dict]:
    doc = json.loads(path.read_text())
    return [doc] if "task_id" in doc else doc.get("tasks", [])


def weight(entry: dict) -> float:
    w = 0.5
    for p in entry.get("parts", []):
        if p["part"] in SMALL:
            w += 2
            if p["part"].startswith("nut") and "on_edge" in (p.get("spawn", {}).get("pose") or {}):
                w += 1
    w += sum(1 for c in entry.get("clutter", []) if c["part"] in SMALL)
    return w


def plan(budget: int, seed0: int, root: Path = ROOT) -> list[dict]:
    """[{task, pack, profile, weight, scenes, seed0}] summing to ~budget scenes; seeds disjoint across groups."""
    assert seed0 >= 7_000_000, "detector renders use seeds >= 7,000,000"
    skip = champion_ids(root)
    rows = []
    for pack in PACKS:
        d = root / pack
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.json")):
            for e in _entries(f):
                tid = e["task_id"]
                if tid in skip or tid.startswith(FORBIDDEN_PREFIX):
                    continue
                rows.append({"task": tid, "pack": pack, "weight": weight(e)})
    rows += [{"task": t, "pack": "", "weight": 0.5} for t in PUBLIC_TASKS]
    total = sum(r["weight"] for r in rows)
    out, nxt = [], seed0
    for prof in ("public", "eval"):
        for r in rows:
            n = max(1, round(budget * 0.5 * r["weight"] / total))
            out.append({**r, "profile": prof, "scenes": n, "seed0": nxt})
            nxt += n + 10                      # a gap, and every group starts on a fresh seed range
    return out


def jobs_from_plan(rows: list[dict], close: int, rand: int, bias: str = "") -> list[tuple]:
    pdir = "configs/det_profiles/eval_lean" if bias == "leaning" else PROFILE_DIR
    return [(r["task"], r["seed0"] + i, close, rand, r["pack"], r["profile"],
             pdir if r["profile"] == "eval" else "", *((bias,) if bias else ()))
            for r in rows for i in range(r["scenes"])]


EDGE_NUT_PARTS = ("nut_m12", "nut_m16", "nut_m20", "nut_m24")


def plan_edge(budget: int, seed0: int, root: Path = ROOT) -> list[dict]:
    """`--mix edge_nuts` (det_small_v2): scenes of the train-like packs (same packs, same exclusions as plan) that have
    an M12/M16/M20/M24 nut among their parts, weight per task balancing the four nut sizes, half public / half eval-cap profile. Each scene is
    rendered by gen_det_data.scene_edge (nut moved on edge to where the frame cuts it). Seeds >= 7,200,000 (v1 < 7.1M)."""
    assert seed0 >= 7_200_000, "det_small_v2 renders use seeds >= 7,200,000 (v1 stayed below 7,100,000)"
    skip = champion_ids(root)
    rows = []
    for pack in PACKS:
        d = root / pack
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.json")):
            for e in _entries(f):
                tid = e["task_id"]
                if tid in skip or tid.startswith(FORBIDDEN_PREFIX):
                    continue
                kinds = sorted({p["part"] for p in e.get("parts", []) if p["part"] in EDGE_NUT_PARTS})
                if kinds:
                    rows.append({"task": tid, "pack": pack, "kinds": kinds})
    per_kind = {k: sum(k in r["kinds"] for r in rows) for k in EDGE_NUT_PARTS}      # balance M12/M16/M20/M24
    for r in rows:
        r["weight"] = sum(1.0 / per_kind[k] for k in r["kinds"]) / len(r["kinds"])
        del r["kinds"]
    total = sum(r["weight"] for r in rows)
    out, nxt = [], seed0
    for prof in ("public", "eval"):
        for r in rows:
            n = max(1, round(budget * 0.5 * r["weight"] / total))
            out.append({**r, "profile": prof, "scenes": n, "seed0": nxt})
            nxt += n + 10
    return out


if __name__ == "__main__":
    import sys
    rows = plan(int(sys.argv[1]) if len(sys.argv) > 1 else 6000, 7_000_000)
    print(json.dumps({"tasks": len({r["task"] for r in rows}), "scenes": sum(r["scenes"] for r in rows)}))
    for r in rows[:len(rows) // 2]:
        print(f'{r["weight"]:4.1f} {r["scenes"]:4d} {r["task"]}')


def plan_lean(budget: int, seed0: int, root: Path = ROOT) -> list[dict]:
    """`--mix leaning` (det_small_v3): every task of the train-like packs (+ the two public tasks), weight
    1 + 2 per bolt + 1 per nut/washer among its parts, half public / half eval-lean profile (camera +-5 cm).
    Each scene is rendered by gen_det_data.scene_lean. Seeds >= 7,400,000."""
    assert seed0 >= 7_400_000, "det_small_v3 renders use seeds >= 7,400,000"
    skip = champion_ids(root)
    rows = []
    for pack in PACKS:
        d = root / pack
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.json")):
            for e in _entries(f):
                tid = e["task_id"]
                if tid in skip or tid.startswith(FORBIDDEN_PREFIX):
                    continue
                w = 1.0 + sum(2 if p["part"].startswith("bolt") else 1 for p in e.get("parts", []))
                rows.append({"task": tid, "pack": pack, "weight": w})
    rows += [{"task": t, "pack": "", "weight": 3.0} for t in PUBLIC_TASKS]
    total = sum(r["weight"] for r in rows)
    out, nxt = [], seed0
    for prof in ("public", "eval"):
        for r in rows:
            n = max(1, round(budget * 0.5 * r["weight"] / total))
            out.append({**r, "profile": prof, "scenes": n, "seed0": nxt})
            nxt += n + 10
    return out
