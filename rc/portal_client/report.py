"""Turn a practice-runner / eval JSON report into portal eval records (one per task).

The organisers' `rc_runner.practice` output format is not public yet, so this accepts the common shapes:
  1. a list of episodes:                [{"task_id": .., "seed": .., "success": true, "steps": 212, "latency_ms": [..]}, ..]
  2. {"episodes" | "results" | "rollouts": [episodes...], ...metadata}
  3. per-task stats:                    {"tasks" | "per_task" | "summary": {task_id: {"success_rate": .., "n": ..}}}
                                        or a list of {"task_id": .., "success_rate": ..}
  4. a bare mapping {task_id: {stats}}
Field aliases: task_id|task|task_name, success|succeeded|is_success|solved|success_rate|mean_success|score,
steps|num_steps|length|episode_length|mean_steps, latency_ms|latencies_ms|step_latency_ms (list) or
latency_p50(_ms)/latency_p95(_ms).
"""
from __future__ import annotations

import math
from collections import defaultdict
from statistics import mean

TASK_KEYS = ("task_id", "task", "task_name", "env")
SUCCESS_KEYS = ("success", "succeeded", "is_success", "solved", "success_rate", "mean_success", "score")
STEPS_KEYS = ("steps", "num_steps", "length", "episode_length", "mean_steps", "n_steps")
LAT_LIST_KEYS = ("latency_ms", "latencies_ms", "step_latency_ms", "latencies", "act_latency_ms")
EPISODE_LIST_KEYS = ("episodes", "results", "rollouts", "runs", "records")
TASK_MAP_KEYS = ("tasks", "per_task", "summary", "by_task")


def _first(d: dict, keys):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def _rate(v) -> float | None:
    if v is None:
        return None
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    if f > 1.0:                           # a percentage or a reward > 1: treat >1 as success for episodes
        return min(1.0, f / 100.0) if f <= 100 else 1.0
    return max(0.0, f)


def _pct(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def compact_seeds(seeds: list) -> str | list:
    try:
        ints = sorted({int(s) for s in seeds})
    except (TypeError, ValueError):
        return seeds
    if not ints:
        return []
    if ints == list(range(ints[0], ints[-1] + 1)) and len(ints) > 2:
        return f"{ints[0]}-{ints[-1]}"
    return ints


def _episodes_to_records(eps: list[dict]) -> list[dict]:
    by_task: dict[str, list[dict]] = defaultdict(list)
    for e in eps:
        if not isinstance(e, dict):
            continue
        t = _first(e, TASK_KEYS)
        if t is None:
            continue
        by_task[str(t)].append(e)
    out = []
    for task, rows in sorted(by_task.items()):
        succ = [r for r in (_rate(_first(e, SUCCESS_KEYS)) for e in rows) if r is not None]
        if not succ:
            continue
        steps = [float(s) for s in (_first(e, STEPS_KEYS) for e in rows) if isinstance(s, (int, float))]
        lats: list[float] = []
        for e in rows:
            v = _first(e, LAT_LIST_KEYS)
            if isinstance(v, list):
                lats.extend(float(x) for x in v if isinstance(x, (int, float)))
            elif isinstance(v, (int, float)):
                lats.append(float(v))
        seeds = [e["seed"] for e in rows if "seed" in e]
        out.append({
            "task_id": task, "success": mean(succ), "n": len(succ),
            "seeds": compact_seeds(seeds) if seeds else None,
            "mean_steps": mean(steps) if steps else None,
            "latency_p50": _pct(lats, 0.5), "latency_p95": _pct(lats, 0.95),
        })
    return out


def _stats_to_record(task: str, st: dict) -> dict | None:
    if not isinstance(st, dict):
        r = _rate(st)
        return {"task_id": task, "success": r} if r is not None else None
    r = _rate(_first(st, SUCCESS_KEYS))
    if r is None:
        return None
    n = _first(st, ("n", "episodes", "count", "num_episodes"))
    seeds = st.get("seeds")
    return {
        "task_id": task, "success": r, "n": int(n) if isinstance(n, (int, float)) else None,
        "seeds": compact_seeds(seeds) if isinstance(seeds, list) else seeds,
        "mean_steps": _first(st, STEPS_KEYS),
        "latency_p50": _first(st, ("latency_p50", "latency_p50_ms", "p50_ms")),
        "latency_p95": _first(st, ("latency_p95", "latency_p95_ms", "p95_ms")),
    }


def evals_from_report(report, checkpoint: str | None = None, suite: str = "practice", run_id: int | None = None,
                      source: str | None = None) -> list[dict]:
    meta: dict = {}
    records: list[dict] = []
    if isinstance(report, list):
        if report and isinstance(report[0], dict) and _first(report[0], ("success_rate", "mean_success")) is not None:
            records = [r for r in (_stats_to_record(str(_first(x, TASK_KEYS)), x) for x in report) if r]
        else:
            records = _episodes_to_records(report)
    elif isinstance(report, dict):
        meta = {k: v for k, v in report.items() if isinstance(v, (str, int, float, bool)) and len(str(v)) < 200}
        eps = _first(report, EPISODE_LIST_KEYS)
        tmap = _first(report, TASK_MAP_KEYS)
        if isinstance(eps, list):
            records = _episodes_to_records(eps)
        elif isinstance(tmap, dict):
            records = [r for r in (_stats_to_record(str(k), v) for k, v in tmap.items()) if r]
        elif isinstance(tmap, list):
            records = [r for r in (_stats_to_record(str(_first(x, TASK_KEYS)), x) for x in tmap if isinstance(x, dict)) if r]
        else:
            records = [r for r in (_stats_to_record(str(k), v) for k, v in report.items() if isinstance(v, dict)) if r]
    checkpoint = checkpoint or meta.get("checkpoint") or meta.get("policy") or meta.get("model")
    if not checkpoint and run_id is None:
        raise ValueError("no checkpoint: pass --checkpoint (the report does not name one)")
    if not records:
        raise ValueError("could not find per-episode or per-task results in the report")
    extra = {"report": {k: v for k, v in meta.items() if k not in ("checkpoint",)}} if meta else {}
    if source:
        extra["source_file"] = source
    out = []
    for r in records:
        rec = {k: v for k, v in r.items() if v is not None}
        rec.update(suite=suite)
        if checkpoint:
            rec["checkpoint"] = str(checkpoint)
        if run_id is not None:
            rec["run_id"] = run_id
        if extra:
            rec["extra"] = extra
        out.append(rec)
    return out
