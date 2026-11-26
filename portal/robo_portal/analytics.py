"""Aggregations shared by the pages and /api/summary."""
from __future__ import annotations

import sqlite3
from statistics import mean

from .db import loads


def eval_matrix(conn: sqlite3.Connection, suite: str) -> dict:
    """Latest eval per (checkpoint, task) in a suite, with the per-checkpoint mean over tasks."""
    cells: dict[tuple[str, str], dict] = {}
    for r in conn.execute("SELECT * FROM evals WHERE suite = ? ORDER BY id", (suite,)):
        cells[(r["checkpoint"], r["task_id"])] = dict(r)
    ckpts: dict[str, list[float]] = {}
    tasks: set[str] = set()
    last_id: dict[str, int] = {}
    for (ck, task), r in cells.items():
        ckpts.setdefault(ck, []).append(r["success"])
        tasks.add(task)
        last_id[ck] = max(last_id.get(ck, 0), r["id"])
    means = {ck: mean(v) for ck, v in ckpts.items()}
    order = sorted(means, key=lambda c: (-means[c], -last_id[c]))
    return {"suite": suite, "checkpoints": order, "tasks": sorted(tasks), "cells": cells, "means": means,
            "counts": {ck: len(v) for ck, v in ckpts.items()}}


def best_by_suite(conn: sqlite3.Connection, suites=("clean", "perturbed", "practice", "leaderboard", "real")) -> dict:
    out = {}
    for s in suites:
        m = eval_matrix(conn, s)
        if m["checkpoints"]:
            ck = m["checkpoints"][0]
            out[s] = {"checkpoint": ck, "mean": m["means"][ck], "tasks": m["counts"][ck]}
    return out


def latest_forecasts(conn: sqlite3.Connection) -> list[dict]:
    """Latest forecast per checkpoint, newest first; `best` marks the highest 80% lower bound."""
    seen: dict[str, dict] = {}
    for r in conn.execute("SELECT * FROM forecasts ORDER BY id"):
        seen[r["checkpoint"]] = dict(r)
    rows = sorted(seen.values(), key=lambda r: -r["id"])
    for r in rows:
        r["per_axis"] = loads(r["per_axis"])
    if rows:
        key = lambda r: (r["lo80"] if r["lo80"] is not None else r["predicted_mean"])  # noqa: E731
        best = max(rows, key=key)
        for r in rows:
            r["best"] = r is best
    return rows


def flywheel(conn: sqlite3.Connection, series: str | None = None) -> dict:
    all_series = [r["series"] for r in conn.execute(
        "SELECT series, MAX(id) AS last FROM rounds GROUP BY series ORDER BY last DESC")]
    if not all_series:
        return {"series": None, "all_series": [], "rounds": [], "points": [], "human_labels": 0, "tasks": []}
    series = series if series in all_series else all_series[0]
    rounds = []
    tasks: set[str] = set()
    for r in conn.execute("SELECT * FROM rounds WHERE series = ? ORDER BY n, id", (series,)):
        d = dict(r)
        for k in ("success_before", "success_after", "dataset_delta"):
            d[k] = loads(d[k])
        for k in ("success_before", "success_after"):
            if isinstance(d[k], dict):
                tasks.update(d[k])
        d["mean_before"] = _mean_rates(d["success_before"])
        d["mean_after"] = _mean_rates(d["success_after"])
        rounds.append(d)
    points = []
    if rounds and rounds[0]["mean_before"] is not None:
        points.append(("start", rounds[0]["mean_before"], f"before round {rounds[0]['n']}: {rounds[0]['mean_before']:.0%}"))
    for d in rounds:
        if d["mean_after"] is not None:
            points.append((f"R{d['n']}", d["mean_after"],
                           f"round {d['n']}: {d['mean_after']:.0%} mean success, human labels {d['human_labels']}"))
    human = sum(int(d["human_labels"] or 0) for d in rounds)
    return {"series": series, "all_series": all_series, "rounds": rounds, "points": points,
            "human_labels": human, "tasks": sorted(tasks)}


def _mean_rates(d) -> float | None:
    if not isinstance(d, dict) or not d:
        return None
    vals = [float(v) for v in d.values() if isinstance(v, (int, float))]
    return mean(vals) if vals else None


def queue_counts(conn: sqlite3.Connection) -> dict:
    return {r["status"]: r["c"] for r in conn.execute("SELECT status, COUNT(*) AS c FROM jobs GROUP BY status")}


def summary(conn: sqlite3.Connection) -> dict:
    gates = [dict(r) for r in conn.execute("SELECT * FROM gates ORDER BY sort, id")]
    fc = latest_forecasts(conn)
    best_fc = next((r for r in fc if r.get("best")), None)
    fw = flywheel(conn)
    return {
        "gates": gates,
        "best": best_by_suite(conn),
        "best_forecast": best_fc,
        "flywheel": {"series": fw["series"], "rounds": len(fw["rounds"]), "human_labels": fw["human_labels"],
                     "points": [{"label": p[0], "success": p[1]} for p in fw["points"]]},
        "queue": queue_counts(conn),
        "counts": {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                   for t in ("datasets", "runs", "evals", "rounds", "forecasts", "files", "docs", "jobs")},
    }
