"""Per-task TeacherConfig overrides, chosen by the observation's `task_id` (the organisers' RULES.md: "You may branch
on `task_id`"). Off unless a table is given: with no table every task gets the plain TeacherConfig().

The table is a JSON object, read once from (first found) the env RC_TASK_ROUTES (a JSON string or a file path),
`<weights>/task_routes.json`, or `task_routes.json` next to this file:

    {"default": {"release_part_gap": 0.006},
     "routes": {"bolt_to_tray": {"carry_blend": true}, "3": {"insert_two_phase": 0.01}}}

`default` applies to every task, then the task's own entry on top. Names that are not TeacherConfig fields and
values of the wrong kind are dropped with a log line, never raised: a bad table must not cost an episode. The table
holds settings only; it says nothing about what a task is.
"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from typing import Any

_TABLE: dict[str, Any] | None = None
_SRC = ""


def _read(weights: Path | None) -> tuple[dict[str, Any], str]:
    env = (os.environ.get("RC_TASK_ROUTES") or "").strip()
    cands: list[tuple[str, str | Path]] = []
    if env.startswith("{"):
        cands.append(("env", env))
    elif env:
        cands.append(("env file", Path(env)))
    if weights is not None:
        cands.append(("weights", Path(weights) / "task_routes.json"))
    cands.append(("repo", Path(__file__).with_name("task_routes.json")))
    for label, src in cands:
        try:
            if isinstance(src, Path):
                if not src.is_file():
                    continue
                text = src.read_text()
            else:
                text = src
            tab = json.loads(text)
            if not isinstance(tab, dict):
                raise ValueError("not a JSON object")
            return tab, label
        except Exception as exc:  # noqa: BLE001
            print(f"[ghost] task routes: {label} unreadable ({exc!r}), ignored", flush=True)
    return {}, ""


def load(weights: Path | None = None, force: bool = False) -> dict[str, Any]:
    global _TABLE, _SRC
    if _TABLE is None or force:
        _TABLE, _SRC = _read(weights)
        if _TABLE:
            print(f"[ghost] task routes from {_SRC}: default={len(_TABLE.get('default') or {})} settings, "
                  f"{len(_TABLE.get('routes') or {})} tasks", flush=True)
    return _TABLE


def overrides_for(task_id: Any, table: dict[str, Any] | None = None) -> dict[str, Any]:
    tab = load() if table is None else table
    out: dict[str, Any] = {}
    for part in (tab.get("default"), (tab.get("routes") or {}).get(str(task_id if task_id is not None else ""))):
        if isinstance(part, dict):
            out.update(part)
    return out


def _coerce(cur: Any, val: Any) -> Any:
    """`val` as the kind of the field's current value; raises ValueError when it does not fit."""
    if isinstance(cur, bool):
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)) and val in (0, 1):
            return bool(val)
        raise ValueError("not a bool")
    if isinstance(val, bool):
        raise ValueError("a bool for a non-bool setting")
    if isinstance(cur, int):
        if isinstance(val, int) or (isinstance(val, float) and float(val).is_integer()):
            return int(val)
        raise ValueError("not an int")
    if isinstance(cur, float):
        if isinstance(val, (int, float)):
            return float(val)
        raise ValueError("not a number")
    if isinstance(cur, str):
        if isinstance(val, str):
            return val
        raise ValueError("not a string")
    raise ValueError("this setting cannot be set from a table")


def cfg_for(task_id: Any, config_cls, table: dict[str, Any] | None = None):
    """A `config_cls()` with the task's overrides, or None when there are none (the caller's default path)."""
    tab = load() if table is None else table
    layers = [tab.get("default"), (tab.get("routes") or {}).get(str(task_id if task_id is not None else ""))]
    if not any(isinstance(part, dict) and part for part in layers):
        return None
    cfg = config_cls()
    names = {f.name for f in dataclasses.fields(cfg)}
    good: dict[str, Any] = {}
    for part in layers:                 # a dropped task value leaves the default entry's value in place
        for k, v in (part.items() if isinstance(part, dict) else ()):
            if k not in names:
                print(f"[ghost] task routes: no setting {k!r}, dropped", flush=True)
                continue
            try:
                good[k] = _coerce(getattr(cfg, k), v)
            except ValueError as exc:
                print(f"[ghost] task routes: {k}={v!r} dropped ({exc})", flush=True)
    return dataclasses.replace(cfg, **good) if good else None
