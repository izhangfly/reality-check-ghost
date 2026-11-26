"""Field specs for the record types, with strict validation (unknown fields are rejected)."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime

from fastapi import HTTPException

from .db import dumps, loads


@dataclass
class F:
    kind: str                         # str | text | int | float | json | time | rate | bool
    required: bool = False
    choices: tuple[str, ...] | None = None
    default: object = None
    max_len: int = 0                  # 0 = default: 2,000 for str, 200,000 for text

    def __post_init__(self):
        if not self.max_len:
            self.max_len = 200_000 if self.kind == "text" else 2000


@dataclass
class Res:
    table: str
    fields: dict[str, F]
    server: tuple[str, ...] = ("created_by", "created_at")   # columns the server fills
    filters: tuple[str, ...] = ()
    order: str = "id DESC"
    extra_out: tuple[str, ...] = field(default_factory=tuple)

    @property
    def columns(self) -> list[str]:
        return ["id", *self.fields, *self.server, *self.extra_out]


BACKBONES = ("smolvla", "pi05", "act", "geom", "other")
SOURCES = ("oracle", "dagger", "teleop", "mixed", "other")
VIEW_MODES = ("raw", "painted-gt", "painted-sam3", "mixed")
RUN_STATUS = ("queued", "running", "done", "failed", "cancelled")
SUITES = ("clean", "perturbed", "practice", "leaderboard", "real", "other")
GATE_STATUS = ("pending", "on-track", "at-risk", "passed", "missed")
JOB_KINDS = ("train", "eval", "factory", "forecast", "other")
JOB_STATUS = ("queued", "claimed", "running", "done", "failed", "cancelled")

RESOURCES: dict[str, Res] = {
    "datasets": Res(
        table="datasets",
        fields={
            "name": F("str", required=True, max_len=200),
            "uri": F("str", max_len=1000),
            "source": F("str", choices=SOURCES),
            "round": F("int"),
            "episodes": F("int"),
            "frames": F("int"),
            "tasks": F("json"),
            "view_mode": F("str", choices=VIEW_MODES),
            "notes": F("text"),
            "extra": F("json"),
        },
        filters=("name", "source", "round", "view_mode", "created_by"),
    ),
    "runs": Res(
        table="runs",
        fields={
            "name": F("str", max_len=200),
            "backbone": F("str", required=True, choices=BACKBONES),
            "dataset_ids": F("json"),
            "params": F("json"),
            "status": F("str", choices=RUN_STATUS, default="queued"),
            "gpu": F("str", max_len=100),
            "cost_usd": F("float"),
            "metrics": F("json"),
            "checkpoint_uri": F("str", max_len=1000),
            "logs_tail": F("text", max_len=65536),
            "job_id": F("int"),
            "notes": F("text"),
            "started_at": F("time"),
            "finished_at": F("time"),
        },
        filters=("backbone", "status", "gpu", "job_id", "created_by"),
    ),
    "evals": Res(
        table="evals",
        fields={
            "run_id": F("int"),
            "checkpoint": F("str", max_len=1000),
            "suite": F("str", required=True, choices=SUITES),
            "task_id": F("str", required=True, max_len=200),
            "seeds": F("json"),
            "success": F("rate", required=True),
            "n": F("int"),
            "mean_steps": F("float"),
            "latency_p50": F("float"),
            "latency_p95": F("float"),
            "extra": F("json"),
        },
        filters=("run_id", "checkpoint", "suite", "task_id", "created_by"),
    ),
    "rounds": Res(
        table="rounds",
        fields={
            "series": F("str", default="main", max_len=100),
            "n": F("int", required=True),
            "parent_run_id": F("int"),
            "run_id": F("int"),
            "dataset_id": F("int"),
            "dataset_delta": F("json"),
            "success_before": F("json"),
            "success_after": F("json"),
            "human_labels": F("int", default=0),
            "extra": F("json"),
            "notes": F("text"),
        },
        filters=("series", "n", "run_id", "created_by"),
        order="series, n",
    ),
    "forecasts": Res(
        table="forecasts",
        fields={
            "checkpoint": F("str", required=True, max_len=1000),
            "run_id": F("int"),
            "predicted_mean": F("rate", required=True),
            "lo80": F("rate"),
            "hi80": F("rate"),
            "sim_clean": F("rate"),
            "sim_perturbed": F("rate"),
            "per_axis": F("json"),
            "actual_real": F("rate"),
            "registered": F("bool", default=False),
            "extra": F("json"),
            "notes": F("text"),
        },
        server=("registered_at", "created_by"),
        filters=("checkpoint", "run_id", "created_by"),
    ),
    "gates": Res(
        table="gates",
        fields={
            "title": F("str", max_len=300),
            "due_at": F("time"),
            "status": F("str", choices=GATE_STATUS),
            "evidence": F("str", max_len=2000),
            "notes": F("text"),
            "sort": F("int"),
        },
        server=("updated_by", "updated_at"),
        order="sort, id",
    ),
    "jobs": Res(
        table="jobs",
        fields={
            "kind": F("str", required=True, choices=JOB_KINDS),
            "spec": F("json"),
            "priority": F("int", default=0),
            "run_id": F("int"),
            "notes": F("text"),
        },
        server=("created_by", "created_at"),
        extra_out=("status", "attempts", "claimed_by", "worker", "result", "log_tail",
                   "claimed_at", "started_at", "heartbeat_at", "finished_at"),
        filters=("kind", "status", "claimed_by", "worker", "run_id", "created_by"),
    ),
}

JSON_COLUMNS = {"tasks", "extra", "dataset_ids", "params", "metrics", "seeds", "dataset_delta",
                "success_before", "success_after", "per_axis", "spec", "result"}


def _bad(msg: str) -> HTTPException:
    return HTTPException(status_code=422, detail=msg)


def coerce(name: str, spec: F, v):
    if v is None:
        if spec.required:
            raise _bad(f"{name} is required")
        return None
    k = spec.kind
    if k in ("str", "text", "time"):
        if isinstance(v, (int, float)) and k == "str":
            v = str(v)
        if not isinstance(v, str):
            raise _bad(f"{name} must be a string")
        v = v.strip()
        if k == "text":
            if len(v) > spec.max_len:            # logs keep their end, notes their start
                v = v[-spec.max_len:] if name.endswith("tail") else v[:spec.max_len]
        elif len(v) > spec.max_len:
            raise _bad(f"{name} longer than {spec.max_len} characters")
        if spec.required and not v:
            raise _bad(f"{name} must not be empty")
        if spec.choices and v not in spec.choices:
            raise _bad(f"{name} must be one of {', '.join(spec.choices)}")
        if k == "time" and v:
            try:
                datetime.fromisoformat(v.replace("Z", "+00:00"))
            except ValueError:
                raise _bad(f"{name} must be an ISO 8601 time")
        return v
    if k == "int":
        if isinstance(v, bool) or not isinstance(v, (int, float, str)):
            raise _bad(f"{name} must be an integer")
        try:
            f = float(v)
        except ValueError:
            raise _bad(f"{name} must be an integer")
        if not math.isfinite(f) or f != int(f):
            raise _bad(f"{name} must be an integer")
        return int(f)
    if k in ("float", "rate"):
        if isinstance(v, bool) or not isinstance(v, (int, float, str)):
            raise _bad(f"{name} must be a number")
        try:
            f = float(v)
        except ValueError:
            raise _bad(f"{name} must be a number")
        if not math.isfinite(f):
            raise _bad(f"{name} must be finite")
        if k == "rate" and not 0.0 <= f <= 1.0:
            raise _bad(f"{name} must be a rate between 0 and 1 (got {f})")
        return f
    if k == "bool":
        if isinstance(v, bool):
            return int(v)
        if v in (0, 1):
            return int(v)
        if isinstance(v, str) and v.lower() in ("true", "false", "1", "0", "yes", "no"):
            return int(v.lower() in ("true", "1", "yes"))
        raise _bad(f"{name} must be true or false")
    if k == "json":
        if isinstance(v, str):
            s = v.strip()
            if s[:1] in ("{", "["):
                try:
                    v = json.loads(s)
                except ValueError:
                    raise _bad(f"{name} is not valid JSON")
        out = dumps(v)
        if out is not None and len(out) > 200_000:
            raise _bad(f"{name} too large")
        return out
    raise _bad(f"unsupported field kind {k}")


def validate(res: Res, data: dict, partial: bool = False) -> dict:
    if not isinstance(data, dict):
        raise _bad("body must be a JSON object")
    unknown = sorted(set(data) - set(res.fields))
    if unknown:
        raise _bad(f"unknown field(s): {', '.join(unknown)}; allowed: {', '.join(res.fields)}")
    out = {}
    for name, spec in res.fields.items():
        if name in data:
            out[name] = coerce(name, spec, data[name])
        elif not partial:
            if spec.default is not None:
                out[name] = coerce(name, spec, spec.default)
            elif spec.required:
                raise _bad(f"{name} is required")
    return out


def row_out(row) -> dict:
    d = dict(row)
    for k in list(d):
        if k in JSON_COLUMNS:
            d[k] = loads(d[k])
    if "registered" in d:
        d["registered"] = bool(d["registered"])
    return d
