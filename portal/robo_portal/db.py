"""SQLite storage (one file, WAL). Plain sqlite3: no ORM, small memory footprint."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS members (
    id         INTEGER PRIMARY KEY,
    name       TEXT NOT NULL UNIQUE,
    role       TEXT NOT NULL DEFAULT 'member',      -- admin | member
    token_hash TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    last_seen  TEXT
);
CREATE TABLE IF NOT EXISTS datasets (
    id         INTEGER PRIMARY KEY,
    name       TEXT NOT NULL,
    uri        TEXT,
    source     TEXT,              -- oracle | dagger | teleop | mixed | other
    round      INTEGER,
    episodes   INTEGER,
    frames     INTEGER,
    tasks      TEXT,              -- json list
    view_mode  TEXT,              -- raw | painted-gt | painted-sam3 | mixed
    notes      TEXT,
    extra      TEXT,              -- json
    created_by TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    id             INTEGER PRIMARY KEY,
    name           TEXT,
    backbone       TEXT,          -- smolvla | pi05 | act | geom | other
    dataset_ids    TEXT,          -- json list of dataset ids
    params         TEXT,          -- json
    status         TEXT NOT NULL DEFAULT 'queued',
    gpu            TEXT,
    cost_usd       REAL,
    metrics        TEXT,          -- json
    checkpoint_uri TEXT,
    logs_tail      TEXT,
    job_id         INTEGER,
    notes          TEXT,
    started_at     TEXT,
    finished_at    TEXT,
    created_by     TEXT,
    created_at     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS evals (
    id          INTEGER PRIMARY KEY,
    run_id      INTEGER,
    checkpoint  TEXT NOT NULL,
    suite       TEXT NOT NULL,    -- clean | perturbed | practice | leaderboard | real | other
    task_id     TEXT NOT NULL,
    seeds       TEXT,
    success     REAL NOT NULL,    -- rate 0..1
    n           INTEGER,
    mean_steps  REAL,
    latency_p50 REAL,             -- ms
    latency_p95 REAL,             -- ms
    extra       TEXT,             -- json
    created_by  TEXT,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS evals_ckpt ON evals(checkpoint, suite, task_id);
CREATE TABLE IF NOT EXISTS rounds (
    id             INTEGER PRIMARY KEY,
    series         TEXT NOT NULL DEFAULT 'main',
    n              INTEGER NOT NULL,
    parent_run_id  INTEGER,
    run_id         INTEGER,
    dataset_id     INTEGER,
    dataset_delta  TEXT,          -- json, e.g. {"episodes": 120, "frames": 30000}
    success_before TEXT,          -- json {task_id: rate}
    success_after  TEXT,          -- json {task_id: rate}
    human_labels   INTEGER NOT NULL DEFAULT 0,
    extra          TEXT,          -- json
    notes          TEXT,
    created_by     TEXT,
    created_at     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS gates (
    id         TEXT PRIMARY KEY,  -- G0..G5
    title      TEXT NOT NULL,
    due_at     TEXT NOT NULL,     -- ISO 8601 with offset
    status     TEXT NOT NULL DEFAULT 'pending',
    evidence   TEXT,
    notes      TEXT,
    sort       INTEGER NOT NULL DEFAULT 0,
    updated_by TEXT,
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS forecasts (
    id             INTEGER PRIMARY KEY,
    checkpoint     TEXT NOT NULL,
    run_id         INTEGER,
    predicted_mean REAL NOT NULL,
    lo80           REAL,
    hi80           REAL,
    sim_clean      REAL,
    sim_perturbed  REAL,
    per_axis       TEXT,          -- json {axis: success}
    actual_real    REAL,
    registered     INTEGER NOT NULL DEFAULT 0,   -- 1 = officially registered before the real final
    extra          TEXT,          -- json
    notes          TEXT,
    registered_at  TEXT NOT NULL,
    created_by     TEXT
);
CREATE TABLE IF NOT EXISTS files (
    id         INTEGER PRIMARY KEY,
    name       TEXT NOT NULL,     -- sanitised original file name
    stored     TEXT NOT NULL,     -- file name under the files dir
    mime       TEXT NOT NULL,
    size       INTEGER NOT NULL,
    sha256     TEXT NOT NULL,
    caption    TEXT,
    link       TEXT,              -- e.g. "run:3", "eval:checkpoint-x"
    created_by TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS docs (
    name       TEXT PRIMARY KEY,
    title      TEXT,
    markdown   TEXT NOT NULL,
    version    INTEGER NOT NULL DEFAULT 1,
    updated_by TEXT,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS doc_history (
    id         INTEGER PRIMARY KEY,
    name       TEXT NOT NULL,
    version    INTEGER NOT NULL,
    markdown   TEXT NOT NULL,
    updated_by TEXT,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id           INTEGER PRIMARY KEY,
    kind         TEXT NOT NULL,   -- train | eval | factory | forecast | other
    spec         TEXT,            -- json
    priority     INTEGER NOT NULL DEFAULT 0,
    status       TEXT NOT NULL DEFAULT 'queued',  -- queued | claimed | running | done | failed | cancelled
    attempts     INTEGER NOT NULL DEFAULT 0,
    claimed_by   TEXT,            -- member name of the worker's token
    worker       TEXT,            -- worker's self-reported name (host)
    run_id       INTEGER,
    notes        TEXT,
    result       TEXT,            -- json
    log_tail     TEXT,
    created_by   TEXT,
    created_at   TEXT NOT NULL,
    claimed_at   TEXT,
    started_at   TEXT,
    heartbeat_at TEXT,
    finished_at  TEXT
);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status, kind, priority, id);
"""

# Decision gates from docs/BRIEF.md section 5 (London time; the event weekend is GMT, UTC+0).
GATES = [
    ("G0", "One scored submission exists (baseline SmolVLA through our container)", "2026-11-28T14:00:00+00:00"),
    ("G1", "At least 2k clean oracle demos; segmenter picked", "2026-11-28T17:00:00+00:00"),
    ("G2", "Backbone picked by closed-loop sim score on held-out seeds", "2026-11-28T21:00:00+00:00"),
    ("G3", "Best sim checkpoint submitted", "2026-11-29T03:00:00+00:00"),
    ("G4", "Real-final checkpoint chosen by perturbed score / forecast lower bound", "2026-11-29T08:00:00+00:00"),
    ("G5", "Frozen: final submissions in, forecast registered", "2026-11-29T11:30:00+00:00"),
]


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def connect(path: Path | str) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=10, isolation_level=None, check_same_thread=False)  # autocommit
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 10000")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA synchronous = NORMAL")
    return conn


def init_db(path: Path | str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = connect(path)
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(SCHEMA)
        conn.execute("INSERT OR IGNORE INTO settings(key, value) VALUES('schema_version', ?)", (str(SCHEMA_VERSION),))
        seed_gates(conn)
    finally:
        conn.close()


def seed_gates(conn: sqlite3.Connection) -> None:
    """Insert G0..G5 if missing. Never overwrites a gate's status or evidence."""
    for i, (gid, title, due) in enumerate(GATES):
        conn.execute(
            "INSERT OR IGNORE INTO gates(id, title, due_at, status, sort, updated_at) VALUES(?,?,?,?,?,?)",
            (gid, title, due, "pending", i, now_iso()),
        )


def get_setting(conn: sqlite3.Connection, key: str, default: str | None = None) -> str | None:
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def set_setting(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO settings(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


def loads(s: str | None):
    if s is None or s == "":
        return None
    try:
        return json.loads(s)
    except (TypeError, ValueError):
        return s


def dumps(v) -> str | None:
    if v is None:
        return None
    return json.dumps(v, separators=(",", ":"), ensure_ascii=False)
