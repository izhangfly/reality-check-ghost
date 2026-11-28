"""JSON API under /api. Bearer token auth (member or admin); GET also accepts the web session."""
from __future__ import annotations

import hashlib
import os
import re
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, Depends, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse

from . import __version__
from .analytics import summary
from .auth import hash_token, new_token
from .db import dumps, now_iso
from .deps import admin_actor, api_actor, get_db
from .resources import JOB_KINDS, RESOURCES, Res, row_out, validate

router = APIRouter(prefix="/api")

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
GATE_RE = re.compile(r"^[A-Za-z0-9_-]{1,16}$")
FILE_TYPES = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp",
    ".svg": "image/svg+xml", ".mp4": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime",
    ".json": "application/json", ".jsonl": "application/x-ndjson", ".txt": "text/plain", ".log": "text/plain",
    ".csv": "text/csv", ".md": "text/markdown", ".yaml": "text/yaml", ".yml": "text/yaml", ".pdf": "application/pdf",
}
LOG_TAIL_MAX = 64 * 1024


def _tail(s: Any) -> str | None:
    if s is None:
        return None
    s = str(s)
    return s[-LOG_TAIL_MAX:]


def _get(conn: sqlite3.Connection, res: Res, rid) -> dict:
    row = conn.execute(f"SELECT * FROM {res.table} WHERE id = ?", (rid,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"{res.table[:-1]} {rid} not found")
    return row_out(row)


def _insert(conn: sqlite3.Connection, table: str, vals: dict) -> int:
    cols = list(vals)
    cur = conn.execute(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                       [vals[c] for c in cols])
    return cur.lastrowid


def _update(conn: sqlite3.Connection, table: str, key: str, kval, vals: dict) -> None:
    if not vals:
        return
    sets = ", ".join(f"{c} = ?" for c in vals)
    conn.execute(f"UPDATE {table} SET {sets} WHERE {key} = ?", [*vals.values(), kval])


def _list(conn: sqlite3.Connection, res: Res, request: Request) -> list[dict]:
    where, args = [], []
    qp = request.query_params
    for k in res.filters:
        if k in qp:
            where.append(f"{k} = ?")
            args.append(qp[k])
    if "since_id" in qp:
        where.append("id > ?")
        args.append(int(qp["since_id"]))
    try:
        limit = max(1, min(1000, int(qp.get("limit", 200))))
        offset = max(0, int(qp.get("offset", 0)))
    except ValueError:
        raise HTTPException(status_code=422, detail="limit/offset must be integers")
    sql = f"SELECT * FROM {res.table}" + (f" WHERE {' AND '.join(where)}" if where else "")
    sql += f" ORDER BY {res.order} LIMIT ? OFFSET ?"
    return [row_out(r) for r in conn.execute(sql, [*args, limit, offset])]


def _run_timestamps(vals: dict, current: dict | None = None) -> None:
    st = vals.get("status")
    cur = current or {}
    if st == "running" and not (vals.get("started_at") or cur.get("started_at")):
        vals["started_at"] = now_iso()
    if st in ("done", "failed", "cancelled") and not (vals.get("finished_at") or cur.get("finished_at")):
        vals["finished_at"] = now_iso()


# ----------------------------------------------------------------------------- health / identity / summary
@router.get("/health")
def health(conn: sqlite3.Connection = Depends(get_db)):
    conn.execute("SELECT 1").fetchone()
    return {"ok": True, "service": "robo-portal", "version": __version__, "time": now_iso()}


@router.get("/whoami")
def whoami(actor: dict = Depends(api_actor)):
    return {"name": actor["name"], "role": actor["role"]}


@router.get("/guide", response_class=PlainTextResponse)
def agent_guide(actor: dict = Depends(api_actor)):
    """The agent guide (generated from the CLI: docs/PORTAL_CLI.md in the team repo)."""
    p = Path(__file__).with_name("agent_guide.md")
    if not p.exists():
        raise HTTPException(status_code=404, detail="agent guide not deployed")
    return PlainTextResponse(p.read_text(), media_type="text/markdown; charset=utf-8")


@router.get("/summary")
def api_summary(actor: dict = Depends(api_actor), conn: sqlite3.Connection = Depends(get_db)):
    return summary(conn)


# ----------------------------------------------------------------------------- generic CRUD
def _add_crud(name: str, res: Res) -> None:
    single = name[:-1]

    @router.post(f"/{name}", status_code=201, name=f"create_{single}")
    def create(payload: Any = Body(None), actor: dict = Depends(api_actor), conn: sqlite3.Connection = Depends(get_db)):
        vals = validate(res, payload)
        if name == "runs":
            _run_timestamps(vals)
        if name == "forecasts":
            vals["registered_at"] = now_iso()
        else:
            vals["created_at"] = now_iso()
        vals["created_by"] = actor["name"]
        rid = _insert(conn, res.table, vals)
        return _get(conn, res, rid)

    @router.get(f"/{name}", name=f"list_{name}")
    def list_(request: Request, actor: dict = Depends(api_actor), conn: sqlite3.Connection = Depends(get_db)):
        return _list(conn, res, request)

    @router.get(f"/{name}/{{rid}}", name=f"get_{single}")
    def get_(rid: int, actor: dict = Depends(api_actor), conn: sqlite3.Connection = Depends(get_db)):
        return _get(conn, res, rid)

    @router.patch(f"/{name}/{{rid}}", name=f"patch_{single}")
    def patch(rid: int, payload: Any = Body(None), actor: dict = Depends(api_actor),
              conn: sqlite3.Connection = Depends(get_db)):
        current = _get(conn, res, rid)
        vals = validate(res, payload, partial=True)
        if not vals:
            raise HTTPException(status_code=422, detail="nothing to update")
        if name == "runs":
            _run_timestamps(vals, current)
        _update(conn, res.table, "id", rid, vals)
        return _get(conn, res, rid)

    @router.delete(f"/{name}/{{rid}}", name=f"delete_{single}")
    def delete(rid: int, actor: dict = Depends(api_actor), conn: sqlite3.Connection = Depends(get_db)):
        _get(conn, res, rid)
        conn.execute(f"DELETE FROM {res.table} WHERE id = ?", (rid,))
        return {"deleted": rid}


for _n in ("datasets", "runs", "rounds", "forecasts"):
    _add_crud(_n, RESOURCES[_n])


# ----------------------------------------------------------------------------- evals (bulk)
EVALS = RESOURCES["evals"]


@router.post("/evals", status_code=201)
def create_evals(payload: Any = Body(None), actor: dict = Depends(api_actor), conn: sqlite3.Connection = Depends(get_db)):
    items = payload.get("evals") if isinstance(payload, dict) and "evals" in payload else payload
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list) or not items:
        raise HTTPException(status_code=422, detail="send one eval object, a list, or {\"evals\": [...]}")
    if len(items) > 5000:
        raise HTTPException(status_code=413, detail="at most 5000 evals per request")
    rows = []
    for i, item in enumerate(items):
        try:
            vals = validate(EVALS, item)
        except HTTPException as e:
            raise HTTPException(status_code=422, detail=f"eval #{i}: {e.detail}")
        if not vals.get("checkpoint"):
            if vals.get("run_id") is None:
                raise HTTPException(status_code=422, detail=f"eval #{i}: checkpoint or run_id is required")
            run = conn.execute("SELECT checkpoint_uri FROM runs WHERE id = ?", (vals["run_id"],)).fetchone()
            if not run:
                raise HTTPException(status_code=422, detail=f"eval #{i}: run {vals['run_id']} not found")
            vals["checkpoint"] = run["checkpoint_uri"] or f"run:{vals['run_id']}"
        vals["created_by"] = actor["name"]
        vals["created_at"] = now_iso()
        rows.append(vals)
    conn.execute("BEGIN IMMEDIATE")
    try:
        ids = [_insert(conn, "evals", v) for v in rows]
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return {"count": len(ids), "ids": ids}


@router.get("/evals")
def list_evals(request: Request, actor: dict = Depends(api_actor), conn: sqlite3.Connection = Depends(get_db)):
    return _list(conn, EVALS, request)


@router.get("/evals/{rid}")
def get_eval(rid: int, actor: dict = Depends(api_actor), conn: sqlite3.Connection = Depends(get_db)):
    return _get(conn, EVALS, rid)


@router.delete("/evals/{rid}")
def delete_eval(rid: int, actor: dict = Depends(api_actor), conn: sqlite3.Connection = Depends(get_db)):
    _get(conn, EVALS, rid)
    conn.execute("DELETE FROM evals WHERE id = ?", (rid,))
    return {"deleted": rid}


# ----------------------------------------------------------------------------- gates
GATES = RESOURCES["gates"]


def _gate(conn, gid: str) -> dict:
    row = conn.execute("SELECT * FROM gates WHERE id = ?", (gid,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"gate {gid} not found")
    return dict(row)


@router.get("/gates")
def list_gates(actor: dict = Depends(api_actor), conn: sqlite3.Connection = Depends(get_db)):
    return [dict(r) for r in conn.execute("SELECT * FROM gates ORDER BY sort, id")]


@router.get("/gates/{gid}")
def get_gate(gid: str, actor: dict = Depends(api_actor), conn: sqlite3.Connection = Depends(get_db)):
    return _gate(conn, gid.upper())


@router.patch("/gates/{gid}")
@router.put("/gates/{gid}")
def put_gate(gid: str, request: Request, payload: Any = Body(None), actor: dict = Depends(api_actor),
             conn: sqlite3.Connection = Depends(get_db)):
    gid = gid.upper()
    if not GATE_RE.match(gid):
        raise HTTPException(status_code=422, detail="gate id must be 1-16 letters, digits, - or _")
    vals = validate(GATES, payload, partial=True)
    vals["updated_by"] = actor["name"]
    vals["updated_at"] = now_iso()
    exists = conn.execute("SELECT 1 FROM gates WHERE id = ?", (gid,)).fetchone()
    if exists:
        _update(conn, "gates", "id", gid, vals)
    else:
        if request.method == "PATCH":
            raise HTTPException(status_code=404, detail=f"gate {gid} not found (use PUT to create)")
        if not vals.get("title") or not vals.get("due_at"):
            raise HTTPException(status_code=422, detail="a new gate needs title and due_at")
        vals.setdefault("status", "pending")
        vals["id"] = gid
        _insert(conn, "gates", vals)
    return _gate(conn, gid)


@router.delete("/gates/{gid}")
def delete_gate(gid: str, actor: dict = Depends(admin_actor), conn: sqlite3.Connection = Depends(get_db)):
    _gate(conn, gid.upper())
    conn.execute("DELETE FROM gates WHERE id = ?", (gid.upper(),))
    return {"deleted": gid.upper()}


# ----------------------------------------------------------------------------- jobs
JOBS = RESOURCES["jobs"]


@router.post("/jobs", status_code=201)
def create_job(payload: Any = Body(None), actor: dict = Depends(api_actor), conn: sqlite3.Connection = Depends(get_db)):
    vals = validate(JOBS, payload)
    vals.update(status="queued", created_by=actor["name"], created_at=now_iso())
    return _get(conn, JOBS, _insert(conn, "jobs", vals))


@router.get("/jobs")
def list_jobs(request: Request, actor: dict = Depends(api_actor), conn: sqlite3.Connection = Depends(get_db)):
    return _list(conn, JOBS, request)


def requeue_stale(conn: sqlite3.Connection, stale_s: int, max_attempts: int) -> int:
    cutoff = (datetime.now(timezone.utc) - timedelta(seconds=stale_s)).replace(microsecond=0) \
        .isoformat().replace("+00:00", "Z")
    n = 0
    for r in conn.execute("SELECT id, attempts, log_tail FROM jobs WHERE status IN ('claimed','running') "
                          "AND heartbeat_at < ?", (cutoff,)).fetchall():
        note = f"\n[portal {now_iso()}] no heartbeat for {stale_s}s"
        if r["attempts"] >= max_attempts:
            conn.execute("UPDATE jobs SET status='failed', finished_at=?, log_tail=? WHERE id=?",
                         (now_iso(), _tail((r["log_tail"] or "") + note + "; giving up"), r["id"]))
        else:
            conn.execute("UPDATE jobs SET status='queued', claimed_by=NULL, worker=NULL, log_tail=? WHERE id=?",
                         (_tail((r["log_tail"] or "") + note + "; re-queued"), r["id"]))
        n += 1
    return n


@router.post("/jobs/claim")
def claim_job(request: Request, payload: Any = Body(None), actor: dict = Depends(api_actor),
              conn: sqlite3.Connection = Depends(get_db)):
    payload = payload or {}
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="body must be {\"worker\": str, \"kinds\": [..]}")
    kinds = payload.get("kinds") or list(JOB_KINDS)
    if isinstance(kinds, str):
        kinds = [k.strip() for k in kinds.split(",") if k.strip()]
    bad = [k for k in kinds if k not in JOB_KINDS]
    if bad:
        raise HTTPException(status_code=422, detail=f"unknown job kind(s): {bad}")
    worker = str(payload.get("worker") or actor["name"])[:100]
    s = request.app.state.settings
    requeue_stale(conn, s.job_stale_s, s.job_max_attempts)
    conn.execute("BEGIN IMMEDIATE")
    try:
        row = conn.execute(
            f"SELECT id FROM jobs WHERE status = 'queued' AND kind IN ({','.join('?' * len(kinds))}) "
            "ORDER BY priority DESC, id LIMIT 1", kinds).fetchone()
        if row:
            t = now_iso()
            conn.execute("UPDATE jobs SET status='claimed', claimed_by=?, worker=?, claimed_at=?, heartbeat_at=?, "
                         "attempts=attempts+1 WHERE id=?", (actor["name"], worker, t, t, row["id"]))
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    if not row:
        return Response(status_code=204)
    return _get(conn, JOBS, row["id"])


def _own_job(conn, jid: int, actor: dict, worker: str | None = None) -> dict:
    job = _get(conn, JOBS, jid)
    if job["status"] in ("claimed", "running") and job["claimed_by"] != actor["name"] and actor["role"] != "admin":
        raise HTTPException(status_code=403, detail=f"job {jid} is claimed by {job['claimed_by']}")
    if worker and job["worker"] and worker != job["worker"]:
        raise HTTPException(status_code=403, detail=f"job {jid} is claimed by worker {job['worker']}")
    return job


@router.post("/jobs/{jid}/heartbeat")
def heartbeat(jid: int, payload: Any = Body(None), actor: dict = Depends(api_actor),
              conn: sqlite3.Connection = Depends(get_db)):
    payload = payload if isinstance(payload, dict) else {}
    worker = str(payload.get("worker") or "")[:100] or None
    job = _own_job(conn, jid, actor, worker=worker)
    if job["status"] == "cancelled":
        return {"id": jid, "status": "cancelled", "cancel": True}
    if job["status"] in ("done", "failed"):
        raise HTTPException(status_code=409, detail=f"job {jid} is already {job['status']}")
    vals = {"status": "running", "heartbeat_at": now_iso(), "claimed_by": actor["name"]}
    if not job["started_at"]:
        vals["started_at"] = now_iso()
    if job["status"] == "queued":            # re-queued as stale while the worker was still alive: take it back
        vals["worker"] = str(payload.get("worker") or job["worker"] or actor["name"])[:100]
    if "log_tail" in payload:
        vals["log_tail"] = _tail(payload["log_tail"])
    if "progress" in payload:
        vals["result"] = dumps({"progress": payload["progress"]})
    _update(conn, "jobs", "id", jid, vals)
    return {"id": jid, "status": "running", "cancel": False}


@router.post("/jobs/{jid}/finish")
def finish_job(jid: int, payload: Any = Body(None), actor: dict = Depends(api_actor),
               conn: sqlite3.Connection = Depends(get_db)):
    payload = payload if isinstance(payload, dict) else {}
    worker = str(payload.get("worker") or "")[:100] or None
    job = _own_job(conn, jid, actor, worker=worker)
    status = payload.get("status", "done")
    if status not in ("done", "failed"):
        raise HTTPException(status_code=422, detail="status must be done or failed")
    if job["status"] in ("done", "failed", "cancelled"):
        raise HTTPException(status_code=409, detail=f"job {jid} is already {job['status']}")
    vals = {"status": status, "finished_at": now_iso(), "heartbeat_at": now_iso()}
    if "result" in payload:
        vals["result"] = dumps(payload["result"])
    if "log_tail" in payload:
        vals["log_tail"] = _tail(payload["log_tail"])
    if "run_id" in payload and payload["run_id"] is not None:
        vals["run_id"] = int(payload["run_id"])
    if not job["started_at"]:
        vals["started_at"] = job["claimed_at"] or now_iso()
    _update(conn, "jobs", "id", jid, vals)
    return _get(conn, JOBS, jid)


@router.post("/jobs/{jid}/cancel")
def cancel_job(jid: int, actor: dict = Depends(api_actor), conn: sqlite3.Connection = Depends(get_db)):
    job = _get(conn, JOBS, jid)
    if job["status"] not in ("queued", "claimed", "running"):
        raise HTTPException(status_code=409, detail=f"job {jid} is {job['status']}")
    _update(conn, "jobs", "id", jid, {"status": "cancelled", "finished_at": now_iso()})
    return _get(conn, JOBS, jid)


@router.post("/jobs/{jid}/requeue")
def requeue_job(jid: int, actor: dict = Depends(api_actor), conn: sqlite3.Connection = Depends(get_db)):
    job = _get(conn, JOBS, jid)
    if job["status"] not in ("failed", "cancelled", "done"):
        raise HTTPException(status_code=409, detail=f"job {jid} is {job['status']}")
    _update(conn, "jobs", "id", jid, {"status": "queued", "claimed_by": None, "worker": None, "claimed_at": None,
                                       "started_at": None, "finished_at": None, "heartbeat_at": None, "attempts": 0})
    return _get(conn, JOBS, jid)


@router.get("/jobs/{jid}")
def get_job(jid: int, actor: dict = Depends(api_actor), conn: sqlite3.Connection = Depends(get_db)):
    return _get(conn, JOBS, jid)


@router.delete("/jobs/{jid}")
def delete_job(jid: int, actor: dict = Depends(api_actor), conn: sqlite3.Connection = Depends(get_db)):
    _get(conn, JOBS, jid)
    conn.execute("DELETE FROM jobs WHERE id = ?", (jid,))
    return {"deleted": jid}


# ----------------------------------------------------------------------------- docs
def doc_title(markdown: str, name: str) -> str:
    for line in markdown.splitlines():
        if line.startswith("# "):
            return line[2:].strip()[:200]
    return name


def save_doc(conn: sqlite3.Connection, name: str, markdown: str, title: str | None, who: str, max_bytes: int) -> dict:
    if not NAME_RE.match(name):
        raise HTTPException(status_code=422, detail="doc name: lowercase letters, digits, . _ - (max 64)")
    if len(markdown.encode()) > max_bytes:
        raise HTTPException(status_code=413, detail=f"doc larger than {max_bytes} bytes")
    title = (title or doc_title(markdown, name))[:200]
    t = now_iso()
    conn.execute("BEGIN IMMEDIATE")
    try:
        old = conn.execute("SELECT * FROM docs WHERE name = ?", (name,)).fetchone()
        if old:
            if old["markdown"] == markdown and old["title"] == title:
                conn.execute("COMMIT")
                return _doc_meta(old) | {"unchanged": True}
            conn.execute("INSERT INTO doc_history(name, version, markdown, updated_by, updated_at) VALUES(?,?,?,?,?)",
                         (name, old["version"], old["markdown"], old["updated_by"], old["updated_at"]))
            conn.execute("DELETE FROM doc_history WHERE name = ? AND id NOT IN "
                         "(SELECT id FROM doc_history WHERE name = ? ORDER BY id DESC LIMIT 20)", (name, name))
            conn.execute("UPDATE docs SET title=?, markdown=?, version=version+1, updated_by=?, updated_at=? WHERE name=?",
                         (title, markdown, who, t, name))
        else:
            conn.execute("INSERT INTO docs(name, title, markdown, version, updated_by, updated_at) VALUES(?,?,?,?,?,?)",
                         (name, title, markdown, 1, who, t))
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return _doc_meta(conn.execute("SELECT * FROM docs WHERE name = ?", (name,)).fetchone())


def _doc_meta(row) -> dict:
    return {"id": row["name"], "name": row["name"], "title": row["title"], "version": row["version"], "updated_by": row["updated_by"],
            "updated_at": row["updated_at"], "bytes": len(row["markdown"].encode()), "url": f"/docs/{row['name']}"}


@router.put("/docs/{name}")
async def put_doc(name: str, request: Request, actor: dict = Depends(api_actor),
                  conn: sqlite3.Connection = Depends(get_db)):
    ctype = request.headers.get("content-type", "")
    raw = await request.body()
    title = None
    if ctype.startswith("application/json"):
        import json
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            raise HTTPException(status_code=422, detail="invalid JSON")
        if not isinstance(body, dict) or not isinstance(body.get("markdown"), str):
            raise HTTPException(status_code=422, detail="JSON body must be {\"markdown\": str, \"title\"?: str}")
        markdown, title = body["markdown"], body.get("title")
    else:
        try:
            markdown = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise HTTPException(status_code=422, detail="body must be UTF-8 markdown")
    return save_doc(conn, name, markdown, title, actor["name"], request.app.state.settings.doc_max_bytes)


@router.get("/docs")
def list_docs(actor: dict = Depends(api_actor), conn: sqlite3.Connection = Depends(get_db)):
    return [_doc_meta(r) for r in conn.execute("SELECT * FROM docs ORDER BY name")]


@router.get("/docs/{name}")
def get_doc(name: str, actor: dict = Depends(api_actor), conn: sqlite3.Connection = Depends(get_db)):
    row = conn.execute("SELECT * FROM docs WHERE name = ?", (name,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"doc {name} not found")
    return _doc_meta(row) | {"markdown": row["markdown"]}


@router.delete("/docs/{name}")
def delete_doc(name: str, actor: dict = Depends(api_actor), conn: sqlite3.Connection = Depends(get_db)):
    if not conn.execute("SELECT 1 FROM docs WHERE name = ?", (name,)).fetchone():
        raise HTTPException(status_code=404, detail=f"doc {name} not found")
    conn.execute("DELETE FROM docs WHERE name = ?", (name,))
    return {"deleted": name}


# ----------------------------------------------------------------------------- files
def safe_name(name: str) -> str:
    base = os.path.basename(name or "file").strip()
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._") or "file"
    return base[-120:]


def store_upload(conn: sqlite3.Connection, settings, upload: UploadFile, caption: str | None, link: str | None,
                 who: str) -> dict:
    name = safe_name(upload.filename or "file")
    ext = Path(name).suffix.lower()
    if ext not in FILE_TYPES:
        raise HTTPException(status_code=415, detail=f"file type {ext or '(none)'} not allowed; "
                                                    f"allowed: {' '.join(sorted(FILE_TYPES))}")
    d = Path(settings.files_dir)
    d.mkdir(parents=True, exist_ok=True)
    stored = secrets.token_hex(10) + ext
    tmp = d / (stored + ".part")
    h, size = hashlib.sha256(), 0
    try:
        with open(tmp, "wb") as out:
            while chunk := upload.file.read(1 << 20):
                size += len(chunk)
                if size > settings.file_max_bytes:
                    raise HTTPException(status_code=413, detail=f"file larger than {settings.file_max_bytes // 2**20} MB")
                h.update(chunk)
                out.write(chunk)
        used = conn.execute("SELECT COALESCE(SUM(size), 0) FROM files").fetchone()[0]
        if used + size > settings.files_total_bytes:
            raise HTTPException(status_code=507, detail="file store full (2 GB cap); delete old files first")
        if size == 0:
            raise HTTPException(status_code=422, detail="empty file")
        os.replace(tmp, d / stored)
    finally:
        if tmp.exists():
            tmp.unlink()
    fid = _insert(conn, "files", {"name": name, "stored": stored, "mime": FILE_TYPES[ext], "size": size,
                                  "sha256": h.hexdigest(), "caption": (caption or "")[:500] or None,
                                  "link": (link or "")[:200] or None, "created_by": who, "created_at": now_iso()})
    return file_meta(conn.execute("SELECT * FROM files WHERE id = ?", (fid,)).fetchone())


def file_meta(row) -> dict:
    d = dict(row)
    d.pop("stored", None)
    d["url"] = f"/files/{d['id']}/{d['name']}"
    return d


@router.post("/files", status_code=201)
def upload_file(request: Request, file: UploadFile = File(...), caption: str | None = Form(None),
                link: str | None = Form(None), actor: dict = Depends(api_actor),
                conn: sqlite3.Connection = Depends(get_db)):
    return store_upload(conn, request.app.state.settings, file, caption, link, actor["name"])


@router.get("/files")
def list_files(actor: dict = Depends(api_actor), conn: sqlite3.Connection = Depends(get_db)):
    return [file_meta(r) for r in conn.execute("SELECT * FROM files ORDER BY id DESC")]


@router.get("/files/{fid}")
def get_file_meta(fid: int, actor: dict = Depends(api_actor), conn: sqlite3.Connection = Depends(get_db)):
    row = conn.execute("SELECT * FROM files WHERE id = ?", (fid,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"file {fid} not found")
    return file_meta(row)


@router.get("/files/{fid}/content")
def get_file_content(fid: int, request: Request, actor: dict = Depends(api_actor),
                     conn: sqlite3.Connection = Depends(get_db)):
    """Download an uploaded file with a bearer token (agents)."""
    row = conn.execute("SELECT * FROM files WHERE id = ?", (fid,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"file {fid} not found")
    p = Path(request.app.state.settings.files_dir) / row["stored"]
    if not p.exists():
        raise HTTPException(status_code=410, detail="file missing on disk")
    return FileResponse(p, media_type="application/octet-stream", filename=row["name"],
                        content_disposition_type="attachment")


def remove_file(conn: sqlite3.Connection, settings, fid: int) -> None:
    row = conn.execute("SELECT * FROM files WHERE id = ?", (fid,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"file {fid} not found")
    p = Path(settings.files_dir) / row["stored"]
    if p.exists():
        p.unlink()
    conn.execute("DELETE FROM files WHERE id = ?", (fid,))


@router.delete("/files/{fid}")
def delete_file(fid: int, request: Request, actor: dict = Depends(api_actor), conn: sqlite3.Connection = Depends(get_db)):
    remove_file(conn, request.app.state.settings, fid)
    return {"deleted": fid}


# ----------------------------------------------------------------------------- members (admin)
@router.get("/members")
def list_members(actor: dict = Depends(admin_actor), conn: sqlite3.Connection = Depends(get_db)):
    return [dict(r) for r in conn.execute("SELECT id, name, role, created_at, last_seen FROM members ORDER BY id")]


@router.post("/members", status_code=201)
def add_member(payload: Any = Body(None), actor: dict = Depends(admin_actor), conn: sqlite3.Connection = Depends(get_db)):
    payload = payload if isinstance(payload, dict) else {}
    name = str(payload.get("name", "")).strip().lower()
    role = payload.get("role", "member")
    if not NAME_RE.match(name) or role not in ("member", "admin"):
        raise HTTPException(status_code=422, detail="name: lowercase slug; role: member | admin")
    if conn.execute("SELECT 1 FROM members WHERE name = ?", (name,)).fetchone():
        raise HTTPException(status_code=409, detail=f"member {name} exists (rotate its token instead)")
    token = new_token()
    _insert(conn, "members", {"name": name, "role": role, "token_hash": hash_token(token), "created_at": now_iso()})
    return {"name": name, "role": role, "token": token, "note": "shown once; store it in .secrets/portal.env"}


@router.post("/members/{name}/rotate")
def rotate_member(name: str, actor: dict = Depends(admin_actor), conn: sqlite3.Connection = Depends(get_db)):
    if not conn.execute("SELECT 1 FROM members WHERE name = ?", (name,)).fetchone():
        raise HTTPException(status_code=404, detail=f"member {name} not found")
    token = new_token()
    conn.execute("UPDATE members SET token_hash = ? WHERE name = ?", (hash_token(token), name))
    return {"name": name, "token": token, "note": "shown once"}


@router.delete("/members/{name}")
def delete_member(name: str, actor: dict = Depends(admin_actor), conn: sqlite3.Connection = Depends(get_db)):
    if name == actor["name"]:
        raise HTTPException(status_code=422, detail="cannot delete yourself")
    cur = conn.execute("DELETE FROM members WHERE name = ?", (name,))
    if not cur.rowcount:
        raise HTTPException(status_code=404, detail=f"member {name} not found")
    return {"deleted": name}
