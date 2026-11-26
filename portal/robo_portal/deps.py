"""Request dependencies: DB connection, API actor (bearer token or session), page session, origin checks."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Iterator
from urllib.parse import urlparse

from fastapi import Depends, HTTPException, Request

from .auth import COOKIE_NAME, hash_token, read_session
from .db import connect, get_setting, now_iso


class LoginRequired(Exception):
    def __init__(self, next_path: str):
        self.next_path = next_path


def get_db(request: Request) -> Iterator[sqlite3.Connection]:
    conn = connect(request.app.state.settings.db_path)
    try:
        yield conn
    finally:
        conn.close()


def client_ip(request: Request) -> str:
    return request.client.host if request.client else "?"


def same_origin(request: Request) -> bool:
    """Unsafe requests made with the session cookie must come from our own pages."""
    host = request.headers.get("host", "")
    for h in ("origin", "referer"):
        v = request.headers.get(h)
        if v:
            return urlparse(v).netloc == host
    return True        # non-browser client (no Origin/Referer); the cookie is SameSite=Lax anyway


def bearer_member(request: Request, conn: sqlite3.Connection) -> dict | None:
    h = request.headers.get("authorization", "")
    if not h.lower().startswith("bearer "):
        return None
    row = conn.execute("SELECT id, name, role, last_seen FROM members WHERE token_hash = ?",
                       (hash_token(h[7:]),)).fetchone()
    if not row:
        raise HTTPException(status_code=401, detail="invalid token", headers={"WWW-Authenticate": "Bearer"})
    m = dict(row)
    try:
        stale = not m["last_seen"] or datetime.fromisoformat(m["last_seen"].replace("Z", "+00:00")) < \
            datetime.now(timezone.utc) - timedelta(seconds=60)
    except ValueError:
        stale = True
    if stale:
        conn.execute("UPDATE members SET last_seen = ? WHERE id = ?", (now_iso(), m["id"]))
    return m


def session_of(request: Request, conn: sqlite3.Connection) -> dict | None:
    key = get_setting(conn, "cookie_key")
    if not key:
        return None
    s = request.app.state.settings
    return read_session(request.cookies.get(COOKIE_NAME), key, s.session_days * 86400,
                        get_setting(conn, "session_gen", "1"))


def web_actor(sess: dict) -> dict:
    who = (sess.get("n") or "").strip()
    return {"id": None, "name": f"web:{who}" if who else "web", "role": "member", "web": True}


def api_actor(request: Request, conn: sqlite3.Connection = Depends(get_db)) -> dict:
    m = bearer_member(request, conn)
    if m:
        return m
    sess = session_of(request, conn)
    if sess:
        if request.method not in ("GET", "HEAD", "OPTIONS") and not same_origin(request):
            raise HTTPException(status_code=403, detail="cross-origin request refused")
        return web_actor(sess)
    raise HTTPException(status_code=401, detail="missing or invalid token", headers={"WWW-Authenticate": "Bearer"})


def admin_actor(actor: dict = Depends(api_actor)) -> dict:
    if actor.get("role") != "admin":
        raise HTTPException(status_code=403, detail="admin token required")
    return actor


def page_actor(request: Request, conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Pages: session cookie (humans) or bearer token (curl / agents)."""
    m = bearer_member(request, conn)
    if m:
        return m
    sess = session_of(request, conn)
    if sess:
        if request.method not in ("GET", "HEAD") and not same_origin(request):
            raise HTTPException(status_code=403, detail="cross-origin request refused")
        return web_actor(sess)
    nxt = request.url.path + (f"?{request.url.query}" if request.url.query else "")
    raise LoginRequired(nxt)
