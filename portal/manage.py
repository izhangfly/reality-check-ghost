#!/usr/bin/env python3
"""Admin commands for the portal. Run on the server as the service user, e.g.

    sudo -u roboportal /opt/robo-portal/venv/bin/python /opt/robo-portal/manage.py init --out FILE

init           create the DB, team passcode, admin token and member tokens; writes them (env format) to --out (0600)
set-passcode   read a new passcode from stdin, sign everybody out
add-member     NAME [--role admin]  -> prints the new token to --out or stdout
rotate         NAME                 -> new token for a member
seed-gates     insert G0..G5 if missing (never overwrites status)
members        list members (no tokens)
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from robo_portal.auth import hash_passcode, hash_token, new_passcode, new_token  # noqa: E402
from robo_portal.config import load_settings  # noqa: E402
from robo_portal.db import connect, get_setting, init_db, now_iso, seed_gates, set_setting  # noqa: E402

DEFAULT_MEMBERS = ("ian", "sim", "perception", "training")
PUBLIC_URL = "https://robo.ianzhyy.com"


def _write_secret(text: str, out: str | None) -> None:
    if not out or out == "-":
        sys.stdout.write(text)
        return
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.chmod(p, 0o600)
    print(f"wrote {p} (0600)", file=sys.stderr)


def cmd_init(a) -> int:
    s = load_settings()
    init_db(s.db_path)
    conn = connect(s.db_path)
    if get_setting(conn, "passcode_hash") and not a.force:
        print("already initialised (use --force to regenerate ALL secrets)", file=sys.stderr)
        return 1
    passcode = new_passcode()
    admin = new_token()
    members = {m: new_token() for m in a.members.split(",") if m}
    conn.execute("BEGIN IMMEDIATE")
    set_setting(conn, "passcode_hash", hash_passcode(passcode))
    set_setting(conn, "session_gen", str(int(get_setting(conn, "session_gen", "0") or 0) + 1))
    conn.execute("DELETE FROM members")
    conn.execute("INSERT INTO members(name, role, token_hash, created_at) VALUES(?,?,?,?)",
                 ("admin", "admin", hash_token(admin), now_iso()))
    for name, tok in members.items():
        conn.execute("INSERT INTO members(name, role, token_hash, created_at) VALUES(?,?,?,?)",
                     (name, "member", hash_token(tok), now_iso()))
    conn.execute("COMMIT")
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [f"# GHOST portal secrets, generated {stamp}. Private: mode 0600, never commit, never print.",
             f"RC_PORTAL_URL={PUBLIC_URL}",
             f"ROBO_TEAM_PASSCODE={passcode}",
             f"ROBO_ADMIN_TOKEN={admin}"]
    lines += [f"ROBO_TOKEN_{n.upper().replace('-', '_')}={t}" for n, t in members.items()]
    first = next(iter(members), None)
    if first:
        lines += [f"# identity the client uses on this machine (give each teammate their own ROBO_TOKEN_<NAME>)",
                  f"RC_PORTAL_TOKEN={members[first]}"]
    _write_secret("\n".join(lines) + "\n", a.out)
    print(f"initialised: passcode + admin + {len(members)} member tokens ({', '.join(members)})", file=sys.stderr)
    return 0


def cmd_set_passcode(a) -> int:
    s = load_settings()
    new = sys.stdin.readline().strip()
    if len(new) < 8:
        print("passcode must be at least 8 characters", file=sys.stderr)
        return 1
    conn = connect(s.db_path)
    set_setting(conn, "passcode_hash", hash_passcode(new))
    set_setting(conn, "session_gen", str(int(get_setting(conn, "session_gen", "1")) + 1))
    print("passcode changed; all sessions signed out", file=sys.stderr)
    return 0


def cmd_add_member(a) -> int:
    s = load_settings()
    conn = connect(s.db_path)
    tok = new_token()
    conn.execute("INSERT INTO members(name, role, token_hash, created_at) VALUES(?,?,?,?)",
                 (a.name, a.role, hash_token(tok), now_iso()))
    _write_secret(f"ROBO_TOKEN_{a.name.upper().replace('-', '_')}={tok}\n", a.out)
    return 0


def cmd_rotate(a) -> int:
    s = load_settings()
    conn = connect(s.db_path)
    tok = new_token()
    cur = conn.execute("UPDATE members SET token_hash = ? WHERE name = ?", (hash_token(tok), a.name))
    if not cur.rowcount:
        print(f"no member {a.name}", file=sys.stderr)
        return 1
    _write_secret(f"ROBO_TOKEN_{a.name.upper().replace('-', '_')}={tok}\n", a.out)
    return 0


def cmd_seed_gates(a) -> int:
    s = load_settings()
    init_db(s.db_path)
    conn = connect(s.db_path)
    seed_gates(conn)
    for r in conn.execute("SELECT id, due_at, status FROM gates ORDER BY sort"):
        print(r["id"], r["due_at"], r["status"])
    return 0


def cmd_members(a) -> int:
    conn = connect(load_settings().db_path)
    for r in conn.execute("SELECT name, role, created_at, last_seen FROM members ORDER BY id"):
        print(f"{r['name']:<12} {r['role']:<7} created {r['created_at']}  last seen {r['last_seen'] or '-'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init")
    p.add_argument("--out", help="write the secrets env file here (0600); default stdout")
    p.add_argument("--members", default=",".join(DEFAULT_MEMBERS))
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_init)
    sub.add_parser("set-passcode").set_defaults(fn=cmd_set_passcode)
    p = sub.add_parser("add-member")
    p.add_argument("name")
    p.add_argument("--role", default="member", choices=("member", "admin"))
    p.add_argument("--out")
    p.set_defaults(fn=cmd_add_member)
    p = sub.add_parser("rotate")
    p.add_argument("name")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_rotate)
    sub.add_parser("seed-gates").set_defaults(fn=cmd_seed_gates)
    sub.add_parser("members").set_defaults(fn=cmd_members)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
