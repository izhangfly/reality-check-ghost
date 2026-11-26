"""Server-rendered pages (session cookie auth)."""
from __future__ import annotations

import json
import re
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from . import __version__, charts
from .analytics import best_by_suite, eval_matrix, flywheel, latest_forecasts, queue_counts
from .api import FILE_TYPES, file_meta, remove_file, store_upload
from .auth import COOKIE_NAME, sign_session, verify_passcode
from .db import dumps, get_setting, now_iso
from .deps import client_ip, get_db, page_actor, same_origin
from .jobspec import JOB_TEMPLATES
from .md import render as render_md
from .resources import GATE_STATUS, JOB_KINDS, SUITES, row_out

router = APIRouter()
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))

BUILD_START = datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc)   # Sat 12:00 London (GMT)
BUILD_END = datetime(2026, 11, 29, 12, 30, tzinfo=timezone.utc)    # Sun 12:30

try:
    from zoneinfo import ZoneInfo
    LONDON = ZoneInfo("Europe/London")
except Exception:  # pragma: no cover - no tz database
    LONDON = timezone.utc


# ----------------------------------------------------------------------------- template helpers
def _dt(v) -> datetime | None:
    if not v:
        return None
    try:
        d = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def fmt_time(v, with_date: bool = False) -> str:
    d = _dt(v)
    if not d:
        return "–"
    d = d.astimezone(LONDON)
    if with_date:
        return f"{d:%a} {d.day} {d:%b %H:%M}"
    return f"{d:%a %H:%M}"


def ago(v) -> str:
    d = _dt(v)
    if not d:
        return "–"
    s = (datetime.now(timezone.utc) - d).total_seconds()
    future = s < 0
    s = abs(s)
    if s < 60:
        txt = f"{int(s)} s"
    elif s < 3600:
        txt = f"{int(s // 60)} min"
    elif s < 86400:
        txt = f"{s / 3600:.1f} h"
    else:
        txt = f"{s / 86400:.1f} d"
    return f"in {txt}" if future else f"{txt} ago"


def duration(a, b=None) -> str:
    da, db = _dt(a), _dt(b) or datetime.now(timezone.utc)
    if not da:
        return "–"
    s = max(0, (db - da).total_seconds())
    if s < 3600:
        return f"{int(s // 60)}m{int(s % 60):02d}s"
    return f"{int(s // 3600)}h{int(s % 3600 // 60):02d}m"


def pretty_json(v) -> str:
    if v is None or v == "":
        return ""
    return json.dumps(v, indent=2, ensure_ascii=False, sort_keys=False)


def short_json(v, n: int = 80) -> str:
    if v is None or v == "" or v == {} or v == []:
        return ""
    if isinstance(v, dict):
        s = ", ".join(f"{k}={_fmt_scalar(x)}" for k, x in v.items())
    elif isinstance(v, list):
        s = ", ".join(_fmt_scalar(x) for x in v)
    else:
        s = str(v)
    return s if len(s) <= n else s[: n - 1] + "…"


def _fmt_scalar(x) -> str:
    if isinstance(x, float):
        return f"{x:.3g}"
    if isinstance(x, (dict, list)):
        return json.dumps(x, separators=(",", ":"))[:40]
    return str(x)


def human_bytes(n) -> str:
    n = float(n or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


templates.env.filters.update(t=fmt_time, ago=ago, pct=charts.pct, pj=pretty_json, sj=short_json, hb=human_bytes)
templates.env.globals.update(version=__version__, dur=duration, seq_color=charts.seq_color)


def page(request: Request, tpl: str, actor: dict | None, **ctx) -> HTMLResponse:
    status = ctx.pop("status_code", 200)
    ctx.update(request=request, actor=actor, nav=request.url.path)
    return templates.TemplateResponse(request, tpl, ctx, status_code=status)


def _redirect(url: str) -> RedirectResponse:
    return RedirectResponse(url, status_code=303)


def _check_form_origin(request: Request) -> None:
    if not same_origin(request):
        raise HTTPException(status_code=403, detail="cross-origin form refused")


def _safe_next(nxt: str | None) -> str:
    if not nxt or not nxt.startswith("/") or nxt.startswith("//") or "\\" in nxt:
        return "/"
    return nxt


# ----------------------------------------------------------------------------- login / logout
LLMS_TXT = """# GHOST team portal

> Private team portal for a robotics hackathon: datasets, training runs, evaluations, a job queue, team docs.

Coding agents: everything here is drivable from the command line. In the team repo run
`python -m rc.portal_client.cli guide` (or read docs/PORTAL_CLI.md, linked from AGENTS.md).
With a member token, GET /api/guide returns the same guide. Ask your human for a token; never print it.
"""


@router.get("/llms.txt", response_class=PlainTextResponse)
def llms_txt():
    """Public pointer for agents (no data, no secrets)."""
    return PlainTextResponse(LLMS_TXT, media_type="text/plain; charset=utf-8")


@router.get("/login", response_class=HTMLResponse)
def login_form(request: Request, next: str = "/"):
    return page(request, "login.html", None, next=_safe_next(next), error=None)


@router.post("/login", response_class=HTMLResponse)
def login(request: Request, passcode: str = Form(""), name: str = Form(""), next: str = Form("/"),
          conn: sqlite3.Connection = Depends(get_db)):
    _check_form_origin(request)
    limiter = request.app.state.limiter
    ip = client_ip(request)
    nxt = _safe_next(next)
    if limiter.blocked(ip):
        return page(request, "login.html", None, next=nxt, status_code=429,
                    error="Too many failed attempts from your address. Try again in 15 minutes.")
    if not verify_passcode(passcode, get_setting(conn, "passcode_hash")):
        limiter.fail(ip)
        time.sleep(0.4)
        return page(request, "login.html", None, next=nxt, status_code=401, error="Wrong passcode.")
    limiter.reset(ip)
    who = re.sub(r"[^\w .-]", "", name or "", flags=re.UNICODE).strip()[:40]
    cookie = sign_session({"t": int(time.time()), "g": get_setting(conn, "session_gen", "1"), "n": who},
                          get_setting(conn, "cookie_key"))
    resp = _redirect(nxt)
    days = request.app.state.settings.session_days
    resp.set_cookie(COOKIE_NAME, cookie, max_age=days * 86400, httponly=True, samesite="lax",
                    secure=request.url.scheme == "https", path="/")
    return resp


@router.post("/logout")
def logout(request: Request):
    _check_form_origin(request)
    resp = _redirect("/login")
    resp.delete_cookie(COOKIE_NAME, path="/")
    return resp


# ----------------------------------------------------------------------------- dashboard
def _gates(conn) -> list[dict]:
    return [dict(r) for r in conn.execute("SELECT * FROM gates ORDER BY sort, id")]


@router.get("/", response_class=HTMLResponse)
def dashboard(request: Request, actor: dict = Depends(page_actor), conn: sqlite3.Connection = Depends(get_db)):
    now = datetime.now(timezone.utc)
    gates = _gates(conn)
    dues = [d for d in (_dt(g["due_at"]) for g in gates) if d]
    start = min([BUILD_START, *dues]) if dues else BUILD_START
    end = max([BUILD_END, *dues]) if dues else BUILD_END
    gpos, now_pos = charts.gate_positions(gates, now, start, end)
    nxt = next((g for g in gates if g["status"] not in ("passed", "missed") and (_dt(g["due_at"]) or now) >= now), None)
    fc = latest_forecasts(conn)
    fw = flywheel(conn)
    runs = [row_out(r) for r in conn.execute("SELECT * FROM runs ORDER BY id DESC LIMIT 8")]
    active = [row_out(r) for r in conn.execute(
        "SELECT * FROM jobs WHERE status IN ('claimed','running') ORDER BY id DESC LIMIT 10")]
    ticks = []
    t = start.replace(minute=0)
    while t <= end:
        if t.hour % 3 == 0 and t >= start:
            ticks.append({"pos": round(100 * (t - start).total_seconds() / (end - start).total_seconds(), 2),
                          "label": fmt_time(t.isoformat())})
        t += timedelta(hours=1)
    return page(request, "dashboard.html", actor, gates=gpos, now_pos=now_pos, ticks=ticks, next_gate=nxt,
                best=best_by_suite(conn), best_fc=next((r for r in fc if r.get("best")), None),
                fw=fw, fw_chart=charts.line_chart(fw["points"], empty="No flywheel rounds yet"),
                runs=runs, queue=queue_counts(conn), active=active,
                now_label=fmt_time(now.isoformat()))


# ----------------------------------------------------------------------------- gates
@router.get("/gates", response_class=HTMLResponse)
def gates_page(request: Request, actor: dict = Depends(page_actor), conn: sqlite3.Connection = Depends(get_db)):
    return page(request, "gates.html", actor, gates=_gates(conn), statuses=GATE_STATUS)


@router.post("/gates/{gid}")
def gate_update(gid: str, request: Request, status: str = Form(...), evidence: str = Form(""), notes: str = Form(""),
                actor: dict = Depends(page_actor), conn: sqlite3.Connection = Depends(get_db)):
    _check_form_origin(request)
    if status not in GATE_STATUS:
        raise HTTPException(status_code=422, detail="bad status")
    if not conn.execute("SELECT 1 FROM gates WHERE id = ?", (gid,)).fetchone():
        raise HTTPException(status_code=404, detail="gate not found")
    conn.execute("UPDATE gates SET status=?, evidence=?, notes=?, updated_by=?, updated_at=? WHERE id=?",
                 (status, evidence.strip()[:2000] or None, notes.strip()[:5000] or None, actor["name"], now_iso(), gid))
    return _redirect("/gates")


# ----------------------------------------------------------------------------- runs / datasets
@router.get("/runs", response_class=HTMLResponse)
def runs_page(request: Request, actor: dict = Depends(page_actor), conn: sqlite3.Connection = Depends(get_db)):
    runs = [row_out(r) for r in conn.execute("SELECT * FROM runs ORDER BY id DESC LIMIT 500")]
    return page(request, "runs.html", actor, runs=runs)


@router.get("/runs/{rid}", response_class=HTMLResponse)
def run_page(rid: int, request: Request, actor: dict = Depends(page_actor), conn: sqlite3.Connection = Depends(get_db)):
    r = conn.execute("SELECT * FROM runs WHERE id = ?", (rid,)).fetchone()
    if not r:
        raise HTTPException(status_code=404, detail=f"run {rid} not found")
    run = row_out(r)
    keys = [f"run:{rid}"] + ([run["checkpoint_uri"]] if run["checkpoint_uri"] else [])
    evals = [row_out(e) for e in conn.execute(
        f"SELECT * FROM evals WHERE run_id = ? OR checkpoint IN ({','.join('?' * len(keys))}) ORDER BY suite, task_id, id",
        (rid, *keys))]
    files = [file_meta(f) for f in conn.execute("SELECT * FROM files WHERE link = ? ORDER BY id DESC", (f"run:{rid}",))]
    ds_ids = run["dataset_ids"] if isinstance(run["dataset_ids"], list) else []
    ds = [row_out(d) for d in conn.execute(
        f"SELECT * FROM datasets WHERE id IN ({','.join('?' * len(ds_ids))})", ds_ids)] if ds_ids else []
    return page(request, "run.html", actor, run=run, evals=evals, files=files, datasets=ds)


@router.get("/datasets", response_class=HTMLResponse)
def datasets_page(request: Request, actor: dict = Depends(page_actor), conn: sqlite3.Connection = Depends(get_db)):
    rows = [row_out(r) for r in conn.execute("SELECT * FROM datasets ORDER BY id DESC LIMIT 500")]
    tot = conn.execute("SELECT COALESCE(SUM(episodes),0) AS e, COALESCE(SUM(frames),0) AS f FROM datasets").fetchone()
    return page(request, "datasets.html", actor, datasets=rows, total_episodes=tot["e"], total_frames=tot["f"])


# ----------------------------------------------------------------------------- evals
@router.get("/evals", response_class=HTMLResponse)
def evals_page(request: Request, suite: str = "", actor: dict = Depends(page_actor),
               conn: sqlite3.Connection = Depends(get_db)):
    present = [r["suite"] for r in conn.execute("SELECT suite, COUNT(*) FROM evals GROUP BY suite")]
    if suite not in SUITES:
        suite = "clean" if "clean" in present or not present else present[0]
    m = eval_matrix(conn, suite)
    rows = [row_out(r) for r in conn.execute("SELECT * FROM evals WHERE suite = ? ORDER BY id DESC LIMIT 300", (suite,))]
    return page(request, "evals.html", actor, m=m, suite=suite, suites=SUITES, present=present, rows=rows)


# ----------------------------------------------------------------------------- flywheel / forecast
@router.get("/flywheel", response_class=HTMLResponse)
def flywheel_page(request: Request, series: str = "", actor: dict = Depends(page_actor),
                  conn: sqlite3.Connection = Depends(get_db)):
    fw = flywheel(conn, series or None)
    return page(request, "flywheel.html", actor, fw=fw,
                chart=charts.line_chart(fw["points"], empty="No flywheel rounds yet"))


@router.get("/forecast", response_class=HTMLResponse)
def forecast_page(request: Request, actor: dict = Depends(page_actor), conn: sqlite3.Connection = Depends(get_db)):
    rows = latest_forecasts(conn)
    history = [row_out(r) for r in conn.execute("SELECT * FROM forecasts ORDER BY id DESC LIMIT 200")]
    return page(request, "forecast.html", actor, rows=rows, chart=charts.forecast_chart(rows[:20]), legend=charts.FORECAST_LEGEND,
                history=history)


# ----------------------------------------------------------------------------- jobs
@router.get("/jobs", response_class=HTMLResponse)
def jobs_page(request: Request, template: str = "train-smolvla", actor: dict = Depends(page_actor),
              conn: sqlite3.Connection = Depends(get_db)):
    jobs = [row_out(r) for r in conn.execute(
        "SELECT * FROM jobs ORDER BY CASE status WHEN 'running' THEN 0 WHEN 'claimed' THEN 1 WHEN 'queued' THEN 2 "
        "ELSE 3 END, priority DESC, id DESC LIMIT 300")]
    tpl = JOB_TEMPLATES.get(template) or next(iter(JOB_TEMPLATES.values()))
    return page(request, "jobs.html", actor, jobs=jobs, queue=queue_counts(conn), templates_=JOB_TEMPLATES,
                tpl_name=template if template in JOB_TEMPLATES else next(iter(JOB_TEMPLATES)),
                tpl_spec=json.dumps(tpl["spec"], indent=2), kinds=JOB_KINDS,
                templates_json=json.dumps({k: {"kind": v["kind"], "spec": v["spec"]} for k, v in JOB_TEMPLATES.items()}),
                stale_s=request.app.state.settings.job_stale_s)


@router.post("/jobs/new")
def job_create(request: Request, kind: str = Form(...), spec: str = Form(""), template: str = Form(""),
               priority: int = Form(0), notes: str = Form(""), actor: dict = Depends(page_actor),
               conn: sqlite3.Connection = Depends(get_db)):
    _check_form_origin(request)
    if kind not in JOB_KINDS:
        raise HTTPException(status_code=422, detail="bad kind")
    if spec.strip():
        try:
            spec_v = json.loads(spec)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=f"spec is not valid JSON: {e}")
    else:
        spec_v = JOB_TEMPLATES.get(template, {}).get("spec", {})
    if template in JOB_TEMPLATES and isinstance(spec_v, dict):
        spec_v.setdefault("template", template)
    conn.execute("INSERT INTO jobs(kind, spec, priority, status, notes, created_by, created_at) VALUES(?,?,?,?,?,?,?)",
                 (kind, dumps(spec_v), int(priority), "queued", notes.strip()[:2000] or None, actor["name"], now_iso()))
    return _redirect("/jobs")


@router.get("/jobs/{jid}", response_class=HTMLResponse)
def job_page(jid: int, request: Request, actor: dict = Depends(page_actor), conn: sqlite3.Connection = Depends(get_db)):
    r = conn.execute("SELECT * FROM jobs WHERE id = ?", (jid,)).fetchone()
    if not r:
        raise HTTPException(status_code=404, detail=f"job {jid} not found")
    return page(request, "job.html", actor, job=row_out(r))


@router.post("/jobs/{jid}/cancel")
def job_cancel(jid: int, request: Request, back: str = Form("/jobs"), actor: dict = Depends(page_actor),
               conn: sqlite3.Connection = Depends(get_db)):
    _check_form_origin(request)
    conn.execute("UPDATE jobs SET status='cancelled', finished_at=? WHERE id=? AND status IN ('queued','claimed','running')",
                 (now_iso(), jid))
    return _redirect(_safe_next(back))


@router.post("/jobs/{jid}/requeue")
def job_requeue(jid: int, request: Request, actor: dict = Depends(page_actor), conn: sqlite3.Connection = Depends(get_db)):
    _check_form_origin(request)
    conn.execute("UPDATE jobs SET status='queued', claimed_by=NULL, worker=NULL, claimed_at=NULL, started_at=NULL, "
                 "finished_at=NULL, heartbeat_at=NULL, attempts=0 WHERE id=? AND status IN ('failed','cancelled','done')",
                 (jid,))
    return _redirect(f"/jobs/{jid}")


# ----------------------------------------------------------------------------- files
@router.get("/files", response_class=HTMLResponse)
def files_page(request: Request, actor: dict = Depends(page_actor), conn: sqlite3.Connection = Depends(get_db)):
    files = [file_meta(r) for r in conn.execute("SELECT * FROM files ORDER BY id DESC LIMIT 500")]
    used = conn.execute("SELECT COALESCE(SUM(size),0) FROM files").fetchone()[0]
    s = request.app.state.settings
    return page(request, "files.html", actor, files=files, used=used, cap=s.files_total_bytes,
                max_file=s.file_max_bytes, accept=",".join(sorted(FILE_TYPES)))


@router.post("/files/upload")
def files_upload(request: Request, file: UploadFile = File(...), caption: str = Form(""), link: str = Form(""),
                 actor: dict = Depends(page_actor), conn: sqlite3.Connection = Depends(get_db)):
    _check_form_origin(request)
    store_upload(conn, request.app.state.settings, file, caption, link, actor["name"])
    return _redirect("/files")


@router.post("/files/{fid}/delete")
def files_delete(fid: int, request: Request, actor: dict = Depends(page_actor), conn: sqlite3.Connection = Depends(get_db)):
    _check_form_origin(request)
    remove_file(conn, request.app.state.settings, fid)
    return _redirect("/files")


@router.get("/files/{fid}/{name}")
def file_download(fid: int, name: str, request: Request, actor: dict = Depends(page_actor),
                  conn: sqlite3.Connection = Depends(get_db)):
    r = conn.execute("SELECT * FROM files WHERE id = ?", (fid,)).fetchone()
    if not r:
        raise HTTPException(status_code=404, detail="file not found")
    p = Path(request.app.state.settings.files_dir) / r["stored"]
    if not p.exists():
        raise HTTPException(status_code=410, detail="file missing on disk")
    inline = r["mime"].split("/")[0] in ("image", "video", "text") or r["mime"] in ("application/json", "application/pdf")
    return FileResponse(p, media_type=r["mime"], filename=r["name"],
                        content_disposition_type="inline" if inline else "attachment",
                        headers={"Content-Security-Policy": "sandbox; default-src 'none'; img-src 'self'; media-src 'self'; style-src 'unsafe-inline'",
                                 "Cache-Control": "private, max-age=86400"})


# ----------------------------------------------------------------------------- static self-contained pages
PAGE_CSP = ("default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; font-src 'self' data:; "
            "style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; connect-src 'self'; "
            "object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'")


@router.get("/architecture-plan")
@router.get("/architecture-plan/")
def architecture_plan(request: Request, conn: sqlite3.Connection = Depends(get_db)):
    """docs/site/architecture-plan/index.html, copied to <pages_dir>/architecture-plan/ by deploy.sh.
    Team login unless ARCH_PLAN_PUBLIC=1."""
    s = request.app.state.settings
    if not s.arch_plan_public:
        page_actor(request, conn)              # raises LoginRequired -> /login?next=...
    p = Path(s.pages_dir) / "architecture-plan" / "index.html"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="architecture plan not deployed yet (portal/deploy.sh --page-only)")
    return FileResponse(p, media_type="text/html; charset=utf-8",
                        headers={"Content-Security-Policy": PAGE_CSP, "Cache-Control": "no-cache" if s.arch_plan_public else "private, no-cache"})


# ----------------------------------------------------------------------------- docs
@router.get("/plan")
def plan_shortcut():
    return _redirect("/docs/plan")


@router.get("/docs", response_class=HTMLResponse)
def docs_index(request: Request, actor: dict = Depends(page_actor), conn: sqlite3.Connection = Depends(get_db)):
    docs = [dict(r) for r in conn.execute(
        "SELECT name, title, version, updated_by, updated_at, LENGTH(markdown) AS size FROM docs ORDER BY name")]
    return page(request, "docs.html", actor, docs=docs)


@router.get("/docs/{name}", response_class=HTMLResponse)
def doc_page(name: str, request: Request, actor: dict = Depends(page_actor), conn: sqlite3.Connection = Depends(get_db)):
    r = conn.execute("SELECT * FROM docs WHERE name = ?", (name,)).fetchone()
    if not r:
        return page(request, "doc.html", actor, doc=None, name=name, html="", toc=[], status_code=404)
    html, toc = render_md(r["markdown"])
    return page(request, "doc.html", actor, doc=dict(r), name=name, html=html, toc=toc)


@router.get("/docs/{name}/raw")
def doc_raw(name: str, actor: dict = Depends(page_actor), conn: sqlite3.Connection = Depends(get_db)):
    r = conn.execute("SELECT markdown FROM docs WHERE name = ?", (name,)).fetchone()
    if not r:
        raise HTTPException(status_code=404, detail="doc not found")
    return PlainTextResponse(r["markdown"], media_type="text/markdown; charset=utf-8")

