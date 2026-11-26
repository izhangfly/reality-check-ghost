"""App factory. Run: uvicorn robo_portal.main:app --host 127.0.0.1 --port 8970 --workers 1 --proxy-headers"""
from __future__ import annotations

import secrets
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .api import router as api_router
from .auth import LoginLimiter
from .config import Settings, load_settings
from .db import connect, get_setting, init_db, set_setting
from .deps import LoginRequired
from .pages import page, router as pages_router

CSP = ("default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; "
       "script-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self'; "
       "frame-ancestors 'none'")


class HeadAsGet:
    """Answer HEAD for every GET route (curl -I, uptime checks): run GET, drop the body."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "HEAD":
            return await self.app(scope, receive, send)

        async def send_no_body(msg):
            if msg["type"] == "http.response.body":
                if msg.get("more_body"):
                    return
                msg = {"type": "http.response.body", "body": b"", "more_body": False}
            await send(msg)

        await self.app(dict(scope, method="GET"), receive, send_no_body)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    init_db(settings.db_path)
    Path(settings.files_dir).mkdir(parents=True, exist_ok=True)
    conn = connect(settings.db_path)
    try:
        if not get_setting(conn, "cookie_key"):
            set_setting(conn, "cookie_key", secrets.token_urlsafe(48))
        if not get_setting(conn, "session_gen"):
            set_setting(conn, "session_gen", "1")
    finally:
        conn.close()

    app = FastAPI(title="GHOST team portal", version=__version__, docs_url=None, redoc_url=None,
                  openapi_url="/api/openapi.json")
    app.state.settings = settings
    app.state.limiter = LoginLimiter(settings.login_max_failures, settings.login_window_s)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        resp = await call_next(request)
        resp.headers.setdefault("Content-Security-Policy", CSP)
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        path = request.url.path
        if path.startswith("/static/"):
            resp.headers.setdefault("Cache-Control", "public, max-age=86400")
        elif not path.startswith("/files/"):
            resp.headers.setdefault("Cache-Control", "no-store")
        return resp

    @app.exception_handler(LoginRequired)
    async def _login_required(request: Request, exc: LoginRequired):
        return RedirectResponse(f"/login?next={quote(exc.next_path, safe='/')}", status_code=303)

    def _wants_json(request: Request) -> bool:
        return request.url.path.startswith("/api/") or "application/json" in request.headers.get("accept", "")

    @app.exception_handler(HTTPException)
    async def _http_error(request: Request, exc: HTTPException):
        if _wants_json(request):
            return JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers)
        return page(request, "error.html", None, status_code=exc.status_code, code=exc.status_code, detail=exc.detail)

    from starlette.exceptions import HTTPException as StarletteHTTPException

    @app.exception_handler(StarletteHTTPException)
    async def _starlette_error(request: Request, exc: StarletteHTTPException):
        if _wants_json(request):
            return JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers)
        return page(request, "error.html", None, status_code=exc.status_code, code=exc.status_code, detail=exc.detail)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError):
        errs = [f"{'.'.join(str(x) for x in e.get('loc', []))}: {e.get('msg')}" for e in exc.errors()]
        if _wants_json(request):
            return JSONResponse({"detail": "; ".join(errs)}, status_code=422)
        return page(request, "error.html", None, status_code=422, code=422, detail="; ".join(errs))

    app.include_router(api_router)
    app.include_router(pages_router)
    app.mount("/static", StaticFiles(directory=str(Path(__file__).parent / "static")), name="static")
    app.add_middleware(HeadAsGet)
    return app


def __getattr__(name: str):
    # `uvicorn robo_portal.main:app` builds the app lazily so importing this module in tests has no side effects
    if name == "app":
        global app
        app = create_app()
        return app
    raise AttributeError(name)
