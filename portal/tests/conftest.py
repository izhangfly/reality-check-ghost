import socket
import sys
import threading
import time
from pathlib import Path

import pytest

PORTAL = Path(__file__).resolve().parents[1]
REPO = PORTAL.parent
for p in (str(PORTAL), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from fastapi.testclient import TestClient  # noqa: E402

from robo_portal.auth import hash_passcode, hash_token  # noqa: E402
from robo_portal.config import Settings  # noqa: E402
from robo_portal.db import connect, init_db, now_iso, set_setting  # noqa: E402
from robo_portal.main import create_app  # noqa: E402

PASSCODE = "test-pass-code"
TOKENS = {"admin": ("admin", "rcp_admin_test_token"), "ian": ("member", "rcp_ian_test_token"),
          "sim": ("member", "rcp_sim_test_token")}


def make_settings(tmp: Path, **kw) -> Settings:
    pages = tmp / "pages" / "architecture-plan"
    pages.mkdir(parents=True, exist_ok=True)
    (pages / "index.html").write_text("<!doctype html><title>Arch</title><script>var x=1</script><h1>Architecture plan</h1>")
    s = Settings(db_path=tmp / "portal.db", files_dir=tmp / "files", pages_dir=tmp / "pages", **kw)
    init_db(s.db_path)
    conn = connect(s.db_path)
    set_setting(conn, "passcode_hash", hash_passcode(PASSCODE, iterations=1000))
    for name, (role, tok) in TOKENS.items():
        conn.execute("INSERT INTO members(name, role, token_hash, created_at) VALUES(?,?,?,?)",
                     (name, role, hash_token(tok), now_iso()))
    conn.close()
    return s


@pytest.fixture
def settings(tmp_path):
    return make_settings(tmp_path)


@pytest.fixture
def app(settings):
    return create_app(settings)


@pytest.fixture
def client(app):
    return TestClient(app)


def auth(name="ian"):
    return {"Authorization": f"Bearer {TOKENS[name][1]}"}


@pytest.fixture
def web(client):
    r = client.post("/login", data={"passcode": PASSCODE, "name": "Tester", "next": "/"}, follow_redirects=False)
    assert r.status_code == 303, r.text
    return client


@pytest.fixture
def live_url(app):
    """The app on a real local port (for the urllib-based PortalClient and the worker)."""
    import uvicorn
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    th.join(timeout=5)
