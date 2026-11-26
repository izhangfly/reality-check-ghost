from conftest import PASSCODE, auth, make_settings
from fastapi.testclient import TestClient

from robo_portal.main import create_app


def test_health_needs_no_auth(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["ok"] is True


def test_head_requests(client):
    r = client.head("/login")
    assert r.status_code == 200 and r.content == b""
    assert client.head("/", follow_redirects=False).status_code == 303
    assert client.head("/api/health").status_code == 200


def test_login_page_and_redirect(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].startswith("/login?next=/")
    r = client.get("/login")
    assert r.status_code == 200 and "Team passcode" in r.text
    assert "default-src 'self'" in r.headers["content-security-policy"]


def test_wrong_then_right_passcode(client):
    r = client.post("/login", data={"passcode": "nope", "next": "/"}, follow_redirects=False)
    assert r.status_code == 401 and "Wrong passcode" in r.text
    r = client.post("/login", data={"passcode": PASSCODE, "next": "/runs"}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/runs"
    assert "robo_session" in r.cookies
    assert client.get("/").status_code == 200
    # open redirect refused
    r = client.post("/login", data={"passcode": PASSCODE, "next": "//evil.example"}, follow_redirects=False)
    assert r.headers["location"] == "/"


def test_login_rate_limit(client):
    for _ in range(8):
        assert client.post("/login", data={"passcode": "bad"}).status_code == 401
    r = client.post("/login", data={"passcode": PASSCODE})
    assert r.status_code == 429


def test_api_tokens(client):
    assert client.get("/api/runs").status_code == 401
    assert client.get("/api/runs", headers={"Authorization": "Bearer wrong"}).status_code == 401
    r = client.get("/api/whoami", headers=auth("ian"))
    assert r.json() == {"name": "ian", "role": "member"}
    assert client.get("/api/members", headers=auth("ian")).status_code == 403
    r = client.get("/api/members", headers=auth("admin"))
    assert r.status_code == 200 and {m["name"] for m in r.json()} == {"admin", "ian", "sim"}
    assert "token_hash" not in r.json()[0]


def test_admin_adds_member(client):
    r = client.post("/api/members", json={"name": "newbie"}, headers=auth("admin"))
    assert r.status_code == 201
    tok = r.json()["token"]
    assert client.get("/api/whoami", headers={"Authorization": f"Bearer {tok}"}).json()["name"] == "newbie"


def test_session_reads_api_but_cross_origin_writes_refused(web):
    assert web.get("/api/gates").status_code == 200
    r = web.post("/api/datasets", json={"name": "x"}, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    r = web.post("/gates/G0", data={"status": "passed"}, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403


def test_passcode_change_signs_out(web, settings):
    from robo_portal.db import connect, set_setting
    assert web.get("/", follow_redirects=False).status_code == 200
    set_setting(connect(settings.db_path), "session_gen", "99")
    assert web.get("/", follow_redirects=False).status_code == 303


def test_logout(web):
    r = web.post("/logout", follow_redirects=False)
    assert r.status_code == 303
    web.cookies.clear()
    assert web.get("/", follow_redirects=False).status_code == 303


def test_architecture_plan_login_and_public_flag(client, web, tmp_path):
    anon = TestClient(client.app)
    r = anon.get("/architecture-plan", follow_redirects=False)
    assert r.status_code == 303 and "/login" in r.headers["location"]
    r = web.get("/architecture-plan/")
    assert r.status_code == 200 and "Architecture plan" in r.text
    assert "'unsafe-inline'" in r.headers["content-security-policy"]
    assert web.get("/architecture-plan").status_code == 200
    # not reachable through /static either
    assert anon.get("/static/architecture-plan/index.html").status_code == 404
    pub = TestClient(create_app(make_settings(tmp_path / "pub", arch_plan_public=True)))
    assert pub.get("/architecture-plan").status_code == 200
    assert pub.get("/", follow_redirects=False).status_code == 303


def test_pages_render(web):
    for path in ("/", "/runs", "/datasets", "/evals", "/evals?suite=perturbed", "/flywheel", "/forecast", "/jobs",
                 "/jobs?template=eval-clean", "/files", "/docs", "/docs/plan", "/gates"):
        r = web.get(path)
        assert r.status_code in (200, 404), path
        assert "GHOST" in r.text
    assert web.get("/").status_code == 200
    assert "Architecture" in web.get("/").text
