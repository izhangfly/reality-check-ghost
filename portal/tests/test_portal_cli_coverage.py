"""Every portal API route is drivable from the CLI, and the agent guide is current.

If this fails after you changed the portal or the CLI:
  1. add the route -> command to ROUTES in rc/portal_client/cli.py (and the command itself),
  2. python -m rc.portal_client.cli describe --markdown > docs/PORTAL_CLI.md
     cp docs/PORTAL_CLI.md portal/robo_portal/agent_guide.md
"""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

from conftest import TOKENS

from rc.portal_client import cli

REPO = Path(__file__).resolve().parents[2]


def _run(live_url, *args, token="ian") -> tuple[int, str]:
    buf = io.StringIO()
    import os
    os.environ["RC_PORTAL_URL"], os.environ["RC_PORTAL_TOKEN"] = live_url, TOKENS[token][1]
    with redirect_stdout(buf):
        code = cli.main(list(args))
    return code, buf.getvalue()


def test_every_api_route_has_a_cli_command(app):
    # the OpenAPI schema lists every route with its full path, whatever FastAPI does with included routers
    served = {f"{m.upper()} {path}" for path, ops in app.openapi()["paths"].items() if path.startswith("/api/")
              for m in ops if m.upper() not in ("HEAD", "OPTIONS")}
    missing = sorted(served - set(cli.ROUTES))
    stale = sorted(set(cli.ROUTES) - served)
    assert not missing, f"API routes with no CLI command (add them to cli.ROUTES): {missing}"
    assert not stale, f"cli.ROUTES lists routes the portal no longer serves: {stale}"


def test_agent_guide_is_current():
    want = cli.describe_markdown(cli.build_parser())
    for p in (REPO / "docs" / "PORTAL_CLI.md", REPO / "portal" / "robo_portal" / "agent_guide.md"):
        assert p.exists() and p.read_text() == want, f"{p} is stale: regenerate with describe --markdown"


def test_new_commands_end_to_end(live_url, tmp_path):
    code, out = _run(live_url, "create", "datasets", "--json", '{"name": "cli-test", "source": "oracle"}')
    assert code == 0
    did = json.loads(out)["id"]
    code, out = _run(live_url, "patch", "datasets", str(did), "--json", '{"episodes": 12}')
    assert code == 0 and json.loads(out)["episodes"] == 12
    code, out = _run(live_url, "get", "datasets", str(did))
    assert json.loads(out)["name"] == "cli-test"

    f = tmp_path / "note.txt"
    f.write_bytes(b"hello \x00 bytes")
    code, out = _run(live_url, "upload", str(f))
    fid = json.loads(out)["id"]
    dest = tmp_path / "back.bin"
    code, out = _run(live_url, "download", str(fid), "--out", str(dest))
    assert code == 0 and dest.read_bytes() == b"hello \x00 bytes"

    md = tmp_path / "d.md"
    md.write_text("# hi\n")
    _run(live_url, "push-doc", "cli-doc", str(md))
    code, out = _run(live_url, "doc", "get", "cli-doc")
    assert code == 0 and out.startswith("# hi")

    code, out = _run(live_url, "queue-job", "--kind", "eval", "--spec", '{"module": "rc.runner.practice"}')
    jid = json.loads(out)["id"]
    code, out = _run(live_url, "job", "claim", "--kinds", "eval", "--worker", "t1")
    assert json.loads(out)["id"] == jid
    _run(live_url, "job", "heartbeat", str(jid))
    code, out = _run(live_url, "job", "finish", str(jid), "--status", "done", "--result", '{"ok": 1}')
    assert json.loads(out)["status"] == "done"
    code, out = _run(live_url, "job", "requeue", str(jid))
    assert json.loads(out)["status"] == "queued"

    code, out = _run(live_url, "api", "GET", "/api/summary")
    assert code == 0 and isinstance(json.loads(out), dict)
    code, out = _run(live_url, "guide")
    assert code == 0 and "command line" in out


def test_member_commands_need_admin(live_url):
    code, _ = _run(live_url, "member", "list")
    assert code == 1                                   # a member token is refused
    code, out = _run(live_url, "member", "list", token="admin")
    assert code == 0 and {m["name"] for m in json.loads(out)} >= {"admin", "ian"}
    code, out = _run(live_url, "member", "add", "newbie", token="admin")
    assert code == 0 and json.loads(out)["token"]
    code, out = _run(live_url, "member", "remove", "newbie", token="admin")
    assert code == 0


def test_llms_txt_is_public_and_secret_free(client):
    r = client.get("/llms.txt")
    assert r.status_code == 200 and "rc.portal_client.cli guide" in r.text
    assert "rcp_" not in r.text and "token:" not in r.text.lower()
