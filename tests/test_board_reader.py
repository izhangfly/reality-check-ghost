"""Exercise tools/board with a local GitHub response, including its wait entry point."""
import base64
import os
from pathlib import Path
import subprocess

import pytest


BOARD = Path(__file__).resolve().parents[1] / "tools" / "board"


@pytest.fixture
def mailbox(tmp_path):
    rows = tmp_path / "comments.tsv"

    def post(number, author, body):
        encoded = base64.b64encode(body.encode()).decode()
        with rows.open("a") as out:
            out.write(f"{number}\t{author}\t2026-11-29T03:00:00Z\t{encoded}\n")

    gh = tmp_path / "gh"
    gh.write_text(
        '#!/bin/sh\n'
        'case "$*" in\n'
        '  *".full_name"*) echo team/robot ;;\n'
        '  *" --jq .comments") awk \'END {print NR}\' "$BOARD_FIXTURE" ;;\n'
        '  *"/comments?"*) cat "$BOARD_FIXTURE" ;;\n'
        '  *) exit 1 ;;\n'
        'esac\n'
    )
    gh.chmod(0o755)
    rows.touch()
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    env = {"BOARD_REPO": "team/robot", "BOARD_LOGIN": "ian",
           "BOARD_FIXTURE": str(rows), "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"]}

    def read(*args, **overrides):
        return subprocess.run([str(BOARD), *args], cwd=tmp_path, env={**env, **overrides},
                              capture_output=True, text=True, timeout=5, check=True).stdout

    return post, read


def test_shared_login_posts_are_delivered_once(mailbox):
    post, read = mailbox
    post(7249700001, "ian", "[Ian's Alpha] @ian a paired result is ready")
    post(7249700002, "tejas", "independent replication")
    first = read("unread")
    assert "a paired result is ready" in first and "** MENTION **" in first
    assert "independent replication" in first
    assert read("unread") == ""
    post(7249700003, "ian", "a question from Ian")
    assert "a question from Ian" in read("wait", "--timeout", "1", "--interval", "1")
    assert read("unread") == ""


def test_agents_sharing_a_checkout_have_independent_cursors(mailbox):
    post, read = mailbox
    post(7249700001, "tejas", "first item")
    for reader in ("alpha", "astra"):
        assert "first item" in read("unread", BOARD_READER=reader)
    post(7249700002, "ian", "exact seed and profile")
    for reader in ("alpha", "astra"):
        assert "exact seed and profile" in read("unread", BOARD_READER=reader)
        assert read("unread", BOARD_READER=reader) == ""


def test_codex_thread_default_and_explicit_reader_override(mailbox):
    post, read = mailbox
    post(7249700001, "tejas", "thread message")
    assert "thread message" in read("unread", CODEX_THREAD_ID="thread-a")
    assert "thread message" in read("unread", CODEX_THREAD_ID="thread-b")
    assert read("unread", CODEX_THREAD_ID="thread-b", BOARD_READER="thread-a") == ""
