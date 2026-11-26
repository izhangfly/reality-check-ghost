"""Team passcode (PBKDF2), signed session cookies, hashed API tokens, login rate limiting."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from collections import defaultdict, deque

PBKDF2_ITERATIONS = 310_000
PASSCODE_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"   # no 0/o/1/l/i
COOKIE_NAME = "robo_session"


# ----------------------------------------------------------------------------- passcode
def new_passcode() -> str:
    groups = ["".join(secrets.choice(PASSCODE_ALPHABET) for _ in range(4)) for _ in range(3)]
    return "-".join(groups)                       # e.g. "k7vm-q2xa-p9tr", about 59 bits


def hash_passcode(passcode: str, iterations: int = PBKDF2_ITERATIONS) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", passcode.strip().encode(), salt, iterations)
    return f"pbkdf2_sha256${iterations}${_b64e(salt)}${_b64e(dk)}"


def verify_passcode(passcode: str, stored: str | None) -> bool:
    if not stored:
        return False
    try:
        algo, iters, salt, dk = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        got = hashlib.pbkdf2_hmac("sha256", passcode.strip().encode(), _b64d(salt), int(iters))
        return hmac.compare_digest(got, _b64d(dk))
    except (ValueError, TypeError):
        return False


# ----------------------------------------------------------------------------- API tokens
def new_token() -> str:
    return "rcp_" + secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    # tokens carry 256 random bits, so a plain SHA-256 is enough (and keeps lookups O(1))
    return hashlib.sha256(token.strip().encode()).hexdigest()


# ----------------------------------------------------------------------------- session cookie
def sign_session(payload: dict, key: str) -> str:
    body = _b64e(json.dumps(payload, separators=(",", ":")).encode())
    mac = hmac.new(key.encode(), body.encode(), hashlib.sha256).digest()
    return f"{body}.{_b64e(mac)}"


def read_session(cookie: str | None, key: str, max_age_s: int, generation: str) -> dict | None:
    if not cookie or "." not in cookie:
        return None
    body, mac = cookie.rsplit(".", 1)
    want = hmac.new(key.encode(), body.encode(), hashlib.sha256).digest()
    try:
        if not hmac.compare_digest(want, _b64d(mac)):
            return None
        payload = json.loads(_b64d(body))
    except (ValueError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    if str(payload.get("g")) != str(generation):           # passcode changed -> everyone signed out
        return None
    if time.time() - float(payload.get("t", 0)) > max_age_s:
        return None
    return payload


# ----------------------------------------------------------------------------- rate limiting
class LoginLimiter:
    """Failed logins per client IP in a sliding window (in memory: the service runs one worker)."""

    def __init__(self, max_failures: int, window_s: int):
        self.max_failures = max_failures
        self.window_s = window_s
        self._fails: dict[str, deque] = defaultdict(deque)

    def _trim(self, ip: str, now: float) -> deque:
        q = self._fails[ip]
        while q and now - q[0] > self.window_s:
            q.popleft()
        return q

    def blocked(self, ip: str) -> bool:
        return len(self._trim(ip, time.time())) >= self.max_failures

    def fail(self, ip: str) -> None:
        self._trim(ip, time.time()).append(time.time())
        if len(self._fails) > 10_000:                      # bound memory under a spray
            for k in list(self._fails)[:5_000]:
                self._fails.pop(k, None)

    def reset(self, ip: str) -> None:
        self._fails.pop(ip, None)


def _b64e(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def _b64d(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))
