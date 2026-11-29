"""Build the judged submission tree and verify it with the organisers' loader.

    python submission/export.py [--name ghost] [--package ghost_rc|rc] [--no-verify]

Output: $RC_STORE/cache/submission/<name>/
    manifest.json   {"contract":"v0","schema_version":3,"entry_point":"<package>.policy.main:RCPolicy","port":8080}
    <package>/{__init__,common,perception,policy}   (no tests, no sim, no caches)
    README.md

Package name: the judged loader APPENDS the submission to sys.path (image packages win) and refuses
a top-level name that is in the image's reserved list (site-packages top-level names, exit 72). The
image's real list is only inside the image (/opt/rc/release.json), so by default the tree is exported
as `ghost_rc` (unlikely to collide) with every `rc.` import rewritten and AST-checked. `--package rc`
keeps the repo name.

Verification (unless --no-verify), all with `python -I` from a neutral cwd so only the exported tree
is importable:
 1. reserved list of THIS venv via the organisers' runtime/tools/rc_release.py `reserved`
    (lerobot, torch, transformers, mujoco ... the same top-level names the image reserves for those
    packages), saved next to the export; the package name is checked against it and the lock names
 2. `python -I -m rc_runtime --selfcheck --submission <dir> --reserved-modules <that file>`
    (RC_SCRATCH points at a temp dir: /scratch is not writable on a Mac)
 3. a real serve: `python -I -m rc_runtime --submission <dir>` with example hold weights, then
    /healthz, /readyz, two /act calls (byte-identical) checked with validate_action
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VENDOR_RUNTIME = Path(os.environ.get("RC_VENDOR_RUNTIME", "/Volumes/YES/rc/vendor/repos/rc-policy-image/runtime"))
INCLUDE = ("common", "perception", "policy")
SKIP_DIRS = {"__pycache__", "tests", "test", ".pytest_cache"}
SKIP_SUFFIX = {".pyc", ".pyo"}
ENTRY_ATTR = "policy.main:RCPolicy"

README = """# GHOST policy (Reality Check)

Judged submission built by `submission/export.py` from the team repo. Class-form entry point
`{entry}` (an `rc_sdk.Policy` subclass); the pinned image's `rc_runtime` serves the HTTP contract.

- Weights: the public Hugging Face snapshot linked in the dashboard, mounted read-only at `/weights`.
  `/weights/config.json` selects the backend (`hold`, `geom`, `act`, `smolvla`, `pi05`), perception,
  chunking and safety settings; a LeRobot checkpoint lives in `/weights/policy/`.
- No network, no installs: only the pinned image's packages (numpy, mujoco, torch, lerobot 0.7.0,
  transformers) are imported, lazily, by the configured backend.
- `act()` is deterministic per request: replies are memoised by `(episode_id, step)` and all sampling
  is seeded from `blake2s(episode_id:step)`.

Self-check inside the image: `python -I -m rc_runtime --selfcheck --submission /submission`.
"""

IMPORT_FROM = re.compile(r"^(\s*)from\s+rc(\.[A-Za-z_][\w.]*)?\s+import\b", re.M)
IMPORT_PLAIN = re.compile(r"^(\s*)import\s+rc(\.[A-Za-z_][\w.]*)?(\s+as\s+\w+)?\s*$", re.M)
STRING_REF = re.compile(r"^rc\.(common|perception|policy|sim|runner|train|data|oracle)\b")


def string_refs(src: str) -> list[str]:
    """String constants (not docstrings) that name the old package, e.g. importlib.import_module("rc.x")."""
    tree = ast.parse(src)
    docs = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                docs.add(id(first.value))
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and id(n) not in docs and STRING_REF.match(n.value)]


def log(msg: str) -> None:
    print(f"[export] {msg}", flush=True)


def copy_tree(dst_pkg: Path) -> list[Path]:
    src_root = REPO / "rc"
    dst_pkg.mkdir(parents=True)
    shutil.copy2(src_root / "__init__.py", dst_pkg / "__init__.py")
    files = [dst_pkg / "__init__.py"]
    for sub in INCLUDE:
        src = src_root / sub
        if not src.is_dir():
            log(f"WARNING: rc/{sub} missing; skipped")
            continue
        for cur, dirs, names in os.walk(src):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
            rel = Path(cur).relative_to(src_root)
            for n in sorted(names):
                p = Path(cur) / n
                if p.suffix in SKIP_SUFFIX or n.startswith(".") or n.startswith("test_"):
                    continue
                # The teacher builds its camera adapter separately with its own planner and oracle.
                if rel / n == Path("perception/fastener_source.py"):
                    continue
                out = dst_pkg / rel / n
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, out)
                files.append(out)
    return files


def rewrite_imports(files: list[Path], pkg: str) -> list[str]:
    """Rewrite `rc` imports to `pkg`. Returns problems that need a human (string refs, bare imports)."""
    problems: list[str] = []
    for f in files:
        if f.suffix != ".py":
            continue
        src = f.read_text(encoding="utf-8")
        new = IMPORT_FROM.sub(lambda m: f"{m.group(1)}from {pkg}{m.group(2) or ''} import", src)

        def plain(m: re.Match) -> str:
            if m.group(3):  # import rc.x.y as z
                return f"{m.group(1)}import {pkg}{m.group(2) or ''}{m.group(3)}"
            problems.append(f"{f}: bare `import rc{m.group(2) or ''}` (use `from ... import` so it can be renamed)")
            return m.group(0)
        new = IMPORT_PLAIN.sub(plain, new)
        for ref in string_refs(new):
            problems.append(f"{f}: string {ref!r} names the old package (dynamic import?)")
        if new != src:
            f.write_text(new, encoding="utf-8")
    return problems


def ast_check(files: list[Path], pkg: str) -> list[str]:
    """Every absolute import of our own code must use `pkg`; nothing may import sim/runner/train code."""
    bad: list[str] = []
    allowed_sub = set(INCLUDE)
    for f in files:
        if f.suffix != ".py":
            continue
        try:
            tree = ast.parse(f.read_text(encoding="utf-8"))
        except SyntaxError as exc:
            bad.append(f"{f}: syntax error {exc}")
            continue
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            for n in names:
                parts = n.split(".")
                if parts[0] == "rc" and pkg != "rc":
                    bad.append(f"{f}:{node.lineno}: still imports {n}")
                if parts[0] == pkg and len(parts) > 1 and parts[1] not in allowed_sub:
                    bad.append(f"{f}:{node.lineno}: imports {n}, which is not exported")
    return bad


def reserved_list(out: Path) -> set[str]:
    tool = VENDOR_RUNTIME / "tools" / "rc_release.py"
    if not tool.is_file():
        log(f"WARNING: {tool} not found; reserved list = stdlib + rc_sdk/rc_runtime only")
        names = sorted(set(sys.stdlib_module_names) | {"rc_sdk", "rc_runtime"})
        out.write_text(json.dumps(names))
        return set(names)
    subprocess.run([sys.executable, "-I", str(tool), "reserved", "-o", str(out)], check=True, cwd=tempfile.gettempdir())
    return set(json.loads(out.read_text()))


def lock_names() -> set[str]:
    lock = VENDOR_RUNTIME / "locks" / "requirements.arm64.txt"
    if not lock.is_file():
        return set()
    names = set()
    for line in lock.read_text().splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-]+)(\[.*\])?==", line)
        if m:
            names.add(re.sub(r"[-.]+", "_", m.group(1)).lower())
    return names


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _get(url: str, data: bytes | None = None, timeout: float = 30.0) -> tuple[int, dict, dict]:
    req = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET",
                                 headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}"), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), dict(e.headers)


def verify(sub: Path, pkg: str) -> dict:
    res: dict = {}
    reserved_file = sub.parent / f"{sub.name}.reserved.json"
    reserved = reserved_list(reserved_file)
    res["reserved_count"] = len(reserved)
    res["package_reserved_locally"] = pkg in reserved
    res["rc_reserved_locally"] = "rc" in reserved
    res["package_in_lock_names"] = pkg in lock_names()
    if pkg in reserved:
        raise SystemExit(f"package name {pkg!r} is reserved in this environment; pick another --package")

    scratch = Path(tempfile.mkdtemp(prefix="rc-scratch-"))
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env["RC_SCRATCH"] = str(scratch)
    pyc = ["-X", f"pycache_prefix={scratch / 'pycache'}"]       # -I ignores PYTHONPYCACHEPREFIX
    neutral = scratch                                           # cwd: nothing importable here

    # 1) selfcheck
    cmd = [sys.executable, "-I", *pyc, "-m", "rc_runtime", "--selfcheck", "--submission", str(sub),
           "--reserved-modules", str(reserved_file)]
    p = subprocess.run(cmd, cwd=neutral, env=env, capture_output=True, text=True, timeout=300)
    last = (p.stdout.strip().splitlines() or [""])[-1]
    res["selfcheck_cmd"] = " ".join(cmd[1:])
    res["selfcheck_exit"] = p.returncode
    res["selfcheck"] = last
    log(f"selfcheck exit={p.returncode}: {last}")
    if p.returncode != 0:
        log(p.stdout[-2000:] + p.stderr[-2000:])
        raise SystemExit("selfcheck failed")

    # 2) real serve with example hold weights through the judged loader
    sys.path.insert(0, str(REPO))
    from rc.policy.config import write_example_weights  # noqa: E402  (repo copy; only writes files)
    from rc.common.types import encode_jpeg_b64, validate_action  # noqa: E402
    import numpy as np  # noqa: E402
    wdir = write_example_weights(scratch / "weights", "hold", chunk={"mode": "fixed", "fixed_len": 16})
    env["RC_WEIGHTS_DIR"] = str(wdir)
    port = free_port()
    srv = subprocess.Popen([sys.executable, "-I", *pyc, "-m", "rc_runtime", "--submission", str(sub), "--port", str(port),
                            "--host", "127.0.0.1", "--reserved-modules", str(reserved_file)],
                           cwd=neutral, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        base = f"http://127.0.0.1:{port}"
        t0 = time.monotonic()
        while True:
            try:
                st, body, _ = _get(base + "/healthz", timeout=2)
                if st == 200:
                    break
            except OSError:
                pass
            if time.monotonic() - t0 > 30 or srv.poll() is not None:
                raise SystemExit("server never answered /healthz")
            time.sleep(0.1)
        res["healthz_s"] = round(time.monotonic() - t0, 2)
        while True:
            st, ready, _ = _get(base + "/readyz")
            if ready.get("ready") or ready.get("error") or time.monotonic() - t0 > 120:
                break
            time.sleep(0.2)
        res["readyz"] = ready
        if not ready.get("ready") or ready.get("schema_version") != 3:
            raise SystemExit(f"schema-v3 runtime required, /readyz returned {ready}")
        views = {c: encode_jpeg_b64(np.full((360, 640, 3), gray, np.uint8))
                 for c, gray in (("wrist", 60), ("left", 90), ("right", 120))}
        envl = {"episode_id": "export-check", "step": 0, "task_id": "bolt_to_tray", "schema_version": 3,
                "instruction": "Put the bolt in the tray.", "images": views, "goal": views,
                "proprio": {"joint_pos": [-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307],
                            "joint_vel": [0.0] * 6, "gripper": 1.0, "ee_pos": [0.5254, -0.0664, 0.3974],
                            "ee_quat": [-0.00399741, 0.00645401, 0.99997064, -0.0010422]}}
        raw = json.dumps(envl).encode()
        t1 = time.perf_counter()
        st1, b1, h1 = _get(base + "/act", raw)
        res["act_ms"] = round((time.perf_counter() - t1) * 1e3, 1)
        st2, b2, _ = _get(base + "/act", raw)
        acts = validate_action(b1["action"])
        res["act"] = {"status": st1, "type": b1["action"]["type"], "len": len(acts),
                      "echo_ok": b1["episode_id"] == "export-check" and b1["step"] == 0
                      and h1.get("X-RC-Step") == "0", "retry_identical": st2 == st1 and b2 == b1}
        if (st1, len(acts), res["act"]["echo_ok"], res["act"]["retry_identical"]) != (200, 16, True, True):
            raise SystemExit(f"schema-v3 /act check failed: {res['act']}")
        for step, expected in ((300, 16), (1199, 1)):
            status, body, _ = _get(base + "/act", json.dumps({**envl, "step": step}).encode())
            if status != 200 or body.get("step") != step or len(validate_action(body["action"])) != expected:
                raise SystemExit(f"incorrect action chunk at step {step}: {body}")
        st3, b3, _ = _get(base + "/act", b"{not json")
        res["malformed_status"] = st3
        log(f"serve ok: healthz {res['healthz_s']}s, act {res['act']} ({res['act_ms']} ms), malformed -> {st3}")
    finally:
        srv.terminate()
        try:
            out, _ = srv.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()
            out, _ = srv.communicate()
        res["server_log_tail"] = out.strip().splitlines()[-6:]
        shutil.rmtree(scratch, ignore_errors=True)
        for d in list(sub.rglob("__pycache__")):
            shutil.rmtree(d, ignore_errors=True)
        res["pycache_left"] = any(sub.rglob("__pycache__"))
    return res


def export(name: str, pkg: str) -> Path:
    sys.path.insert(0, str(REPO))
    from rc.common.paths import cache_dir
    root = cache_dir("submission")
    sub = root / name
    if sub.exists():
        shutil.rmtree(sub)
    sub.mkdir(parents=True)
    files = copy_tree(sub / pkg)
    problems = rewrite_imports(files, pkg) if pkg != "rc" else []
    problems += ast_check(files, pkg)
    if problems:
        for pr in problems:
            log(f"PROBLEM {pr}")
        raise SystemExit(f"{len(problems)} import problem(s); fix them in the source tree")
    entry = f"{pkg}.{ENTRY_ATTR}"
    (sub / "manifest.json").write_text(json.dumps({"contract": "v0", "schema_version": 3, "entry_point": entry, "port": 8080}, indent=2) + "\n")
    (sub / "README.md").write_text(README.format(entry=entry))
    for p in sub.rglob("*"):
        p.chmod(0o755 if p.is_dir() else 0o644)
    n_py = sum(1 for f in files if f.suffix == ".py")
    log(f"wrote {sub} ({n_py} .py files, {len(files)} files, entry_point {entry})")
    return sub


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="submission/export.py")
    ap.add_argument("--name", default="ghost")
    ap.add_argument("--package", default="ghost_rc", help="top-level package name in the export (default ghost_rc)")
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", a.package):
        raise SystemExit("--package must be an identifier")
    sub = export(a.name, a.package)
    if not a.no_verify:
        res = verify(sub, a.package)
        (sub.parent / f"{sub.name}.verify.json").write_text(json.dumps(res, indent=2, default=str))
        print(json.dumps({k: v for k, v in res.items() if k != "server_log_tail"}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
