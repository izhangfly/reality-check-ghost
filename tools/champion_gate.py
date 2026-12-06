"""Champion gate: one command, GO / NO-GO for a leaderboard submission (docs/SUBMIT_RUNBOOK.md).

    python tools/champion_gate.py --repo https://github.com/ORG/REPO@<40-hex sha> \\
        --weights ORG/MODEL@<40-hex sha> [--pack DIR] [--reps-per-task 4] [--out FILE.json]

Stages (each FAILs closed: a network error, a missing file or an exception is a NO-GO, never a skip):
  1. pack     re-download the public contestant pack and read PUBLISHED_FROM. Without --pack the fresh download
              is what runs; with --pack, DIR/PUBLISHED_FROM must equal the published one.
  2. fetch    anonymous git fetch of exactly <sha> (no credential helper, no token) + `git archive` export,
              the way the judged worker clones; HF metadata (public, ungated, model, pinned sha) with the pack's
              own practice/provenance.py, then an anonymous snapshot download of exactly that sha.
  3. checks   manifest (contract v0, schema_version 3, entry point) and the organizers' shared checks
              (practice/checks_run.run_checks: rc_checks repo + snapshot + dtypes, the backend's calls). Every
              repo finding, warnings included (an unguarded import fails at load), is a NO-GO.
  4. sanitise no credentials, private keys, non-loopback IP literals, event words, local paths, e-mails.
  5. replica  tools/champion_gate_modal.py on Modal RTX PRO 6000 (the judging GPU): the pack's engine + runner
              inside the pinned judged policy image. ONE SLICE PER TASK, all spawned at once, each in its own
              single-use container with a fresh engine + policy (the judged runner restarts the policy before each
              task, contestants/SUBMIT.md "Load time counts six times"); the merged rows are scored with the pack's
              rc_runner.scoring.aggregate:
                public/<task>    every public task x --reps-per-task (8) in run order; every 4th rep on the
                                 EVAL-LIKE profile (configs/champion_gate/standins/profiles/eval.json, mounted with
                                 rc_engine --task-packs under the name 'eval', as the organisers mount theirs: the
                                 judged plan plays 1 of 4 reps of every task on 'eval')
                standins/<task>  8 hidden-like stand-in tasks (configs/champion_gate/standins) x --standin-reps (2)
              Reps of one task are never split: a rep's result depends on the earlier reps of the same task in the
              same policy process, so per-rep containers would not reproduce the judged rows.
              NO-GO on any error, protective stop or /act budget-out in any slice, selfcheck failure, or public
              success < --min-success. Scores are reported per slice (public / eval-like / standins); an eval-like
              mean far below public is a WARN. A slice that ran on any GPU other than the RTX PRO 6000 (only possible
              with --fallback-gpu) makes the verdict 'NON-JUDGED GPU: rows not comparable', never GO.
Prints a per-rep table, writes the JSON (default runs/champion_gate/<git sha8>-<hf sha8>.json) and exits
0 = GO, 1 = NO-GO (or NON-JUDGED GPU), 2 = usage error.
"""
from __future__ import annotations

from collections import Counter

import argparse
import ipaddress
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
PACK_URL = "https://w3joe.github.io/reality-check/reality-check-contestant-pack.zip"
SHA40 = re.compile(r"^[0-9a-f]{40}$")
CODE_DIRS = ("engine", "runner", "checks", "runtime", "practice", "starter")
GATE_VERSION = 2  # 2: one container per task, RTX PRO 6000 only, merged runner aggregate
JUDGED_GPU = "RTX PRO 6000"  # substring of torch.cuda.get_device_name() on the judging GPU
NON_JUDGED_VERDICT = "NON-JUDGED GPU: rows not comparable"

# ------------------------------------------------------------------------------------------------ sanitisation
# Words that must never appear in a public submission (repo or model card). Case-insensitive substrings.
EVENT_WORDS = ("f864e36", "event pack", "hetzner", "ianzhyy", "rc_portal", "portal_client", ".secrets/",
               "rc_store", "/volumes/yes")
TOKEN_RES = (
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|\bgithub_pat_[A-Za-z0-9_]{20,}")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
    ("modal_token", re.compile(r"\b(?:ak|as)-[A-Za-z0-9]{16,}")),
    ("api_key", re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("url_credentials", re.compile(r"https?://[^/\s:@\"']+:[^/\s@\"']+@")),
)
IPV4_RE = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d{1,3}){3})(?![\d.])")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
LOCAL_PATH_RE = re.compile(r"/home/[a-z]|/Users/[A-Za-z]|/root/|[A-Za-z]:\\Users\\")
TEXT_EXT = {".py", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".sh", ".rst", ".csv", ""}
OK_IPS = {"0.0.0.0", "127.0.0.1", "255.255.255.255"}


class GateError(RuntimeError):
    pass


def say(msg: str) -> None:
    print(f"[gate] {msg}", file=sys.stderr, flush=True)


def _stage(ok: bool, **kw: Any) -> dict:
    return {"ok": bool(ok), "reasons": [], "warnings": [], **kw}


# ------------------------------------------------------------------------------------------------ 1. pack
def download_pack(dest: Path, url: str = PACK_URL, *, retries: int = 3, timeout: float = 120.0,
                  opener: Callable[..., Any] = urllib.request.urlopen) -> Path:
    """Download + unzip the public pack into dest; returns the bundle root (the dir holding PUBLISHED_FROM)."""
    dest.mkdir(parents=True, exist_ok=True)
    zpath = dest / "pack.zip"
    last: Exception | None = None
    for i in range(retries):
        try:
            req = urllib.request.Request(f"{url}?t={int(time.time())}", headers={"User-Agent": "champion-gate",
                                                                                  "Cache-Control": "no-cache"})
            with opener(req, timeout=timeout) as r, open(zpath, "wb") as f:
                shutil.copyfileobj(r, f)
            break
        except Exception as e:  # noqa: BLE001 - retry, then fail closed
            last = e
            time.sleep(2 * (i + 1))
    else:
        raise GateError(f"pack download failed after {retries} tries ({url}): {type(last).__name__}: {last}")
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            if n.startswith("/") or ".." in Path(n).parts:
                raise GateError(f"unsafe path in pack zip: {n}")
        z.extractall(dest / "x")
    roots = sorted(p.parent for p in (dest / "x").rglob("PUBLISHED_FROM"))
    if not roots:
        raise GateError("downloaded pack has no PUBLISHED_FROM")
    return roots[0]


def published_from(pack: Path) -> str:
    try:
        sha = (pack / "PUBLISHED_FROM").read_text().strip()
    except OSError as e:
        raise GateError(f"{pack}/PUBLISHED_FROM unreadable: {e}") from e
    if not SHA40.match(sha):
        raise GateError(f"{pack}/PUBLISHED_FROM is not a 40-hex sha: {sha!r}")
    return sha


def _tree_files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and ".venv" not in p.parts}


def changed_dirs(a: Path, b: Path) -> list[str]:
    """Top-level code dirs whose files differ between two packs (to tell a docs-only republish from an engine one)."""
    return [d for d in CODE_DIRS if _tree_files(a / d) != _tree_files(b / d)]


def release_info(pack: Path) -> dict:
    try:
        rel = json.loads((pack / "runtime" / "release.json").read_text())
        img = rel["image"]
        return {"release_id": rel.get("release_id"), "image": f"{img['repository']}@{img['manifest_digest']}",
                "manifest_digest": img["manifest_digest"],
                "amd64_digest": (img.get("platform_digests") or {}).get("linux/amd64")}
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise GateError(f"{pack}/runtime/release.json unreadable: {e}") from e


def stage_pack(work: Path, pack_arg: Path | None, *, expect_digest: str | None,
               download: Callable[[Path], Path] = download_pack) -> tuple[dict, Path | None]:
    try:
        fresh = download(work / "pack")
        latest = published_from(fresh)
    except GateError as e:
        st = _stage(False)
        st["reasons"].append(f"freshness check failed (fail closed): {e}")
        return st, None
    use = fresh
    st = _stage(True, published_from=latest, fresh_pack=str(fresh))
    if pack_arg is not None:
        try:
            local = published_from(pack_arg)
        except GateError as e:
            st["ok"] = False
            st["reasons"].append(str(e))
            return st, None
        st["local_pack"], st["local_published_from"] = str(pack_arg), local
        if local != latest:
            st["ok"] = False
            st["changed_code_dirs"] = changed_dirs(pack_arg, fresh)
            st["reasons"].append(f"STALE PACK: {pack_arg} is {local[:10]}, the published pack is {latest[:10]} "
                                 f"(code dirs changed: {st['changed_code_dirs'] or 'none, docs only'}); "
                                 "rerun without --pack to test on the fresh one")
        use = pack_arg
    try:
        st["release"] = release_info(use)
    except GateError as e:
        st["ok"] = False
        st["reasons"].append(str(e))
        return st, None
    if expect_digest and st["release"]["manifest_digest"] != expect_digest:
        st["ok"] = False
        st["reasons"].append(f"IMAGE MISMATCH: pack release {st['release']['release_id']} "
                             f"{st['release']['manifest_digest']} != --expect-digest {expect_digest}")
    st["pack_used"] = str(use)
    return st, use


# ------------------------------------------------------------------------------------------------ 2. fetch
def parse_pin(value: str, kind: str) -> tuple[str, str]:
    if "@" not in value:
        raise GateError(f"--{kind} must be <ref>@<40-hex sha>, got {value!r}")
    ref, sha = value.rsplit("@", 1)
    if not SHA40.match(sha):
        raise GateError(f"--{kind} sha must be a full 40-hex commit sha, got {sha!r}")
    if kind == "repo":
        if ref.startswith("github.com/"):
            ref = "https://" + ref
        if not re.fullmatch(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?(\.git)?", ref):
            raise GateError(f"--repo must be a public https://github.com/<owner>/<repo> URL, got {ref!r}")
    else:
        ref = re.sub(r"^https?://(www\.)?huggingface\.co/", "", ref).strip("/")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", ref):
            raise GateError(f"--weights must be <org>/<model>@<sha>, got {ref!r}")
    return ref, sha


def anon_git_env(home: Path) -> dict:
    """No credential helper, no token, no prompt: proves the repo is readable by anyone (as the judge clones)."""
    home.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "GH_", "GITHUB_"))}
    env.update({"HOME": str(home), "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "/bin/false", "SSH_ASKPASS": "/bin/false"})
    return env


def _git(args: list[str], cwd: Path, env: dict, timeout: float = 300) -> str:
    r = subprocess.run(["git", "-c", "credential.helper=", *args], cwd=cwd, env=env, capture_output=True, text=True,
                       timeout=timeout)
    if r.returncode != 0:
        raise GateError(f"git {' '.join(args[:3])} failed: {(r.stderr or r.stdout).strip()[-400:]}")
    return r.stdout


def anon_fetch(url: str, sha: str, dest: Path, home: Path) -> Path:
    env = anon_git_env(home)
    dest.mkdir(parents=True, exist_ok=True)
    _git(["init", "-q"], dest, env)
    _git(["remote", "add", "origin", url], dest, env)
    try:
        _git(["fetch", "-q", "--depth", "1", "origin", sha], dest, env)
    except GateError:  # servers that refuse fetch-by-sha: full fetch, then the sha must be reachable
        _git(["fetch", "-q", "origin"], dest, env)
    _git(["checkout", "-q", "--detach", sha], dest, env)
    head = _git(["rev-parse", "HEAD"], dest, env).strip()
    if head != sha:
        raise GateError(f"anonymous checkout is {head}, not {sha}")
    return dest


def hf_fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "champion-gate"})  # anonymous: no token on purpose
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())
    except Exception as e:  # noqa: BLE001
        raise GateError(f"Hugging Face metadata {url}: {type(e).__name__}: {e}") from e


def hf_download(repo_id: str, sha: str, dest: Path) -> None:
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id, revision=sha, local_dir=str(dest), token=False)


def stage_fetch(pack: Path, work: Path, repo_pin: tuple[str, str], hf_pin: tuple[str, str], *,
                git_fetch: Callable[..., Path] = anon_fetch, fetch_json: Callable[[str], dict] = hf_fetch_json,
                download: Callable[[str, str, Path], None] = hf_download) -> tuple[dict, Path | None, Path | None]:
    _with_pack_path(pack)
    from practice import provenance  # the pack's own pin logic (public / ungated / sha checks)
    st = _stage(True, repo=repo_pin[0], git_sha=repo_pin[1], hf_repo=hf_pin[0], hf_sha=hf_pin[1])
    tree = weights = None
    try:
        clone = git_fetch(repo_pin[0], repo_pin[1], work / "clone", work / "anon-home")
        tree = provenance.export_commit(clone, repo_pin[1], work / "submission")
    except (GateError, provenance.PinError, OSError, subprocess.SubprocessError) as e:
        st["ok"] = False
        st["reasons"].append(f"anonymous clone of {repo_pin[0]}@{repo_pin[1][:10]}: {e}")
    try:
        def _fj(u: str) -> dict:
            try:
                return fetch_json(u)
            except GateError as e:
                raise provenance.PinError(str(e)) from e
        snap = provenance.resolve_hf(provenance.HFRef(hf_pin[0], hf_pin[1]), _fj)
        if snap.sha != hf_pin[1]:
            raise GateError(f"HF resolved {snap.sha}, not the pinned {hf_pin[1]}")
        st["warnings"] += list(snap.warnings)
        weights = work / "weights" / hf_pin[1]
        download(hf_pin[0], hf_pin[1], weights)
        shutil.rmtree(weights / ".cache", ignore_errors=True)  # the runner excludes the top-level .cache/
        st["warnings"] += provenance.snapshot_warnings(weights)
    except Exception as e:  # noqa: BLE001 - PinError, HTTP, hub errors: all NO-GO
        st["ok"] = False
        weights = None
        st["reasons"].append(f"Hugging Face {hf_pin[0]}@{hf_pin[1][:10]}: {type(e).__name__}: {e}")
    return st, tree, weights


# ------------------------------------------------------------------------------------------------ 3. checks
def _with_pack_path(pack: Path) -> None:
    for p in (pack, pack / "runner", pack / "checks" / "rc_checks"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    for mod in [m for m in sys.modules if m.split(".")[0] in ("practice", "rc_checks", "rc_runner")]:
        f = getattr(sys.modules[mod], "__file__", "") or ""
        if f and not f.startswith(str(pack)):
            del sys.modules[mod]  # never mix two packs in one process


def check_manifest(tree: Path) -> list[str]:
    reasons = []
    try:
        man = json.loads((tree / "manifest.json").read_text())
    except (OSError, ValueError) as e:
        return [f"manifest.json unreadable / not strict JSON: {e}"]
    if man.get("contract") != "v0":
        reasons.append(f"manifest contract {man.get('contract')!r} != 'v0'")
    ep = man.get("entry_point")
    if not isinstance(ep, str) or not ep:
        reasons.append("manifest has no entry_point")
    elif ":" in ep:
        if man.get("schema_version") != 3:
            reasons.append(f"class entry point needs schema_version 3, manifest has {man.get('schema_version')!r}")
        mod = ep.split(":", 1)[0]
        if not ((tree / Path(*mod.split("."))).with_suffix(".py").is_file()
                or (tree / Path(*mod.split(".")) / "__init__.py").is_file()
                or (tree / "src" / Path(*mod.split("."))).with_suffix(".py").is_file()):
            reasons.append(f"entry module {mod} not found in the repo")
    return reasons


def stage_checks(pack: Path, tree: Path, weights: Path, allow_codes: tuple[str, ...] = ()) -> dict:
    """Snapshot/dtypes warnings are printed; ANY repo finding (reject or warn, e.g. import_unresolved, which fails
    at load when the import is unguarded) is a NO-GO unless its code is in allow_codes."""
    _with_pack_path(pack)
    import rc_checks
    from practice import checks_run
    from rc_runner import launch
    st = _stage(True)
    st["reasons"] += check_manifest(tree)
    try:
        release = rc_checks.load_release(pack / "runtime" / "release.json")
        oc = checks_run.run_checks(tree, weights, release)
        launch.finalize_submission_tree(tree)  # same strip + a+rX as the judged worker's /submission
    except Exception as e:  # noqa: BLE001
        st["ok"] = False
        st["reasons"].append(f"organizer checks crashed: {type(e).__name__}: {e}")
        return st
    st["lines"] = oc.lines()
    for title, res in (("repo", oc.repo), ("snapshot", oc.snapshot), ("dtypes", oc.dtypes)):
        for f in res.to_dict()["findings"]:
            line = f"{title}: {f['severity']} {f['code']} {f.get('path') or '-'}: {f['message'][:400]}"
            fatal = f["severity"] in ("error", "reject", "fatal") or (title == "repo" and f["code"] not in allow_codes)
            (st["reasons"] if fatal else st["warnings"]).append(line)
    if not oc.ok:
        st["reasons"].append("the organizers' shared checks reject this submission (backend would too)")
    st["ok"] = not st["reasons"]
    return st


# ------------------------------------------------------------------------------------------------ 4. sanitise
def scan_text(text: str, rel: str, words: tuple[str, ...] = EVENT_WORDS, allow: tuple[str, ...] = ()) -> list[tuple]:
    """-> [(level, code, where, snippet)]; level 'error' is a NO-GO, 'warn' is printed."""
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        where = f"{rel}:{i}"
        if any(a and a in line for a in allow):
            continue
        low = line.lower()
        for w in words:
            if w in low:
                out.append(("error", "event_word", where, w))
        for code, rx in TOKEN_RES:
            for m in rx.finditer(line):
                out.append(("error", code, where, m.group(0)[:6] + "..."))
        for m in IPV4_RE.finditer(line):
            ip = m.group(1)
            try:
                ipaddress.IPv4Address(ip)
            except ValueError:
                continue
            if ip not in OK_IPS:
                out.append(("error", "ip_literal", where, ip))
        for m in LOCAL_PATH_RE.finditer(line):
            out.append(("warn", "local_path", where, line[max(0, m.start() - 10):m.end() + 40].strip()))
        for m in EMAIL_RE.finditer(line):
            out.append(("warn", "email", where, m.group(0)))
    return out


def stage_sanitise(trees: dict[str, Path], allow: tuple[str, ...] = (), words: tuple[str, ...] = EVENT_WORDS) -> dict:
    st = _stage(True)
    n = 0
    for label, root in trees.items():
        for p in sorted(root.rglob("*")):
            if not p.is_file() or ".git" in p.parts or p.stat().st_size > 2_000_000:
                continue
            if p.suffix.lower() not in TEXT_EXT:
                continue
            try:
                text = p.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            n += 1
            for level, code, where, snip in scan_text(text, f"{label}/{p.relative_to(root).as_posix()}", words, allow):
                (st["reasons"] if level == "error" else st["warnings"]).append(f"{code} {where}: {snip}")
    st["files_scanned"] = n
    st["ok"] = not st["reasons"]
    return st


# ------------------------------------------------------------------------------------------------ 5. replica
def default_modal_bin() -> str:
    cand = Path(sys.executable).with_name("modal")
    return os.environ.get("MODAL_BIN") or (str(cand) if cand.exists() else "modal")


PUBLIC_TASKS = "bolt_and_nut_to_fixture,bolt_to_tray"
STANDINS = ROOT / "configs" / "champion_gate" / "standins"


def standin_tasks(d: Path) -> list[str]:
    return [json.loads(p.read_text())["task_id"] for p in sorted(d.glob("*.json"))]


def build_plan(public_tasks: list[str], reps: int, seed_start: int, eval_every: int, standins: list[str],
               standin_reps: int, standin_shards: int | None = None) -> dict:
    """One slice per TASK (one container each, fresh engine + policy, like the judged per-task policy restart).
    'public/<task>': reps of that public task in run order, rep i on profile 'eval' when (i+1) % eval_every == 0
    (the judged plan plays 1 of 4 reps per task on 'eval'). 'standins/<task>': standin_reps reps, profile public.
    standin_shards is ignored (kept so older callers still work): a task is the unit of parallelism, and its reps
    stay together in one process because each rep depends on the earlier reps of that task."""
    del standin_shards
    slices: dict[str, list] = {}
    for t in dict.fromkeys(public_tasks):
        slices[f"public/{t}"] = [{"task": t, "seed": seed_start + i,
                                  "profile": "eval" if eval_every and (i + 1) % eval_every == 0 else "public"}
                                 for i in range(reps)]
    if standin_reps:
        for t in dict.fromkeys(standins):
            slices[f"standins/{t}"] = [{"task": t, "seed": seed_start + i, "profile": "public"}
                                       for i in range(standin_reps)]
    return {"slices": slices}


def slice_group(name: str) -> str:
    """'public' | 'standins' for a slice name ('public/<task>', 'standins/<task>'; old 'public', 'standinsN')."""
    return "public" if name.split("/", 1)[0] == "public" else "standins"


def _is_judged_gpu(name: str | None) -> bool:
    return bool(name) and JUDGED_GPU in str(name)


def run_replica(pack: Path, tree: Path, weights: Path, image: str, work: Path, a: argparse.Namespace,
                plan: dict, task_packs: Path | None) -> dict:
    env = {**os.environ, "CG_PACK": str(pack), "CG_REPO": str(tree), "CG_WEIGHTS": str(weights), "CG_IMAGE": image,
           "CG_GPU": ",".join(dict.fromkeys([a.gpu, *[g.strip() for g in a.fallback_gpu.split(",") if g.strip()]]))}
    if getattr(a, "app_name", None):
        env["CG_APP_NAME"] = a.app_name
    if task_packs is not None:
        env["CG_TASK_PACKS"] = str(task_packs)
    out_json = work / "replica.json"
    log = work / "modal.log"
    plan_json = work / "plan.json"
    plan_json.write_text(json.dumps(plan, indent=1))
    cmd = [a.modal_bin, "run", str(ROOT / "tools" / "champion_gate_modal.py"), "--plan", str(plan_json),
           "--act-budget-s", str(a.act_budget_s), "--out", str(out_json),
           "--collect-timeout-s", str(getattr(a, "collect_timeout_s", 5400.0))]
    say(" ".join(cmd))
    t0 = time.time()
    rc = None
    # App-create rate-limit waits are logged apart from the run itself, so a slow gate can be told apart from a
    # throttled workspace (rate_limit.wait_s is idle time, run_s is the modal run that produced the rows).
    rl: dict[str, Any] = {"waits": [], "wait_s": 0.0, "attempts": 0, "client_retry_lines": 0}
    run_s = 0.0
    for attempt in range(a.modal_retries + 1):
        rl["attempts"] = attempt + 1
        t_run = time.time()
        with open(log, "w") as lf:
            p = subprocess.Popen(cmd, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:  # type: ignore[union-attr]
                lf.write(line)
                lf.flush()
                if line.startswith("[gate]") or "Error" in line:
                    print(line.rstrip()[:300], file=sys.stderr, flush=True)
            rc = p.wait()
        run_s = time.time() - t_run
        text = log.read_text(errors="replace").lower()
        # the Modal client also prints 'rate limit' during internal retries that then succeed: counted, not retried
        rl["client_retry_lines"] += text.count("rate limit")
        if out_json.exists() or "rate limit" not in text:
            break
        wait = 60 * (attempt + 1)
        rl["waits"].append({"attempt": attempt + 1, "wait_s": wait, "rc": rc, "failed_run_s": round(run_s, 1)})
        rl["wait_s"] += wait
        say(f"Modal app-create rate limit (attempt {attempt + 1}, run {run_s:.0f} s); waiting {wait} s "
            f"(rate-limit wait so far {rl['wait_s']:.0f} s)")
        time.sleep(wait)
    if not out_json.exists():
        err = {"rows": [], "errors": [f"modal run rc={rc}, no replica JSON; log tail: "
                                      f"{log.read_text(errors='replace')[-1500:]}"]}
        return {"slices": {k: err for k in plan["slices"]}, "wall_s": round(time.time() - t0, 1),
                "run_s": round(run_s, 1), "rate_limit": rl}
    res = json.loads(out_json.read_text())
    res["wall_s"] = round(time.time() - t0, 1)
    res["run_s"] = round(run_s, 1)
    res["rate_limit"] = rl
    res["modal_log"] = str(log)
    return res


def merged_score(rep: dict, plan: dict, pack: Path) -> dict:
    """The pack's own rc_runner.scoring.aggregate over the rows of ALL slices merged (per group and overall), as the
    judged runner scores one run: EpisodeResult objects are rebuilt from each container's 'episodes'."""
    import dataclasses
    _with_pack_path(pack)
    from rc_runner.episode import EpisodeResult
    from rc_runner.scoring import aggregate, hidden_labels_for, task_labels
    names = {f.name for f in dataclasses.fields(EpisodeResult)}
    eps: dict[str, list] = {}
    metas: dict[str, dict] = {}
    for name in plan["slices"]:
        s = (rep.get("slices") or {}).get(name) or {}
        for m in s.get("tasks_meta") or []:
            metas.setdefault(m["task_id"], m)
        eps.setdefault(slice_group(name), []).extend(
            EpisodeResult(**{k: v for k, v in e.items() if k in names}) for e in s.get("episodes") or [])
    out: dict[str, Any] = {}
    groups = {g: [x["task"] for n, items in plan["slices"].items() if slice_group(n) == g for x in items]
              for g in ("public", "standins")}
    groups["all"] = groups["public"] + groups["standins"]
    for g, order in groups.items():
        order = list(dict.fromkeys(order))
        if not order:
            continue
        tasks = [metas.get(t, {"task_id": t}) for t in order]
        labels = task_labels(tasks, alias_hidden=False)
        results = eps.get("public", []) + eps.get("standins", []) if g == "all" else eps.get(g, [])
        try:
            agg = aggregate(results, [labels[t] for t in order], hidden_labels=hidden_labels_for(tasks, labels))
            out[g] = {**agg.score(), "n": len(results),
                      "failure": agg.failure_message if agg.failure_code else None}
        except Exception as e:  # noqa: BLE001 - informational
            out[g] = {"error": f"{type(e).__name__}: {e}"[:300]}
    return out


def check_merged_score(scores: dict, plan: dict) -> list[str]:
    """Every planned group must contribute all its episodes to the organizer's aggregate."""
    groups = Counter()
    for name, items in plan["slices"].items():
        groups[slice_group(name)] += len(items)
    groups["all"] = sum(groups.values())
    reasons = []
    for name, expected in groups.items():
        result = scores.get(name) or {}
        failure = result.get("failure") or result.get("error")
        if failure or not _finite_score(result.get("total")) or result.get("n") != expected:
            reasons.append(f"merged aggregate {name}: {failure or 'invalid score or episode count'} "
                           f"(total={result.get('total')}, episodes={result.get('n')}/{expected})")
    return reasons


def replica_timing(rep: dict) -> dict:
    """Critical path (slowest slice, spawn to result) vs summed container time (what the GPUs are billed for)."""
    sl = rep.get("slices") or {}
    cont = {k: v.get("container_s") for k, v in sl.items() if v.get("container_s") is not None}
    done = {k: v.get("done_s") for k, v in sl.items() if v.get("done_s") is not None}
    util = {k: (v.get("memory") or {}).get("gpu_util_mean_pct") for k, v in sl.items()}
    crit = max(done, key=done.get) if done else None
    return {"wall_s": rep.get("wall_s"), "run_s": rep.get("run_s"), "rate_limit": rep.get("rate_limit"),
            "collect_s": rep.get("collect_s"), "critical_slice": crit, "critical_path_s": done.get(crit) if crit else None,
            "container_s": cont, "container_s_total": round(sum(cont.values()), 1), "done_s": done,
            "gpu_util_mean_pct": util}


def end_class(r: dict) -> str:
    """success | step_limit | budget | protective_stop:<limit> | error:<code> | ended."""
    if r.get("failure_code"):
        return f"error:{r['failure_code']}"
    if r.get("success"):
        return "success"
    er = r.get("end_reason")
    if er == "protective_stop":
        lim = (r.get("protective_stop") or {}).get("limit") or "?"
        return f"protective_stop:{lim}"
    if er == "act_budget_exceeded":
        return "budget"
    if er == "step_limit" or (r.get("steps") or 0) >= 1200:
        return "step_limit"
    return er or "ended"


def _finite_score(value: Any) -> bool:
    return type(value) is int or (isinstance(value, float) and math.isfinite(value))


def _completed_without_score(row: dict) -> bool:
    return bool(row.get("completed") or row.get("success")) and not _finite_score(row.get("score"))


def evaluate_replica(rep: dict, *, reps_expected: int, min_success: float, act_budget_s: float,
                     act_warn_frac: float = 0.5) -> dict:
    st = _stage(True)
    rows = rep.get("rows") or []
    for e in rep.get("errors") or []:
        st["reasons"].append(f"replica error: {str(e)[:400]}")
    if rep.get("startup_failure"):
        st["reasons"].append(f"startup failed: {rep['startup_failure']}")
    sc = rep.get("selfcheck") or {}
    if sc.get("rc") not in (0,):
        st["reasons"].append(f"rc_runtime --selfcheck rc={sc.get('rc')}: {str(sc.get('tail', ''))[-300:]}")
    if len(rows) < reps_expected:
        st["reasons"].append(f"only {len(rows)} of {reps_expected} reps completed")
    score = rep.get("score")
    aggregate = score if isinstance(score, dict) else {}
    aggregate_failure = rep.get("agg_failure") or aggregate.get("error")
    if aggregate_failure:
        st["reasons"].append(f"official runner aggregate failed: {str(aggregate_failure)[:400]}")
    elif rows and not _finite_score(aggregate.get("total")):
        st["reasons"].append("official runner aggregate has no finite total")
    classes: dict[str, int] = {}
    for r in rows:
        c = end_class(r)
        r["end_class"] = c
        classes[c] = classes.get(c, 0) + 1
        tag = f"{r.get('task')} seed {r.get('seed')}"
        if c.startswith(("error:", "protective_stop", "budget")):
            ps = r.get("protective_stop") or {}
            st["reasons"].append(f"{tag}: {c}" + (f" value={ps.get('value')} step={ps.get('step')}" if ps else ""))
        if _completed_without_score(r):
            st["reasons"].append(f"{tag}: completed episode has no finite engine score")
        tot = (r.get("act") or {}).get("total_s") or 0.0
        if tot > act_warn_frac * act_budget_s:
            st["warnings"].append(f"{tag}: /act total {tot:.1f} s > {act_warn_frac:.0%} of the {act_budget_s:g} s budget")
        if sum((r.get("held") or {}).values()):
            st["warnings"].append(f"{tag}: held steps {r.get('held')}")
        if r.get("clamps"):
            st["warnings"].append(f"{tag}: clamps {r.get('clamps')}")
    n = len(rows)
    succ = sum(1 for r in rows if r.get("success"))
    by: dict[str, list] = {}
    for r in rows:
        by.setdefault(r.get("task"), []).append(r)
    per_task = {t: {"n": len(xs), "success": sum(1 for x in xs if x.get("success")),
                    "mean_score": _mean(xs)} for t, xs in by.items()}
    if n and succ / n < min_success:
        st["reasons"].append(f"success {succ}/{n} = {succ / n:.0%} < --min-success {min_success:.0%}")
    st["summary"] = {"n": n, "success": succ, "end_classes": classes, "per_task": per_task,
                     "runner_score": score, "act_overall": rep.get("act_overall"),
                     "startup": rep.get("startup"), "memory": rep.get("memory"), "gpu": rep.get("gpu"),
                     "mujoco_gl": rep.get("mujoco_gl"), "selfcheck_rc": sc.get("rc")}
    st["ok"] = not st["reasons"]
    return st


def _mean(rows: list[dict]) -> float | None:
    if not rows or any(_completed_without_score(r) for r in rows):
        return None
    scores = [r.get("score") for r in rows]
    return round(sum(score for score in scores if _finite_score(score)) / len(rows), 2)


def slice_summary(rows: list[dict]) -> dict:
    by: dict[str, list] = {}
    for r in rows:
        by.setdefault(r.get("task"), []).append(r)
    per_task = {t: {"n": len(xs), "success": sum(1 for x in xs if x.get("success")), "mean_score": _mean(xs)}
                for t, xs in by.items()}
    task_means = [v["mean_score"] for v in per_task.values()]
    return {"n": len(rows), "success": sum(1 for r in rows if r.get("success")), "per_task": per_task,
            "task_mean": round(sum(task_means) / len(task_means), 2)
            if task_means and None not in task_means else None}


def evaluate_slices(rep: dict, plan: dict, *, min_success: float, act_budget_s: float,
                    eval_drop_warn: float = 20.0) -> dict:
    """NO-GO on any error / protective stop / budget-out in ANY slice, or public-profile success < min_success.
    Reports 'public', 'eval-like' (the eval-profile reps of the public slice) and 'standins' separately;
    an eval-like task mean more than eval_drop_warn points below public is a WARN."""
    st = _stage(True)
    st["slices"], rows_all = {}, []
    st["gpus"], st["non_judged_gpu"] = {}, {}
    reported = rep.get("slices") or {}
    for name in sorted(reported.keys() - plan["slices"].keys()):
        st["reasons"].append(f"unplanned replica slice {name}")
    for name, items in plan["slices"].items():
        r = reported.get(name) or {"rows": [], "errors": [f"slice {name} missing"]}
        expected = Counter((item["task"], item["seed"], item["profile"]) for item in items)
        actual = Counter((row.get("task"), row.get("seed"), row.get("profile")) for row in r.get("rows") or [])
        for label, difference in (("missing planned", expected - actual), ("unplanned or duplicate", actual - expected)):
            for (task, seed, profile), count in difference.items():
                st["reasons"].append(f"[{name}] {label} row: task={task!r}, seed={seed!r}, profile={profile!r}, n={count}")
        ev = evaluate_replica(r, reps_expected=len(items), min_success=0.0, act_budget_s=act_budget_s)
        st["reasons"] += [f"[{name}] {x}" for x in ev["reasons"]]
        st["warnings"] += [f"[{name}] {x}" for x in ev["warnings"]]
        gpu = r.get("gpu")
        for row in r.get("rows") or []:
            row["slice"] = ("eval-like" if row.get("profile") == "eval" else "public") \
                if slice_group(name) == "public" else "standins"
            row["slice_name"] = name
            row["gpu"] = gpu  # the GPU that actually produced this row
        rows_all += r.get("rows") or []
        st["gpus"][name] = gpu
        if r.get("rows") and not _is_judged_gpu(gpu):
            st["non_judged_gpu"][name] = gpu
            st["warnings"].append(f"[{name}] ran on {gpu}, not the judging RTX PRO 6000: these rows are NOT comparable "
                                  "with judged ones (8/16 public rows differed L40S vs RTX PRO 6000 on one artifact)")
        st["slices"][name] = {k: ev["summary"].get(k) for k in ("runner_score", "act_overall", "startup", "memory",
                                                                "gpu", "mujoco_gl", "selfcheck_rc", "end_classes")}
        st["slices"][name]["policy_log_tail"] = (r.get("policy_log_tail") or "")[-6000:]
        st["slices"][name]["engine_log_tail"] = r.get("engine_log_tail")
        st["slices"][name]["traceback"] = r.get("traceback")
    st["rows"] = rows_all
    groups = {g: [x for x in rows_all if x.get("slice") == g] for g in ("public", "eval-like", "standins")}
    st["summary"] = {g: slice_summary(xs) for g, xs in groups.items() if xs}
    pub = st["summary"].get("public")
    if pub and pub["n"] and pub["success"] / pub["n"] < min_success:
        st["reasons"].append(f"[public] success {pub['success']}/{pub['n']} = {pub['success'] / pub['n']:.0%} "
                             f"< --min-success {min_success:.0%}")
    ev_s = st["summary"].get("eval-like")
    if pub and ev_s and pub["task_mean"] is not None and ev_s["task_mean"] is not None \
            and pub["task_mean"] - ev_s["task_mean"] > eval_drop_warn:
        st["warnings"].append(f"[eval-like] task mean {ev_s['task_mean']} is {pub['task_mean'] - ev_s['task_mean']:.1f} "
                              f"points below public {pub['task_mean']} (n={ev_s['n']}): the judged 1-in-4 eval reps "
                              "may cost points")
    st["ok"] = not st["reasons"]
    return st


def render_table(rows: list[dict]) -> str:
    lines = [f"  {'slice':<9} {'task':<26} {'seed':>5} {'class':<28} {'steps':>5} {'score':>7} {'prec':>5} {'act_s':>6} "
             f"{'p95ms':>6} {'maxms':>6}  limit"]
    for r in rows:
        a = r.get("act") or {}
        sc, q = r.get("score"), r.get("quality")
        lines.append(f"  {str(r.get('slice') or '')[:9]:<9} {str(r.get('task'))[:26]:<26} {r.get('seed', ''):>5} {r.get('end_class', end_class(r))[:28]:<28} "
                     f"{r.get('steps') or 0:>5} {(f'{sc:.2f}' if isinstance(sc, (int, float)) else '-'):>7} "
                     f"{(f'{q:.2f}' if isinstance(q, (int, float)) else '-'):>5} {a.get('total_s') or 0:>6.1f} "
                     f"{a.get('p95_ms') or 0:>6} {a.get('max_ms') or 0:>6}  {r.get('quality_limit') or ''}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="champion_gate", description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", required=True, help="https://github.com/<owner>/<repo>@<40-hex sha>")
    ap.add_argument("--weights", required=True, help="<org>/<model>@<40-hex sha> (Hugging Face)")
    ap.add_argument("--pack", type=Path, default=None, help="local pack root; must match the published one")
    ap.add_argument("--reps-per-task", type=int, default=8, help="reps per public task (eval-like ones included)")
    ap.add_argument("--eval-every", type=int, default=4, help="every Nth public rep runs the eval-like profile "
                    "(the judged plan: 1 of 4); 0 = none")
    ap.add_argument("--seed-start", type=int, default=7000)
    ap.add_argument("--tasks", default=PUBLIC_TASKS, help="comma list of public task ids")
    ap.add_argument("--standins", type=Path, default=STANDINS, help="task-pack dir: hidden-like stand-in tasks + "
                    "profiles/eval.json (the eval-like profile), mounted with rc_engine --task-packs")
    ap.add_argument("--standin-reps", type=int, default=2, help="reps per stand-in task; 0 = no stand-in slice")
    ap.add_argument("--standin-shards", type=int, default=None, help="ignored (gate v2 runs one container per task)")
    ap.add_argument("--eval-drop-warn", type=float, default=20.0, help="WARN when the eval-like task mean is this "
                    "many points below public")
    ap.add_argument("--allow-check-warn", action="append", default=[], help="rc_checks repo finding code tolerated "
                    "(default: every repo finding is a NO-GO)")
    ap.add_argument("--act-budget-s", type=float, default=60.0,
                    help="per-rep /act budget given to the runner (the pack says 90 s; 60 s keeps a margin)")
    ap.add_argument("--min-success", type=float, default=0.5)
    ap.add_argument("--expect-digest", default=None, help="judged image manifest digest shown on the dashboard")
    ap.add_argument("--gpu", default="RTX-PRO-6000", help="Modal GPU (the judging GPU is an RTX PRO 6000)")
    ap.add_argument("--fallback-gpu", default="",
                    help="comma list tried after --gpu when Modal has no capacity. Default none: rows from another GPU "
                         "differ from judged ones (8/16 rows differed L40S vs RTX PRO 6000; b&n 1.43x slower), so a "
                         "run that used one gets the verdict 'NON-JUDGED GPU: rows not comparable', never GO")
    ap.add_argument("--app-name", default=os.environ.get("CG_APP_NAME", ""),
                    help="Modal app name (default ghost-champion-gate); use your own so app cleanups never hit others")
    ap.add_argument("--collect-timeout-s", type=float, default=5400.0, help="a slice not finished this long after "
                    "the spawn (e.g. still queued for an RTX PRO 6000) is cancelled and fails the gate")
    ap.add_argument("--modal-bin", default=default_modal_bin())
    ap.add_argument("--modal-retries", type=int, default=4, help="retries when Modal rate-limits app creation")
    ap.add_argument("--allow", action="append", default=[], help="substring: sanitiser skips lines containing it")
    ap.add_argument("--skip-replica", action="store_true", help="static stages only (verdict stays NO-GO)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--keep-work", action="store_true")
    a = ap.parse_args(argv)
    try:
        repo_pin, hf_pin = parse_pin(a.repo, "repo"), parse_pin(a.weights, "weights")
    except GateError as e:
        print(f"usage error: {e}", file=sys.stderr)
        return 2
    work = Path(tempfile.mkdtemp(prefix="champion-gate-", dir=a.work_dir))
    rec: dict[str, Any] = {"gate_version": GATE_VERSION, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           "repo": f"{repo_pin[0]}@{repo_pin[1]}", "weights": f"{hf_pin[0]}@{hf_pin[1]}",
                           "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
                           "stages": {}}
    try:
        say("1/5 pack freshness")
        st, pack = stage_pack(work, a.pack.resolve() if a.pack else None, expect_digest=a.expect_digest)
        rec["stages"]["pack"] = st
        if pack is not None:
            say(f"    published {st['published_from'][:10]}  release {st['release']['release_id']}  "
                f"image {st['release']['manifest_digest'][:19]}")
            say("2/5 anonymous fetch (git + HF)")
            st, tree, weights = stage_fetch(pack, work, repo_pin, hf_pin)
            rec["stages"]["fetch"] = st
            if tree is not None and weights is not None:
                say("3/5 manifest + organizer checks")
                rec["stages"]["checks"] = stage_checks(pack, tree, weights, tuple(a.allow_check_warn))
                say("4/5 sanitisation")
                rec["stages"]["sanitise"] = stage_sanitise({"repo": tree, "weights": weights}, tuple(a.allow))
                if a.skip_replica:
                    rec["stages"]["replica"] = _stage(False, skipped=True)
                    rec["stages"]["replica"]["reasons"].append("--skip-replica: no end-to-end run, cannot be GO")
                else:
                    say("5/5 official runner on Modal GPU in the judged image")
                    tp = a.standins.resolve() if a.standins else None
                    if tp is not None and not (tp / "profiles" / "eval.json").is_file() and a.eval_every:
                        raise GateError(f"{tp}/profiles/eval.json missing (eval-like profile)")
                    plan = build_plan([t for t in a.tasks.split(",") if t], a.reps_per_task, a.seed_start,
                                      a.eval_every, standin_tasks(tp) if tp else [], a.standin_reps,
                                      a.standin_shards)
                    rec["plan"] = plan
                    rep = run_replica(pack, tree, weights, st_release(rec), work, a, plan, tp)
                    ev = evaluate_slices(rep, plan, min_success=a.min_success, act_budget_s=a.act_budget_s,
                                         eval_drop_warn=a.eval_drop_warn)
                    ev["image"] = st_release(rec)
                    ev["merged_score"] = merged_score(rep, plan, pack)
                    ev["reasons"].extend(check_merged_score(ev["merged_score"], plan))
                    ev["ok"] = not ev["reasons"]
                    ev["timing"] = replica_timing(rep)
                    rec["stages"]["replica"] = ev
    except Exception as e:  # noqa: BLE001 - the gate itself crashing is a NO-GO
        rec["stages"]["gate"] = _stage(False)
        rec["stages"]["gate"]["reasons"].append(f"gate crashed: {type(e).__name__}: {e}")
    finally:
        if not a.keep_work:
            shutil.rmtree(work, ignore_errors=True)
        else:
            rec["work_dir"] = str(work)
    required = ("pack", "fetch", "checks", "sanitise", "replica")
    missing = [s for s in required if s not in rec["stages"]]
    reasons = [f"{s}: {r}" for s, v in rec["stages"].items() for r in v.get("reasons", [])]
    reasons += [f"{s}: stage did not run" for s in missing]
    rec["verdict"] = "GO" if not reasons else "NO-GO"
    rep_gpus = (rec["stages"].get("replica") or {}).get("gpus") or {}
    rec["gpus"] = rep_gpus
    non_judged = (rec["stages"].get("replica") or {}).get("non_judged_gpu") or {}
    if non_judged:  # never GO, never a plain NO-GO either: the rows themselves are not judged-comparable
        rec["verdict"] = NON_JUDGED_VERDICT
        reasons.append(f"replica: slices ran on a non-judged GPU {non_judged}; rerun on RTX-PRO-6000 only")
    rec["reasons"] = reasons
    rec["warnings"] = [f"{s}: {w}" for s, v in rec["stages"].items() for w in v.get("warnings", [])]
    out = a.out or ROOT / "runs" / "champion_gate" / f"{repo_pin[1][:8]}-{hf_pin[1][:8]}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    rep_st = rec["stages"].get("replica") or {}
    if rep_st.get("rows"):
        print(render_table(rep_st["rows"]))
        for g, s in (rep_st.get("summary") or {}).items():
            print(f"  {g:<9} success {s['success']}/{s['n']}  task mean {s['task_mean']}  per_task {s['per_task']}")
        for name, s in (rep_st.get("slices") or {}).items():
            print(f"  [{name}] classes {s.get('end_classes')}  /act {s.get('act_overall')}  startup {s.get('startup')}"
                  f"  gpu {s.get('gpu')}")
            print(f"  [{name}] memory {s.get('memory')}")
        if rep_st.get("merged_score"):
            print(f"  merged runner aggregate {rep_st['merged_score']}")
        if rep_st.get("timing"):
            t = rep_st["timing"]
            print(f"  timing: wall {t.get('wall_s')} s (rate-limit waits {(t.get('rate_limit') or {}).get('wait_s')} s), "
                  f"critical path {t.get('critical_path_s')} s ({t.get('critical_slice')}), "
                  f"container-seconds {t.get('container_s_total')}")
    for r in reasons:
        print(f"  NO-GO: {r}")
    for w in rec["warnings"]:
        print(f"  WARN: {w[:400]}")
    print(json.dumps({"verdict": rec["verdict"], "repo": rec["repo"], "weights": rec["weights"],
                      "pack": (rec["stages"].get("pack") or {}).get("published_from"),
                      "n_reasons": len(reasons), "n_warnings": len(rec["warnings"]), "record": str(out)}))
    print(f"CHAMPION GATE: {rec['verdict']}")
    return 0 if rec["verdict"] == "GO" else 1


def st_release(rec: dict) -> str:
    return rec["stages"]["pack"]["release"]["image"]


if __name__ == "__main__":
    sys.exit(main())
