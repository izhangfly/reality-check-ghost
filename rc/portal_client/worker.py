"""Queue worker: claim a job, run a shell command for it, heartbeat with the log tail, finish it.

The command template is formatted with shell-quoted values:
    {id} {kind} {spec_file} {result_file} {job_dir}   and   {spec[key]} / {spec.key} for top-level spec keys
The command also gets the environment variables RC_JOB_ID, RC_JOB_KIND, RC_JOB_SPEC (compact JSON),
RC_JOB_SPEC_FILE, RC_JOB_RESULT_FILE and RC_JOB_DIR. If the command writes JSON to RC_JOB_RESULT_FILE, that
becomes the job's result (a "run_id" key there links the job to a run). Exit code 0 = done, otherwise failed.
"""
from __future__ import annotations

import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

from .client import PortalClient, PortalError


class _Quoted:
    """Spec view for str.format: {spec[key]} and {spec.key} give shell-quoted values."""

    def __init__(self, spec: dict):
        self._spec = spec if isinstance(spec, dict) else {}

    def _q(self, key):
        if key not in self._spec:
            raise KeyError(f"spec has no key {key!r}")
        v = self._spec[key]
        return shlex.quote(json.dumps(v) if isinstance(v, (dict, list)) else str(v))

    def __getitem__(self, key):
        return self._q(key)

    def __getattr__(self, key):
        if key.startswith("_"):
            raise AttributeError(key)
        return self._q(key)


def render_command(template: str, job: dict, spec_file: Path, result_file: Path, job_dir: Path) -> str:
    q = shlex.quote
    return template.format(id=job["id"], kind=q(job["kind"]), spec_file=q(str(spec_file)),
                           result_file=q(str(result_file)), job_dir=q(str(job_dir)), spec=_Quoted(job.get("spec") or {}))


def _kill(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def run_job(pc: PortalClient, job: dict, cmd_template: str, *, heartbeat_s: float = 20.0, workdir: Path,
            tail_lines: int = 300, echo: bool = True, worker: str | None = None) -> str:
    jid = job["id"]
    job_dir = Path(workdir) / f"job-{jid}"
    job_dir.mkdir(parents=True, exist_ok=True)
    spec_file, result_file, log_file = job_dir / "spec.json", job_dir / "result.json", job_dir / "log.txt"
    spec_file.write_text(json.dumps({"id": jid, "kind": job["kind"], "spec": job.get("spec")}, indent=2))
    if result_file.exists():
        result_file.unlink()
    tail: deque[str] = deque(maxlen=tail_lines)
    try:
        cmd = render_command(cmd_template, job, spec_file, result_file, job_dir)
    except (KeyError, IndexError, ValueError) as e:
        pc.finish_job(jid, "failed", result={"error": f"command template: {e}"}, log_tail=f"[worker] template error: {e}",
                      worker=worker)
        return "failed"
    env = dict(os.environ, RC_JOB_ID=str(jid), RC_JOB_KIND=job["kind"], RC_JOB_SPEC=json.dumps(job.get("spec")),
               RC_JOB_SPEC_FILE=str(spec_file), RC_JOB_RESULT_FILE=str(result_file), RC_JOB_DIR=str(job_dir))
    worker_label = worker or socket.gethostname()
    tail.append(f"[worker {worker_label}@{socket.gethostname()}] job {jid} ({job['kind']}): {cmd}")
    t0 = time.time()
    proc = subprocess.Popen(cmd, shell=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            bufsize=1, start_new_session=True)

    def reader():
        with open(log_file, "a") as lf:
            for line in proc.stdout:
                lf.write(line)
                tail.append(line.rstrip("\n"))
                if echo:
                    sys.stdout.write(f"[job {jid}] {line}")
                    sys.stdout.flush()

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    cancelled = False
    lost = False
    last_hb = 0.0
    try:
        while proc.poll() is None:
            if time.time() - last_hb >= heartbeat_s:
                last_hb = time.time()
                try:
                    hb = pc.heartbeat(jid, log_tail="\n".join(tail), worker=worker)
                    if hb and hb.get("cancel"):
                        tail.append("[worker] job cancelled on the portal: stopping the command")
                        cancelled = True
                        _kill(proc)
                        break
                except PortalError as e:
                    tail.append(f"[worker] heartbeat failed: {e}")
                    if e.status in (403, 409):
                        tail.append("[worker] job ownership lost or finished elsewhere: stopping the duplicate command")
                        lost = True
                        _kill(proc)
                        break
            time.sleep(0.5)
    except KeyboardInterrupt:
        _kill(proc)
        th.join(timeout=5)
        tail.append("[worker] interrupted (Ctrl-C)")
        pc.finish_job(jid, "failed", result={"error": "worker interrupted", "duration_s": round(time.time() - t0, 1)},
                      log_tail="\n".join(tail), worker=worker)
        raise
    th.join(timeout=10)
    rc = proc.wait()
    if cancelled:
        return "cancelled"
    if lost:
        return "lost"
    result: dict = {}
    if result_file.exists():
        try:
            loaded = json.loads(result_file.read_text())
            result = loaded if isinstance(loaded, dict) else {"result": loaded}
        except ValueError as e:
            tail.append(f"[worker] result file is not JSON: {e}")
    result.update(exit_code=rc, duration_s=round(time.time() - t0, 1), worker=socket.gethostname())
    status = "done" if rc == 0 else "failed"
    tail.append(f"[worker] exit code {rc} -> {status}")
    run_id = result.get("run_id") if isinstance(result.get("run_id"), int) else None
    try:
        pc.finish_job(jid, status, result=result, log_tail="\n".join(tail), run_id=run_id, worker=worker)
    except PortalError as e:
        if e.status in (403, 409):
            return "lost"
        raise
    return status


def run_worker(pc: PortalClient, kinds: list[str], cmd_template: str, *, name: str | None = None,
               poll_s: float = 15.0, heartbeat_s: float = 20.0, once: bool = False, max_jobs: int = 0,
               workdir: str | None = None, echo: bool = True) -> int:
    name = name or f"{socket.gethostname()}:{os.getpid()}"
    wd = Path(workdir or tempfile.mkdtemp(prefix="rc-worker-"))
    done = 0
    print(f"[worker {name}] polling {pc.base_url} for {','.join(kinds)} jobs every {poll_s:.0f}s (workdir {wd})",
          file=sys.stderr)
    while True:
        try:
            job = pc.claim_job(kinds, worker=name)
        except PortalError as e:
            if e.status in (401, 403):
                raise
            print(f"[worker] claim failed: {e}; retrying", file=sys.stderr)
            job = None
        if job:
            print(f"[worker] claimed job {job['id']} ({job['kind']})", file=sys.stderr)
            status = run_job(pc, job, cmd_template, heartbeat_s=heartbeat_s, workdir=wd, echo=echo, worker=name)
            print(f"[worker] job {job['id']} {status}", file=sys.stderr)
            done += 1
            if once or (max_jobs and done >= max_jobs):
                return done
            continue
        if once:
            return done
        time.sleep(poll_s)
