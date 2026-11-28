"""Modal side of the champion gate (tools/champion_gate.py drives it; see docs/SUBMIT_RUNBOOK.md).

ONE Modal GPU container built FROM the pinned judged policy image (runtime/release.json of the pack:
ghcr.io/lucasucal/rc-policy@<manifest digest>) that runs, exactly as a judged worker would:
  1. the OFFICIAL engine of the pack (`python -m rc_engine`, MUJOCO_GL=egl with the entrypoint's osmesa fallback),
  2. the policy server `python -m rc_runtime --submission /submission` with the runner's judged env
     (rc_runner.launch.POLICY_ENV: HF_HUB_OFFLINE=1, RC_WEIGHTS_DIR=/weights, /scratch), uid 10001, read-only
     /submission (finalize_submission_tree) and /weights,
  3. the OFFICIAL runner loop (rc_runner.practice.startup_and_warmup, rc_runner.episode.run_episode with judged
     EpisodeSettings, rc_runner.scoring.aggregate).
Additions, measurement only (the policy and the engine see nothing different):
  - every /step `info.protective_stop` ({limit, value, step}) is recorded per repetition,
  - peak memory: RSS of the policy process tree plus GPU memory in use (nvidia-smi), sampled every 0.5 s,
  - /act latency over all calls (p50/p95/max) and the per-repetition /act total against the budget.
  - on any repetition that ends in an error class (failure_code set, engine infra error) the row gets a "diag" dict:
    the failed /act attempt(s) as the runner saw them (exception repr + duration), the policy server's liveness /
    exit code / signal, /proc status of the server (state, threads, RSS, wchan), the listen-socket accept queue,
    RSS / GPU memory samples around the failure, replica-process stall gaps (heartbeat), cgroup CPU throttling and
    OOM counters, dmesg OOM lines (if readable), a post-failure connect + /healthz probe, a py-spy thread dump of
    the server (best effort), the server's /act response count for the repetition (did it answer the failed
    request?) and the policy log tail (last 200 lines, plus the last 200 non-access-log lines of the rep).
    Measurement only: nothing is sent to the policy or the engine until the failing repetition has ended, and the
    gate's verdict logic (champion_gate.py) does not read "diag".

Env contract (read at import time, on the local side; champion_gate.py sets every one):
    CG_PACK      pack root (engine/, runner/, checks/ are added to the image)
    CG_REPO      exported submission tree (git archive of the pinned commit)
    CG_WEIGHTS   downloaded HF snapshot (top-level .cache removed)
    CG_IMAGE     ghcr.io/lucasucal/rc-policy@sha256:...
    CG_GPU       "RTX-PRO-6000,L40S" (comma list = Modal GPU fallback order)
    CG_DIAG_SELFTEST_KILL_AT_STEP  test only (default off): SIGKILL the policy server before /act step N of every
                 rep, to exercise the on-error diagnostics (gives error:policy_crashed rows with "diag")
    CG_TASK_PACKS  optional task-pack dir for `rc_engine --task-packs` (stand-in tasks + profiles/eval.json, the
                 way the organisers mount the hidden packs and their private eval profile)

    modal run tools/champion_gate_modal.py --plan PLAN.json --act-budget-s 60 --out FILE.json
PLAN.json = {"slices": {"<name>": [{"task": id, "seed": n, "profile": "public"|"eval"}, ...], ...}}: one container
per slice, all in parallel.
"""
from __future__ import annotations

import collections
import json
import os
import re
import signal
import socket
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import modal

_PACK = os.environ.get("CG_PACK", "")
_REPO = os.environ.get("CG_REPO", "")
_WEIGHTS = os.environ.get("CG_WEIGHTS", "")
_IMAGE = os.environ.get("CG_IMAGE", "ghcr.io/lucasucal/rc-policy:missing-CG_IMAGE")
_TASK_PACKS = os.environ.get("CG_TASK_PACKS", "")
_SELFTEST_KILL_AT = int(os.environ.get("CG_DIAG_SELFTEST_KILL_AT_STEP", "0") or 0)  # test the on-error diag path
_GPU = [g.strip() for g in os.environ.get("CG_GPU", "RTX-PRO-6000,L40S").split(",") if g.strip()]

R_PACK, R_ART, R_TP = "/opt/rc-pack", "/opt/cg", "/opt/cg-task-packs"
ENGINE_PORT, POLICY_PORT = 8090, 8080
_IGN = ["**/__pycache__", "**/.venv", ".venv"]

app = modal.App("ghost-champion-gate")

img = (
    modal.Image.from_registry(_IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
    # GL loader libs for the engine renderer only (system packages; the policy's Python env is untouched).
    .run_commands("(command -v apt-get >/dev/null && apt-get update -qq && DEBIAN_FRONTEND=noninteractive "
                  "apt-get install -y -qq --no-install-recommends libegl1 libgl1 libglx-mesa0 libosmesa6 "
                  ">/dev/null && rm -rf /var/lib/apt/lists/*) || true")
    # py-spy for a thread dump of the policy server on error (own --target dir, best effort; not on the policy path).
    .run_commands("(python3 -m pip install -q --no-cache-dir --target /opt/cg-tools py-spy==0.3.14 >/dev/null 2>&1 "
                  "|| python -m pip install -q --no-cache-dir --target /opt/cg-tools py-spy==0.3.14 >/dev/null 2>&1) "
                  "|| true")
    .env({"PYTHONUNBUFFERED": "1", **({"CG_DIAG_SELFTEST_KILL_AT_STEP": str(_SELFTEST_KILL_AT)} if _SELFTEST_KILL_AT else {})})
)
if _PACK:
    img = (img.add_local_dir(f"{_PACK}/engine", f"{R_PACK}/engine", ignore=_IGN)
           .add_local_dir(f"{_PACK}/runner", f"{R_PACK}/runner", ignore=_IGN)
           .add_local_dir(f"{_PACK}/checks", f"{R_PACK}/checks", ignore=_IGN))
if _TASK_PACKS:
    img = img.add_local_dir(_TASK_PACKS, R_TP)
if _REPO and _WEIGHTS:
    img = img.add_local_dir(_REPO, f"{R_ART}/repo").add_local_dir(_WEIGHTS, f"{R_ART}/weights")


# ------------------------------------------------------------------------------------------------ helpers
def _gl_backend() -> str:
    probe = "import mujoco; c = mujoco.GLContext(64, 48); c.free()"
    for gl in ("egl", "osmesa"):
        r = subprocess.run([sys.executable, "-c", probe], env={**os.environ, "MUJOCO_GL": gl},
                           capture_output=True, text=True, timeout=120)
        if r.returncode == 0:
            return gl
    return "egl"


def _stop(p) -> None:
    if p is None or p.poll() is not None:
        return
    p.terminate()
    try:
        p.wait(timeout=20)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()


def _readonly(tree: Path) -> None:
    for p in [tree, *tree.rglob("*")]:
        if not p.is_symlink():
            mode = p.stat().st_mode
            p.chmod((mode | 0o444 | (0o111 if p.is_dir() else 0)) & ~0o222)


def _tree_rss(root_pid: int) -> int:
    """Summed VmRSS (bytes) of root_pid and all its descendants, from /proc."""
    kids: dict[int, list[int]] = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            stat = Path(f"/proc/{d}/stat").read_text()
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
            kids.setdefault(ppid, []).append(int(d))
        except (OSError, ValueError, IndexError):
            continue
    total, todo = 0, [root_pid]
    while todo:
        pid = todo.pop()
        todo += kids.get(pid, [])
        try:
            m = re.search(r"VmRSS:\s+(\d+) kB", Path(f"/proc/{pid}/status").read_text())
            total += int(m.group(1)) * 1024 if m else 0
        except OSError:
            continue
    return total


def _gpu_used() -> int | None:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        return sum(int(x) for x in r.stdout.split() if x.strip().isdigit()) * 1024 * 1024 if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


class MemSampler(threading.Thread):
    def __init__(self, pid: int, gpu_baseline: int | None):
        super().__init__(daemon=True)
        self.pid, self.base = pid, gpu_baseline
        self.peak_rss = 0
        self.peak_gpu = 0
        self.samples = 0
        self.ring: collections.deque = collections.deque(maxlen=240)  # (t_mono, rss, gpu) ~2 min, for error diag
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            rss = _tree_rss(self.pid)
            self.peak_rss = max(self.peak_rss, rss)
            g = _gpu_used()
            if g is not None:
                self.peak_gpu = max(self.peak_gpu, g)
            self.ring.append((time.monotonic(), rss, g))
            self.samples += 1
            self._halt.wait(0.5)

    def stop(self) -> dict:
        self._halt.set()
        gib = 1024 ** 3
        over = (self.peak_gpu - self.base) if self.base is not None else None
        return {"samples": self.samples, "policy_rss_gib": round(self.peak_rss / gib, 2),
                "gpu_used_peak_gib": round(self.peak_gpu / gib, 2),
                "gpu_baseline_gib": round(self.base / gib, 2) if self.base is not None else None,
                "gpu_over_baseline_gib": round(over / gib, 2) if over is not None else None,
                "combined_upper_gib": round((self.peak_rss + max(0, over or self.peak_gpu)) / gib, 2),
                "note": "policy RSS + GPU memory over the pre-start baseline; the GPU figure includes the engine's "
                        "renderer, so it is an upper bound on the policy's"}


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    import math
    return round(s[min(len(s), max(1, math.ceil(q / 100 * len(s)))) - 1], 1)


# ------------------------------------------------------------------------------------------------ error diagnostics
class Heartbeat(threading.Thread):
    """Replica-process stall detector: a 50 ms sleeper; any wake-up later than 250 ms is a gap (whole-sandbox CPU
    starvation / freeze shows here and in the policy at the same time)."""

    def __init__(self, period: float = 0.05, gap: float = 0.25):
        super().__init__(daemon=True)
        self.period, self.gap = period, gap
        self.gaps: collections.deque = collections.deque(maxlen=500)  # (t_mono_at_wake, gap_s)
        self._halt = threading.Event()

    def run(self) -> None:
        last = time.monotonic()
        while not self._halt.wait(self.period):
            now = time.monotonic()
            if now - last > self.gap:
                self.gaps.append((now, round(now - last, 3)))
            last = now

    def stop(self) -> None:
        self._halt.set()


def _read(path: str, limit: int = 20000) -> str | None:
    try:
        return Path(path).read_text(errors="replace")[:limit]
    except OSError:
        return None


def _proc_info(pid: int) -> dict:
    st = _read(f"/proc/{pid}/status") or ""
    keep = ("State", "Threads", "VmRSS", "VmHWM", "VmSize", "voluntary_ctxt_switches", "nonvoluntary_ctxt_switches",
            "SigPnd", "ShdPnd")
    info = {k: v.strip() for line in st.splitlines() if ":" in line
            for k, v in [line.split(":", 1)] if k in keep}
    info["wchan"] = _read(f"/proc/{pid}/wchan", 200)
    try:
        tids = os.listdir(f"/proc/{pid}/task")
        states: dict[str, int] = {}
        for t in tids:
            m = re.search(r"\)\s+(\S)", _read(f"/proc/{pid}/task/{t}/stat", 400) or "")
            if m:
                states[m.group(1)] = states.get(m.group(1), 0) + 1
        info["thread_states"] = states
    except OSError:
        pass
    return info


def _tcp_port(port: int) -> dict:
    """LISTEN socket queue (rx_queue of a LISTEN entry = connections waiting for accept()) + socket states."""
    names = {"01": "ESTABLISHED", "02": "SYN_SENT", "03": "SYN_RECV", "04": "FIN_WAIT1", "05": "FIN_WAIT2",
             "06": "TIME_WAIT", "07": "CLOSE", "08": "CLOSE_WAIT", "09": "LAST_ACK", "0A": "LISTEN", "0B": "CLOSING"}
    out: dict = {"states": {}, "listen": []}
    for f in ("/proc/net/tcp", "/proc/net/tcp6"):
        txt = _read(f, 2_000_000)
        if txt is None:
            out.setdefault("unreadable", []).append(f)
            continue
        for line in txt.splitlines()[1:]:
            parts = line.split()
            if len(parts) < 5:
                continue
            lport, rport = int(parts[1].rsplit(":", 1)[1], 16), int(parts[2].rsplit(":", 1)[1], 16)
            if port not in (lport, rport):
                continue
            stname = names.get(parts[3], parts[3])
            out["states"][stname] = out["states"].get(stname, 0) + 1
            if stname == "LISTEN":
                tx, rx = parts[4].split(":")
                out["listen"].append({"file": f, "accept_queue": int(rx, 16), "tx_queue": int(tx, 16)})
    return out


def _cgroup() -> dict:
    out = {}
    for f in ("/sys/fs/cgroup/cpu.stat", "/sys/fs/cgroup/memory.events", "/sys/fs/cgroup/memory.current",
              "/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/cpu/cpu.stat", "/sys/fs/cgroup/memory/memory.oom_control",
              "/sys/fs/cgroup/memory/memory.usage_in_bytes", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes",
              "/proc/pressure/cpu", "/proc/pressure/memory", "/proc/loadavg"):
        v = _read(f, 2000)
        if v is not None:
            out[f] = v.strip()
    return out


def _dmesg() -> dict:
    try:
        r = subprocess.run(["dmesg", "-T"], capture_output=True, text=True, timeout=10)
        lines = (r.stdout or "").splitlines()
        # gVisor's dmesg is a fixed set of joke boot lines ("Politicking the oom killer..."): match real kernel text only
        return {"rc": r.returncode, "oom_lines": [x for x in lines if re.search(r"killed process|out of memory|oom-kill|"
                                                                              r"oom_reaper|segfault at|general protection",
                                                                              x, re.I)][-40:],
                "tail": lines[-15:], "stderr": (r.stderr or "")[-300:]}
    except (OSError, subprocess.SubprocessError) as e:
        return {"error": f"{type(e).__name__}: {e}"[:300]}


def _probe(port: int) -> dict:
    """AFTER the failing rep only: a raw TCP connect and a GET /healthz, timed."""
    out: dict = {}
    t = time.monotonic()
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=10):
            pass
        out["connect_ms"] = round((time.monotonic() - t) * 1000, 1)
    except OSError as e:
        out["connect_error"] = f"{type(e).__name__}: {e}"[:200]
        out["connect_ms"] = round((time.monotonic() - t) * 1000, 1)
    t = time.monotonic()
    try:
        import httpx
        r = httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=10)
        out["healthz"] = {"status": r.status_code, "ms": round((time.monotonic() - t) * 1000, 1)}
    except Exception as e:  # noqa: BLE001
        out["healthz"] = {"error": f"{type(e).__name__}: {e}"[:200], "ms": round((time.monotonic() - t) * 1000, 1)}
    return out


def _pyspy(pid: int) -> str | None:
    exe = next((x for x in ("/opt/cg-tools/bin/py-spy", shutil.which("py-spy") or "") if x and os.path.exists(x)), None)
    if not exe:
        return None
    try:
        # as the server's own uid (root -> uid 10001 is refused under gVisor: /proc/<pid>/exe permission denied)
        as_user = {"user": 10001, "group": 10001, "extra_groups": []} if os.getuid() == 0 else {}
        r = subprocess.run([exe, "dump", "--pid", str(pid), "--nonblocking"], capture_output=True, text=True,
                           timeout=30, **as_user)
        return (r.stdout + r.stderr)[-12000:]
    except (OSError, subprocess.SubprocessError) as e:
        return f"py-spy failed: {type(e).__name__}: {e}"[:300]


_ACCESS = re.compile(r'^\[rc_runtime\] \S+ "(?:POST /act|GET /(?:healthz|readyz)) HTTP/1\.[01]" \d+ -$')


def _log_since(path: str, offset: int) -> list[str]:
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            return f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return []


def _exit_text(rc: int | None) -> str | None:
    if rc is None:
        return None
    if rc < 0:
        try:
            return f"killed by signal {-rc} ({signal.Signals(-rc).name})"
        except ValueError:
            return f"killed by signal {-rc}"
    return f"exited rc={rc}" + (" (128+signal: likely killed)" if rc > 128 else "")


def failure_diag(*, policy_p, mem: "MemSampler", hb: Heartbeat, failures: list, acts: collections.deque,
                 steps: collections.deque, rep_t0: float, log_offset: int, row: dict, exc_text: str | None = None,
                 port: int = 8080) -> dict:
    """Everything we can see about an error rep, collected right after run_episode returned."""
    t_diag = time.monotonic()
    d: dict = {"t_since_rep_start_s": round(t_diag - rep_t0, 2), "runner_exception": exc_text}
    rc = policy_p.poll()
    d["policy_server"] = {"alive": rc is None, "returncode": rc, "exit": _exit_text(rc), "pid": policy_p.pid,
                          "proc": _proc_info(policy_p.pid) if rc is None else None}
    mine = [f for f in failures if f["t"] >= rep_t0]
    d["act_failures"] = mine[-5:]
    t_fail = mine[-1]["t"] if mine else t_diag
    d["t_fail_since_rep_start_s"] = round(t_fail - rep_t0, 2)
    d["last_acts"] = [{"dt_s": round(t - t_fail, 3), "ms": ms, "step": st, "ok": ok}
                      for (t, ms, st, ok) in list(acts)[-15:] if t >= rep_t0]
    d["last_engine_steps"] = [{"dt_s": round(t - t_fail, 3), "ms": ms} for (t, ms) in list(steps)[-15:] if t >= rep_t0]
    d["memory_around_failure"] = [{"dt_s": round(t - t_fail, 1), "policy_rss_gib": round(r / 1024 ** 3, 3),
                                   "gpu_used_gib": round(g / 1024 ** 3, 3) if g is not None else None}
                                  for (t, r, g) in list(mem.ring) if abs(t - t_fail) <= 15.0]
    d["replica_stall_gaps"] = [{"dt_s": round(t - t_fail, 2), "gap_s": g} for (t, g) in list(hb.gaps) if t >= rep_t0]
    d["tcp_port"] = _tcp_port(port)
    d["cgroup"] = _cgroup()
    d["dmesg"] = _dmesg()
    time.sleep(1.0)  # let a late handler thread finish and log
    lines = _log_since("/tmp/policy.log", log_offset)
    acts_logged = sum(1 for x in lines if '"POST /act HTTP/1.1" 200' in x or '"POST /act HTTP/1.0" 200' in x)
    d["server_act_responses_logged_this_rep"] = acts_logged
    d["runner_acts_ok_this_rep"] = len([1 for a in acts if a[0] >= rep_t0 and a[3]])
    d["server_answered_failed_request"] = (acts_logged > d["runner_acts_ok_this_rep"]) if mine else None
    d["probe_after"] = _probe(port) if rc is None else None
    d["pyspy_dump"] = _pyspy(policy_p.pid) if rc is None else None
    full = Path("/tmp/policy.log").read_text(errors="replace").splitlines()
    d["policy_log_tail"] = full[-200:]
    d["policy_log_rep_non_access"] = [x for x in lines if not _ACCESS.match(x)][-200:]
    d["engine_log_tail"] = (_read("/tmp/engine.log", 10_000_000) or "").splitlines()[-60:]
    d["collect_s"] = round(time.monotonic() - t_diag, 2)
    return d


# ------------------------------------------------------------------------------------------------ replica
@app.function(image=img, gpu=_GPU, cpu=8.0, memory=65536, timeout=3600)
def replica(plan: list, act_budget_s: float = 60.0, warmup_acts: int = 3, act_timeout: float = 10.0,
            task_packs: bool = False) -> dict:
    """plan = [{"task": id, "seed": n, "profile": "public"|"eval"}, ...], run in order on one engine + policy."""
    sys.path[:0] = [f"{R_PACK}/runner", f"{R_PACK}/checks/rc_checks"]
    out: dict = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rows": [], "errors": []}
    try:
        import torch
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception as e:  # noqa: BLE001
        out["gpu"] = f"ERR {e}"
    try:
        import mujoco
        out["mujoco"] = mujoco.__version__
    except Exception as e:  # noqa: BLE001
        out["mujoco"] = f"ERR {e}"

    from rc_runner import launch

    sub, wts = Path("/submission"), Path("/weights")
    for src, dst in ((Path(f"{R_ART}/repo"), sub), (Path(f"{R_ART}/weights"), wts)):
        if not src.is_dir():
            out["errors"].append(f"artifact dir missing in container: {src}")
            return out
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns(".git"))
    shutil.rmtree(wts / ".cache", ignore_errors=True)  # the runner excludes the top-level .cache/
    try:
        out["finalize_removed"] = [str(x) for x in launch.finalize_submission_tree(sub)]
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"finalize_submission_tree failed: {e}")
        return out
    launch.make_world_readable(wts)
    _readonly(sub)
    _readonly(wts)
    scratch = Path("/scratch")
    scratch.mkdir(exist_ok=True)
    for d in ("home", "hf/hub", "xdg", "triton", "inductor", "jax", "cuda", "numba", "mpl", "tmp", "pycache"):
        (scratch / d).mkdir(parents=True, exist_ok=True)
    for p in [scratch, *scratch.rglob("*")]:
        p.chmod(0o1777)

    run_as = {"user": 10001, "group": 10001, "extra_groups": []} if os.getuid() == 0 else {}
    out["policy_uid"] = 10001 if run_as else os.getuid()
    base_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    pol_env = {**base_env, **dict(launch.POLICY_ENV)}

    t0 = time.time()
    sc = subprocess.run([sys.executable, "-I", "-m", "rc_runtime", "--selfcheck", "--submission", str(sub)],
                        capture_output=True, text=True, env=pol_env, timeout=900, **run_as)
    out["selfcheck"] = {"rc": sc.returncode, "s": round(time.time() - t0, 1), "tail": (sc.stdout + sc.stderr)[-3000:]}

    gpu_base = _gpu_used()
    gl = os.environ.get("MUJOCO_GL") or _gl_backend()
    out["mujoco_gl"] = gl
    eng_env = {**base_env, "MUJOCO_GL": gl, "RC_EMBODIMENT": "ur12e_robotiq_2f140", "PYTHONPATH": f"{R_PACK}/engine"}
    eng_log = open("/tmp/engine.log", "w")
    tasks = ",".join(dict.fromkeys(x["task"] for x in plan))
    engine_p = subprocess.Popen([sys.executable, "-m", "rc_engine", "--host", "127.0.0.1", "--port", str(ENGINE_PORT),
                                 "--tasks", tasks] + (["--task-packs", R_TP] if task_packs else []),
                                cwd=f"{R_PACK}/engine", env=eng_env, stdout=eng_log, stderr=subprocess.STDOUT)
    pol_log = open("/tmp/policy.log", "w")
    t_pol = time.monotonic()
    policy_p = subprocess.Popen([sys.executable, "-m", "rc_runtime", "--submission", str(sub), "--port",
                                 str(POLICY_PORT)], cwd="/scratch", env=pol_env, stdout=pol_log,
                                stderr=subprocess.STDOUT, **run_as)
    mem = MemSampler(policy_p.pid, gpu_base)
    mem.start()

    from rc_runner import practice as P
    from rc_runner.engine_client import EngineClient
    from rc_runner.episode import EpisodeSettings, run_episode
    from rc_runner.errors import EngineInfraError
    from rc_runner.judged_plan import engine_options
    from rc_runner.policy_client import PolicyClient
    from rc_runner.scoring import aggregate, hidden_labels_for, task_labels

    stops: list[dict] = []
    eng_steps: collections.deque = collections.deque(maxlen=64)  # (t_mono_end, ms)
    act_calls: collections.deque = collections.deque(maxlen=4096)  # (t_mono_end, ms, step, ok)
    act_failures: list[dict] = []
    hb = Heartbeat()
    hb.start()

    class _Engine(EngineClient):
        def step(self, *a, **kw):  # type: ignore[override]
            t = time.monotonic()
            data = super().step(*a, **kw)
            eng_steps.append((time.monotonic(), round((time.monotonic() - t) * 1000, 1)))
            ps = (data.get("info") or {}).get("protective_stop")
            if isinstance(ps, dict):
                stops.append(dict(ps))
            return data

    from rc_runner.policy_client import PolicyFailure

    class _Policy(PolicyClient):
        """Measurement only: same request, same timeouts; remembers the failed attempts' exception text."""

        def act(self, body, **kw):  # type: ignore[override]
            t, step, inner = time.monotonic(), kw.get("step"), kw.get("record")
            seen: list[dict] = []

            def rec(item):
                if "error" in item:
                    seen.append({"error": str(item.get("error"))[:600],
                                 "t_since_call_s": round(time.monotonic() - t, 3)})
                if inner:
                    inner(item)
            kw["record"] = rec
            if _SELFTEST_KILL_AT and step == _SELFTEST_KILL_AT and policy_p.poll() is None:
                policy_p.send_signal(signal.SIGKILL)  # diag self-test only (CG_DIAG_SELFTEST_KILL_AT_STEP, off)
                policy_p.wait(timeout=10)
            try:
                res = super().act(body, **kw)
            except PolicyFailure as f:
                now = time.monotonic()
                act_calls.append((now, round((now - t) * 1000, 1), step, False))
                act_failures.append({"t": now, "step": step, "code": f.code, "message": f.message,
                                     "attempts": list(f.attempts), "attempt_errors": seen,
                                     "call_s": round(now - t, 3), "timeout_s": kw.get("timeout"),
                                     "policy_alive_at_raise": policy_p.poll() is None})
                raise
            now = time.monotonic()
            act_calls.append((now, round((now - t) * 1000, 1), step, True))
            return res

    engine = _Engine(f"http://127.0.0.1:{ENGINE_PORT}")
    policy = _Policy(f"http://127.0.0.1:{POLICY_PORT}", act_timeout=act_timeout, connect_timeout=5.0,
                     retries=0, container_alive=lambda: policy_p.poll() is None)

    def _diag(row: dict, t_rep: float, off: int, exc_text: str | None = None) -> None:
        try:
            row["diag"] = failure_diag(policy_p=policy_p, mem=mem, hb=hb, failures=act_failures, acts=act_calls,
                                       steps=eng_steps, rep_t0=t_rep, log_offset=off, row=row, exc_text=exc_text,
                                       port=POLICY_PORT)
            d = row["diag"]
            print(f"[gate] DIAG {row.get('task')} seed {row.get('seed')} {row.get('failure_code')}: "
                  f"server {d['policy_server']['exit'] or 'alive'}; attempts "
                  f"{[a.get('attempt_errors') for a in d['act_failures']]}; answered="
                  f"{d['server_answered_failed_request']}; stalls {d['replica_stall_gaps'][-3:]}; "
                  f"probe {d['probe_after']}", flush=True)
        except Exception as e:  # noqa: BLE001 - diagnostics never break the gate
            row["diag"] = {"diag_error": f"{type(e).__name__}: {e}"[:500], "tb": traceback.format_exc()[-2000:]}
    all_ms: list[float] = []
    try:
        P.wait_for_engine(engine, 600.0, f"http://127.0.0.1:{ENGINE_PORT}")
        schema_version, eng_tasks = engine.tasks()
        out["engine_schema_version"] = schema_version
        out["engine_tasks"] = sorted(t["task_id"] for t in eng_tasks)
        by_id = {t["task_id"]: t for t in eng_tasks}
        task_list = [by_id[k] for k in dict.fromkeys(x["task"] for x in plan)]
        try:
            out["startup"] = P.startup_and_warmup(engine, policy, task_id=task_list[0]["task_id"], acts=warmup_acts,
                                                  ready_timeout=1200.0, alive=lambda: policy_p.poll() is None,
                                                  started=t_pol)
        except P.StartupFailure as exc:
            out["startup_failure"] = {"code": exc.code, "message": exc.message}
            raise
        settings = EpisodeSettings(episode_timeout=act_budget_s, judged=True, max_steps=None,
                                   camera_configuration="three_view")
        out["settings"] = {"act_budget_s": act_budget_s, "judged": True, "step_limit_seconds":
                           settings.step_limit_seconds, "act_timeout": act_timeout, "schema_version": schema_version}
        labels = task_labels(task_list, alias_hidden=False)
        results, ordinal = [], 0
        for item in plan:
            task, seed, prof = by_id[item["task"]], int(item["seed"]), item.get("profile", "public")
            ordinal += 1
            t1 = time.monotonic()
            log_off = os.path.getsize("/tmp/policy.log")
            stops.clear()
            try:
                r = run_episode(engine=engine, policy=policy, task=task, label=labels[task["task_id"]], seed=seed,
                                ordinal=ordinal, settings=settings, schema_version=schema_version,
                                episode_options=engine_options({"profile": prof}))
            except EngineInfraError as exc:
                out["errors"].append(f"engine infra error {task['task_id']} seed {seed}: {exc}")
                erow = {"task": task["task_id"], "seed": seed, "profile": prof, "failure_code": "engine_infra_error",
                        "message": str(exc)[:300]}
                _diag(erow, t1, log_off, exc_text=f"{type(exc).__name__}: {exc}"[:2000])
                out["rows"].append(erow)
                continue
            results.append(r)
            all_ms += [float(x) for x in r.act_ms if isinstance(x, (int, float))]
            row = {"task": r.task_id, "seed": r.seed, "profile": prof, "success": r.success, "score": r.score,
                   "doneness": r.doneness, "speed": r.speed, "quality": r.quality,
                   "quality_limit": r.quality_limit, "steps": r.steps, "completed": r.completed,
                   "end_reason": r.end_reason, "failure_code": r.failure_code, "message": (r.message or "")[:300],
                   "protective_stop": stops[0] if stops else None,
                   "held": dict(r.held), "clamps": {k: dict(v) for k, v in r.clamps.items()},
                   "act": {**P.act_timing(r.act_ms), "max_ms": round(max(r.act_ms), 1) if r.act_ms else None},
                   "safety_peaks": dict(r.safety_peaks), "wall_s": round(time.monotonic() - t1, 1)}
            print(f"[gate] rep {ordinal} {json.dumps(row, default=str)}", flush=True)
            if r.failure_code:
                row["failure_reason"] = getattr(r, "failure_reason", None)
                _diag(row, t1, log_off, exc_text=f"{r.failure_code}: {r.message}"[:2000])
            out["rows"].append(row)
            if policy_p.poll() is not None:
                out["errors"].append(f"policy server exited rc={policy_p.returncode} after rep {ordinal}")
                break
        try:  # the runner's own aggregate (informational; the gate scores slices itself)
            agg = aggregate(results, [labels[t["task_id"]] for t in task_list],
                            hidden_labels=hidden_labels_for(task_list, labels))
            out["score"] = agg.score()
            out["agg_failure"] = agg.failure_message if agg.failure_code else None
        except Exception as exc:  # noqa: BLE001
            out["score"] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    except BaseException as exc:  # noqa: BLE001 - record, never hide
        out["errors"].append(f"{type(exc).__name__}: {exc}"[:2000])
        out["traceback"] = traceback.format_exc()[-4000:]
        if "_diag" in locals():
            out["diag"] = {}
            _diag(out["diag"], t_pol, 0, exc_text=f"{type(exc).__name__}: {exc}"[:2000])
    finally:
        if "hb" in locals():
            hb.stop()
        out["memory"] = mem.stop()
        engine.close()
        policy.close()
        out["policy_rc"] = policy_p.poll()
        _stop(policy_p)
        _stop(engine_p)
        pol_log.close()
        eng_log.close()
    out["act_overall"] = {"calls": len(all_ms), "p50_ms": _pct(all_ms, 50), "p95_ms": _pct(all_ms, 95),
                          "max_ms": round(max(all_ms), 1) if all_ms else None}
    out["policy_log_tail"] = Path("/tmp/policy.log").read_text(errors="replace")[-60_000:]
    out["engine_log_tail"] = Path("/tmp/engine.log").read_text(errors="replace")[-6000:]
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return out


@app.local_entrypoint()
def main(plan: str = "", act_budget_s: float = 60.0, warmup_acts: int = 3, out: str = ""):
    if not (_PACK and _REPO and _WEIGHTS and _IMAGE.startswith("ghcr.io/")):
        raise SystemExit("set CG_PACK, CG_REPO, CG_WEIGHTS, CG_IMAGE (tools/champion_gate.py does)")
    slices = json.loads(Path(plan).read_text())["slices"]
    calls = {}
    for name, items in slices.items():
        calls[name] = replica.spawn(plan=items, act_budget_s=act_budget_s, warmup_acts=warmup_acts,
                                    task_packs=bool(_TASK_PACKS))
    res: dict = {"slices": {}}
    for name, c in calls.items():
        try:
            res["slices"][name] = c.get()
        except Exception as e:  # noqa: BLE001 - a crashed container is a NO-GO, never a missing key
            res["slices"][name] = {"rows": [], "errors": [f"slice {name} container failed: {type(e).__name__}: {e}"]}
    text = json.dumps(res, indent=1, default=str)
    if out:
        Path(out).write_text(text + "\n")
        print(f"[gate] wrote {out}")
    else:
        print(text)
