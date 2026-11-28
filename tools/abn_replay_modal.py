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

Env contract (read at import time, on the local side; champion_gate.py sets every one):
    CG_PACK      pack root (engine/, runner/, checks/ are added to the image)
    CG_REPO      exported submission tree (git archive of the pinned commit)
    CG_WEIGHTS   downloaded HF snapshot (top-level .cache removed)
    CG_IMAGE     ghcr.io/lucasucal/rc-policy@sha256:...
    CG_GPU       "RTX-PRO-6000,L40S" (comma list = Modal GPU fallback order)
    CG_TASK_PACKS  optional task-pack dir for `rc_engine --task-packs` (stand-in tasks + profiles/eval.json, the
                 way the organisers mount the hidden packs and their private eval profile)

    modal run tools/champion_gate_modal.py --plan PLAN.json --act-budget-s 60 --out FILE.json
PLAN.json = {"slices": {"<name>": [{"task": id, "seed": n, "profile": "public"|"eval"}, ...], ...}}: one container
per slice, all in parallel.
"""
from __future__ import annotations

import json
import os
import re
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
_GPU = [g.strip() for g in os.environ.get("CG_GPU", "RTX-PRO-6000,L40S").split(",") if g.strip()]

R_PACK, R_ART, R_TP = "/opt/rc-pack", "/opt/cg", "/opt/cg-task-packs"
ENGINE_PORT, POLICY_PORT = 8090, 8080
_IGN = ["**/__pycache__", "**/.venv", ".venv"]

app = modal.App(os.environ.get("CG_APP", "alex-abn-ends"))

img = (
    modal.Image.from_registry(_IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
    # GL loader libs for the engine renderer only (system packages; the policy's Python env is untouched).
    .run_commands("(command -v apt-get >/dev/null && apt-get update -qq && DEBIAN_FRONTEND=noninteractive "
                  "apt-get install -y -qq --no-install-recommends libegl1 libgl1 libglx-mesa0 libosmesa6 "
                  ">/dev/null && rm -rf /var/lib/apt/lists/*) || true")
    .env({"PYTHONUNBUFFERED": "1"})
)
if _PACK:
    img = (img.add_local_dir(f"{_PACK}/engine", f"{R_PACK}/engine", ignore=_IGN)
           .add_local_dir(f"{_PACK}/runner", f"{R_PACK}/runner", ignore=_IGN)
           .add_local_dir(f"{_PACK}/checks", f"{R_PACK}/checks", ignore=_IGN))
if _TASK_PACKS:
    img = img.add_local_dir(_TASK_PACKS, R_TP)
if _REPO and _WEIGHTS:
    img = img.add_local_dir(_REPO, f"{R_ART}/arms", ignore=_IGN).add_local_dir(_WEIGHTS, f"{R_ART}/weights")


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
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            self.peak_rss = max(self.peak_rss, _tree_rss(self.pid))
            g = _gpu_used()
            if g is not None:
                self.peak_gpu = max(self.peak_gpu, g)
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


# ------------------------------------------------------------------------------------------------ replica
@app.function(image=img, gpu=(_GPU or None), cpu=float(os.environ.get("CG_CPU", "24")), memory=int(os.environ.get("CG_MEM", "98304")), timeout=5400)
def replica(plan: list, act_budget_s: float = 60.0, warmup_acts: int = 3, act_timeout: float = 10.0,
            task_packs: bool = False, arms: list | None = None) -> dict:
    res = {"arms": {}}
    rt_src = None
    try:
        import rc_runtime, io, tarfile, base64
        d = Path(rc_runtime.__file__).parent
        bio = io.BytesIO()
        with tarfile.open(fileobj=bio, mode="w:gz") as tf:
            tf.add(str(d), arcname="rc_runtime", filter=lambda ti: None if "__pycache__" in ti.name else ti)
        rt_src = base64.b64encode(bio.getvalue()).decode()
    except Exception as e:  # noqa: BLE001
        rt_src = f"ERR {e!r}"
    res["rc_runtime_tgz_b64"] = rt_src
    sys.path[:0] = [f"{R_PACK}/runner", f"{R_PACK}/checks/rc_checks"]
    import concurrent.futures as cf
    arms = arms or ["repo"]
    with cf.ThreadPoolExecutor(len(arms)) as ex:   # all arms at once: same container, same time, own engine+policy
        futs = {a: ex.submit(_replica_arm, plan, act_budget_s, warmup_acts, act_timeout, task_packs, a, i)
                for i, a in enumerate(arms)}
        for a, f in futs.items():
            try:
                res["arms"][a] = f.result()
            except Exception as e:  # noqa: BLE001
                res["arms"][a] = {"rows": [], "errors": [f"arm crashed: {e!r}"], "traceback": traceback.format_exc()}
    return res


def _replica_arm(plan, act_budget_s, warmup_acts, act_timeout, task_packs, arm, idx=0) -> dict:
    ENGINE_PORT, POLICY_PORT = 8090 + idx, 8180 + idx
    SCR = f"/scratch{idx}"
    LOGE, LOGP = f"/tmp/engine{idx}.log", f"/tmp/policy{idx}.log"
    """plan = [{"task": id, "seed": n, "profile": "public"|"eval"}, ...], run in order on one engine + policy."""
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

    sub, wts = Path(f"/submission{idx}"), Path(f"/weights{idx}")
    for src, dst in ((Path(f"{R_ART}/arms/{arm.split('@')[0]}"), sub), (Path(f"{R_ART}/weights"), wts)):
        if not src.is_dir():
            out["errors"].append(f"artifact dir missing in container: {src}")
            return out
        if dst.exists():
            subprocess.run(["chmod", "-R", "u+w", str(dst)], check=False)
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
    scratch = Path(SCR)
    if scratch.exists():
        shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(exist_ok=True)
    for d in ("home", "hf/hub", "xdg", "triton", "inductor", "jax", "cuda", "numba", "mpl", "tmp", "pycache"):
        (scratch / d).mkdir(parents=True, exist_ok=True)
    for p in [scratch, *scratch.rglob("*")]:
        p.chmod(0o1777)

    run_as = {"user": 10001, "group": 10001, "extra_groups": []} if os.getuid() == 0 else {}
    out["policy_uid"] = 10001 if run_as else os.getuid()
    base_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    pol_env = {**base_env, **{k: v.replace("/scratch", SCR).replace("/weights", str(wts)).replace("/submission", str(sub))
                              for k, v in launch.POLICY_ENV}}
    tls = arm.endswith("@tls")
    ssl_ctx = None
    if tls:
        import ssl
        td = scratch / "tls"
        td.mkdir(exist_ok=True)
        r = subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2", "-subj",
                            "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1", "-keyout", str(td / "key.pem"),
                            "-out", str(td / "cert.pem")], capture_output=True, text=True)
        if r.returncode != 0:
            try:
                from cryptography import x509  # noqa: F401
            except Exception:
                pass
            out["errors"].append(f"openssl failed: {r.stderr[-300:]}")
            return out
        for f in td.iterdir():
            f.chmod(0o644)
        pol_env["RC_POLICY_TLS_CERT"], pol_env["RC_POLICY_TLS_KEY"] = str(td / "cert.pem"), str(td / "key.pem")
        ssl_ctx = ssl.create_default_context(cafile=str(td / "cert.pem"))
        ssl_ctx.check_hostname = False
        out["tls"] = True

    t0 = time.time()
    sc = subprocess.run([sys.executable, "-I", "-m", "rc_runtime", "--selfcheck", "--submission", str(sub)],
                        capture_output=True, text=True, env=pol_env, timeout=900, **run_as)
    out["selfcheck"] = {"rc": sc.returncode, "s": round(time.time() - t0, 1), "tail": (sc.stdout + sc.stderr)[-3000:]}

    gpu_base = _gpu_used()
    gl = os.environ.get("MUJOCO_GL") or _gl_backend()
    out["mujoco_gl"] = gl
    eng_env = {**base_env, "MUJOCO_GL": gl, "RC_EMBODIMENT": "ur12e_robotiq_2f140", "PYTHONPATH": f"{R_PACK}/engine"}
    eng_log = open(LOGE, "w")
    tasks = ",".join(dict.fromkeys(x["task"] for x in plan))
    engine_p = subprocess.Popen([sys.executable, "-m", "rc_engine", "--host", "127.0.0.1", "--port", str(ENGINE_PORT),
                                 "--tasks", tasks] + (["--task-packs", R_TP] if task_packs else []),
                                cwd=f"{R_PACK}/engine", env=eng_env, stdout=eng_log, stderr=subprocess.STDOUT)
    pol_log = open(LOGP, "w")
    t_pol = time.monotonic()
    policy_p = subprocess.Popen([sys.executable, "-m", "rc_runtime", "--submission", str(sub), "--port",
                                 str(POLICY_PORT)], cwd=SCR, env=pol_env, stdout=pol_log,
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

    class _Engine(EngineClient):
        def step(self, *a, **kw):  # type: ignore[override]
            data = super().step(*a, **kw)
            ps = (data.get("info") or {}).get("protective_stop")
            if isinstance(ps, dict):
                stops.append(dict(ps))
            return data

    engine = _Engine(f"http://127.0.0.1:{ENGINE_PORT}")
    import httpx
    policy = PolicyClient(f"{'https' if tls else 'http'}://127.0.0.1:{POLICY_PORT}", act_timeout=act_timeout,
                          connect_timeout=5.0, transport=httpx.HTTPTransport(verify=ssl_ctx) if tls else None,
                          retries=0, container_alive=lambda: policy_p.poll() is None)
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
            stops.clear()
            for f in (f"{SCR}/cg_cur.json",):
                try:
                    os.remove(f)
                except OSError:
                    pass
            try:
                r = run_episode(engine=engine, policy=policy, task=task, label=labels[task["task_id"]], seed=seed,
                                ordinal=ordinal, settings=settings, schema_version=schema_version,
                                episode_options=engine_options({"profile": prof}))
            except EngineInfraError as exc:
                out["errors"].append(f"engine infra error {task['task_id']} seed {seed}: {exc}")
                out["rows"].append({"task": task["task_id"], "seed": seed, "profile": prof,
                                    "failure_code": "engine_infra_error",
                                    "message": str(exc)[:300]})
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
                   "safety_peaks": dict(r.safety_peaks), "wall_s": round(time.monotonic() - t1, 1),
                   "top_act": sorted(((round(float(v), 1), i) for i, v in enumerate(r.act_ms)), reverse=True)[:5],
                   "policy_seconds": round(float(getattr(r, "policy_seconds", 0.0) or 0.0), 2), "arm": arm,
                   "gpu": out.get("gpu")}
            try:
                row["probe"] = json.loads(Path(f"{SCR}/cg_cur.json").read_text())
            except Exception as e:  # noqa: BLE001
                row["probe"] = {"err": repr(e)}
            out["rows"].append(row)
            _pb = row.get("probe") or {}
            _ev = " | ".join(e for e in (_pb.get("events") or []) if any(k in e for k in ("skipped", "skipping ahead", "touch reads", "skill error", "orient search")))[:400]
            print(f"[probe] {arm} {r.task_id} {r.seed} goals={_pb.get('goals')} lean={_pb.get('lean')} comp={round(_pb.get('compute') or 0, 1)} "
                  f"max_s={round(_pb.get('max_s') or 0, 2)}@{_pb.get('max_step')} slow1={_pb.get('n_slow1')} cstarts={_pb.get('ctrl_starts')} notes={str(_pb.get('plan_notes'))[:150]} ev={_ev}", flush=True)
            print(f"[probe2] {arm} {r.task_id} {r.seed} " + " ".join(f"{k}={(round(_pb[k], 3) if isinstance(_pb.get(k), float) else _pb.get(k))}" for k in ("gil_call_max", "gil_idle_max", "gil_n01", "gil_n1", "pre_max", "pre_acc_max", "pre_n05", "threads_max", "threads_slow_max", "py_threads", "cpu_count", "affinity", "torch_threads", "gc_max", "gc_n2", "srv_patch")) + f" names={_pb.get('thread_names')}", flush=True)
            print(f"[gate] {arm} rep {ordinal} {r.task_id} {r.seed} {prof} score={r.score} end={r.end_reason} "
                  f"fc={r.failure_code} steps={r.steps} max_ms={row['act'].get('max_ms')} tot={row['act'].get('total_s')}", flush=True)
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
    finally:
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
    _pl = Path(LOGP).read_text(errors="replace")
    out["policy_log_tail"] = _pl[-60_000:]
    out["policy_log_head"] = _pl[:8000]
    out["policy_log_exc"] = [ln for ln in _pl.splitlines() if "Traceback" in ln or "Error" in ln or "Exception" in ln][:200]
    out["engine_log_tail"] = Path(LOGE).read_text(errors="replace")[-6000:]
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return out


def _rot(xs, k):
    k = k % max(1, len(xs))
    return xs[k:] + xs[:k]


@app.local_entrypoint()
def main(plan: str = "", act_budget_s: float = 60.0, warmup_acts: int = 3, out: str = ""):
    if not (_PACK and _REPO and _WEIGHTS and _IMAGE.startswith("ghcr.io/")):
        raise SystemExit("set CG_PACK, CG_REPO, CG_WEIGHTS, CG_IMAGE (tools/champion_gate.py does)")
    slices = json.loads(Path(plan).read_text())["slices"]
    calls = {}
    for name, items in slices.items():
        calls[name] = replica.spawn(plan=items, act_budget_s=act_budget_s, warmup_acts=warmup_acts,
                                    task_packs=bool(_TASK_PACKS), arms=_rot([a for a in os.environ.get("CG_ARMS", "repo").split(",") if a], len(calls)))
    res: dict = {"slices": {}}
    for name, c in calls.items():
        try:
            res["slices"][name] = c.get()
            Path(f"{out}.{name}.json").write_text(json.dumps(res["slices"][name], default=str))
        except Exception as e:  # noqa: BLE001 - a crashed container is a NO-GO, never a missing key
            res["slices"][name] = {"rows": [], "errors": [f"slice {name} container failed: {type(e).__name__}: {e}"]}
    text = json.dumps(res, indent=1, default=str)
    if out:
        Path(out).write_text(text + "\n")
        print(f"[gate] wrote {out}")
    else:
        print(text)
