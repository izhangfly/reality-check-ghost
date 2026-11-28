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
    CG_GPU       "RTX-PRO-6000" (the judging GPU, the default). A comma list adds Modal fallbacks, but rows from
                 another GPU differ from judged ones (8/16 public rows differed L40S vs RTX PRO 6000 on the same
                 artifact and seeds), so champion_gate.py turns any such run into a NON-JUDGED verdict
    CG_APP_NAME  optional Modal app name (default ghost-champion-gate); give each agent its own
    CG_TASK_PACKS  optional task-pack dir for `rc_engine --task-packs` (stand-in tasks + profiles/eval.json, the
                 way the organisers mount the hidden packs and their private eval profile)

    modal run tools/champion_gate_modal.py --plan PLAN.json --act-budget-s 60 --out FILE.json
PLAN.json = {"slices": {"<name>": [{"task": id, "seed": n, "profile": "public"|"eval"}, ...], ...}}: every slice is
spawned at once, each in its OWN single-use container (fresh engine + policy, the way the judged runner restarts the
policy before each task; no warm container reuse between slices). champion_gate.build_plan makes one slice per task.
"""
from __future__ import annotations

import dataclasses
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
_GPU = [g.strip() for g in os.environ.get("CG_GPU", "RTX-PRO-6000").split(",") if g.strip()]
_APP = os.environ.get("CG_APP_NAME", "") or "ghost-champion-gate"

R_PACK, R_ART, R_TP = "/opt/rc-pack", "/opt/cg", "/opt/cg-task-packs"
ENGINE_PORT, POLICY_PORT = 8090, 8080
_IGN = ["**/__pycache__", "**/.venv", ".venv"]

app = modal.App(_APP)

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


def _gpu_query() -> tuple[int | None, float | None]:
    """(GPU memory used in bytes, GPU utilisation %) from nvidia-smi; (None, None) without a GPU."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        if r.returncode != 0:
            return None, None
        mem, util = 0, []
        for line in r.stdout.strip().splitlines():
            a, b = (x.strip() for x in line.split(",")[:2])
            mem += int(a) if a.isdigit() else 0
            if b.isdigit():
                util.append(float(b))
        return mem * 1024 * 1024, (sum(util) / len(util) if util else None)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None, None


def _gpu_used() -> int | None:
    return _gpu_query()[0]


class MemSampler(threading.Thread):
    def __init__(self, pid: int, gpu_baseline: int | None):
        super().__init__(daemon=True)
        self.pid, self.base = pid, gpu_baseline
        self.peak_rss = 0
        self.peak_gpu = 0
        self.samples = 0
        self.util: list[float] = []
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            self.peak_rss = max(self.peak_rss, _tree_rss(self.pid))
            g, u = _gpu_query()
            if g is not None:
                self.peak_gpu = max(self.peak_gpu, g)
            if u is not None:
                self.util.append(u)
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
                "gpu_util_mean_pct": round(sum(self.util) / len(self.util), 1) if self.util else None,
                "gpu_util_max_pct": max(self.util) if self.util else None,
                "note": "policy RSS + GPU memory over the pre-start baseline; the GPU figure includes the engine's "
                        "renderer, so it is an upper bound on the policy's"}


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    import math
    return round(s[min(len(s), max(1, math.ceil(q / 100 * len(s)))) - 1], 1)


# ------------------------------------------------------------------------------------------------ replica
# single_use_containers: one slice per container, never a warm container left over from another slice (its /scratch,
# HOME and GPU state would leak into the next slice's policy start).
@app.function(image=img, gpu=_GPU, cpu=8.0, memory=65536, timeout=3600, single_use_containers=True)
def replica(plan: list, act_budget_s: float = 60.0, warmup_acts: int = 3, act_timeout: float = 10.0,
            task_packs: bool = False) -> dict:
    """plan = [{"task": id, "seed": n, "profile": "public"|"eval"}, ...], run in order on one engine + policy."""
    t_fn = time.monotonic()
    sys.path[:0] = [f"{R_PACK}/runner", f"{R_PACK}/checks/rc_checks"]
    out: dict = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rows": [], "errors": [],
                 "episodes": [], "gpu_requested": list(_GPU)}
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
    shutil.rmtree(scratch, ignore_errors=True)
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

    class _Engine(EngineClient):
        def step(self, *a, **kw):  # type: ignore[override]
            data = super().step(*a, **kw)
            ps = (data.get("info") or {}).get("protective_stop")
            if isinstance(ps, dict):
                stops.append(dict(ps))
            return data

    engine = _Engine(f"http://127.0.0.1:{ENGINE_PORT}")
    policy = PolicyClient(f"http://127.0.0.1:{POLICY_PORT}", act_timeout=act_timeout, connect_timeout=5.0,
                          retries=0, container_alive=lambda: policy_p.poll() is None)
    all_ms: list[float] = []
    try:
        P.wait_for_engine(engine, 600.0, f"http://127.0.0.1:{ENGINE_PORT}")
        schema_version, eng_tasks = engine.tasks()
        out["engine_schema_version"] = schema_version
        out["engine_tasks"] = sorted(t["task_id"] for t in eng_tasks)
        by_id = {t["task_id"]: t for t in eng_tasks}
        task_list = [by_id[k] for k in dict.fromkeys(x["task"] for x in plan)]
        # what the local merge needs to rebuild the runner's labels (scoring.task_labels / hidden_labels_for)
        out["tasks_meta"] = [{k: t.get(k) for k in ("task_id", "visibility", "wire_id") if k in t} for t in task_list]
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
            ep = dataclasses.asdict(r)
            for big in ("substep_hashes", "act_ms"):  # not used by scoring.aggregate; keeps the JSON small
                ep.pop(big, None)
            out["episodes"].append(ep)  # the local merge rebuilds EpisodeResult and runs scoring.aggregate on all slices
            all_ms += [float(x) for x in r.act_ms if isinstance(x, (int, float))]
            row = {"task": r.task_id, "seed": r.seed, "profile": prof, "success": r.success, "score": r.score,
                   "doneness": r.doneness, "speed": r.speed, "quality": r.quality,
                   "quality_limit": r.quality_limit, "steps": r.steps, "completed": r.completed,
                   "end_reason": r.end_reason, "failure_code": r.failure_code, "message": (r.message or "")[:300],
                   "protective_stop": stops[0] if stops else None,
                   "held": dict(r.held), "clamps": {k: dict(v) for k, v in r.clamps.items()},
                   "act": {**P.act_timing(r.act_ms), "max_ms": round(max(r.act_ms), 1) if r.act_ms else None},
                   "safety_peaks": dict(r.safety_peaks), "wall_s": round(time.monotonic() - t1, 1)}
            out["rows"].append(row)
            print(f"[gate] rep {ordinal} {json.dumps(row, default=str)}", flush=True)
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
    out["policy_log_tail"] = Path("/tmp/policy.log").read_text(errors="replace")[-60_000:]
    out["engine_log_tail"] = Path("/tmp/engine.log").read_text(errors="replace")[-6000:]
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out["container_s"] = round(time.monotonic() - t_fn, 1)
    return out


@app.local_entrypoint()
def main(plan: str = "", act_budget_s: float = 60.0, warmup_acts: int = 3, out: str = "",
         collect_timeout_s: float = 5400.0):
    if not (_PACK and _REPO and _WEIGHTS and _IMAGE.startswith("ghcr.io/")):
        raise SystemExit("set CG_PACK, CG_REPO, CG_WEIGHTS, CG_IMAGE (tools/champion_gate.py does)")
    slices = json.loads(Path(plan).read_text())["slices"]
    t0 = time.monotonic()
    calls = {}
    for name, items in slices.items():  # all at once: one single-use container per slice
        calls[name] = replica.spawn(plan=items, act_budget_s=act_budget_s, warmup_acts=warmup_acts,
                                    task_packs=bool(_TASK_PACKS))
    print(f"[gate] spawned {len(calls)} slices in {time.monotonic() - t0:.1f} s on {_GPU} (app {_APP})", flush=True)
    res: dict = {"slices": {}, "app": _APP, "gpu_requested": list(_GPU)}
    pending = dict(calls)
    deadline = t0 + collect_timeout_s
    while pending:  # collect in completion order so done_s is each slice's own finish time
        if time.monotonic() > deadline:  # a slice still queued (no GPU) or stuck: fail it, never hang the gate
            for name, c in pending.items():
                try:
                    c.cancel()
                except Exception:  # noqa: BLE001
                    pass
                res["slices"][name] = {"rows": [], "errors": [f"slice {name} not finished after {collect_timeout_s:g} s "
                                                              "(no RTX PRO 6000 free in this workspace?): cancelled"],
                                       "done_s": round(time.monotonic() - t0, 1)}
                print(f"[gate] slice {name} cancelled after {collect_timeout_s:g} s", flush=True)
            break
        for name, c in list(pending.items()):
            try:
                r = c.get(timeout=0)
            except modal.exception.FunctionTimeoutError as e:  # the container hit its own timeout: a failed slice
                r = {"rows": [], "errors": [f"slice {name} container timed out: {e}"]}
            except (TimeoutError, modal.exception.TimeoutError):  # not finished yet (get(timeout=0) raises the builtin)
                continue
            except Exception as e:  # noqa: BLE001 - a crashed container is a NO-GO, never a missing key
                r = {"rows": [], "errors": [f"slice {name} container failed: {type(e).__name__}: {e}"]}
            r["done_s"] = round(time.monotonic() - t0, 1)
            res["slices"][name] = r
            del pending[name]
            print(f"[gate] slice {name} done at {r['done_s']} s: {len(r.get('rows') or [])} rows, "
                  f"container {r.get('container_s')} s, gpu {r.get('gpu')}", flush=True)
        if pending:
            time.sleep(2.0)
    res["slices"] = {k: res["slices"][k] for k in slices}  # plan order
    res["collect_s"] = round(time.monotonic() - t0, 1)
    text = json.dumps(res, indent=1, default=str)
    if out:
        Path(out).write_text(text + "\n")
        print(f"[gate] wrote {out}")
    else:
        print(text)
