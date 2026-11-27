"""Local practice runner: drives an EnvAdapter (MockCell) against a policy exactly like the judged
runner, and reports success, steps, latency and contract violations.

    python -m rc.runner.practice --policy http://127.0.0.1:8080 --tasks all --seeds 0-4 [--dr perturbed]
    python -m rc.runner.practice --weights <dir> ...        # in-process RCPolicy, no HTTP

Judged-runner semantics mirrored here:
- one POST /act per observation; envelope = obs_to_envelope (overhead/left/right/wrist + goal;
  --hidden sends task_id "hidden")
- the reply must echo episode_id/step (body and X-RC-* headers) and its action must pass the strict
  validate_action; a violation is recorded and that step holds (zero delta, last gripper)
- action_chunk: all actions applied with no new observation; the next request's step is advanced by
  the number applied
- 5% of requests are re-sent byte-identically; the reply must be identical
- 60 s of scenario wall time per episode (env + policy); past it the episode ends as a timeout
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

from rc.common.types import (CAMERAS, EPISODE_STEPS, TASK_IDS, DRConfig, EnvAdapter, JointDelta, obs_to_envelope,
                             validate_action)

BUDGET_S = 60.0
RETRY_PROB = 0.05

DR_PRESETS: dict[str, dict[str, Any]] = {
    "none": dict(object_pose=1.0),
    "clean": dict(object_pose=1.0),
    "perturbed": dict(light=1.0, texture=1.0, camera_pose=1.0, camera_fov=1.0, object_pose=1.0, distractors=1,
                      jpeg_quality=75, action_latency_steps=1, gripper_speed=0.6, friction=1.0, table_height=1.0,
                      image_noise=1.0),
}


def dr_from_arg(arg: str | None) -> Callable[[int], DRConfig | None]:
    if not arg or arg == "none":
        return lambda seed: None
    if arg in DR_PRESETS:
        return lambda seed: DRConfig(seed=seed, **DR_PRESETS[arg])
    kw = json.loads(arg)
    return lambda seed: DRConfig(seed=seed, **kw)


def _stable(task: str, seed: int) -> int:
    import hashlib
    return int.from_bytes(hashlib.blake2s(f"{task}:{seed}".encode()).digest()[:4], "big")


def parse_seeds(s: str) -> list[int]:
    out: list[int] = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part[1:]:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


# ============================================================================ clients
class HTTPClient:
    """POST /act over HTTP (keep-alive)."""

    def __init__(self, url: str, timeout: float = 65.0) -> None:
        import httpx
        self.url = url.rstrip("/")
        self.http = httpx.Client(timeout=timeout)
        self.name = self.url

    def wait_ready(self, timeout: float = 600.0) -> dict:
        t0 = time.monotonic()
        last: Any = None
        while time.monotonic() - t0 < timeout:
            try:
                h = self.http.get(self.url + "/healthz")
                r = self.http.get(self.url + "/readyz")
                last = r.json()
                if h.status_code == 200 and r.status_code == 200 and last.get("ready"):
                    return last
                if last.get("error"):
                    raise RuntimeError(f"policy failed to load: {last}")
            except Exception as exc:  # noqa: BLE001
                if isinstance(exc, RuntimeError):
                    raise
                last = repr(exc)
            time.sleep(0.5)
        raise TimeoutError(f"policy not ready after {timeout}s: {last}")

    def post(self, body: bytes) -> tuple[int, Any, dict[str, str]]:
        r = self.http.post(self.url + "/act", content=body, headers={"Content-Type": "application/json"})
        try:
            payload = r.json()
        except ValueError:
            payload = None
        return r.status_code, payload, {k.lower(): v for k, v in r.headers.items()}

    def close(self) -> None:
        self.http.close()


class InProcessClient:
    """Calls a Policy object directly with the same request/response rules as rc_runtime's server."""

    def __init__(self, policy: Any, name: str = "inprocess") -> None:
        self.policy = policy
        self.name = name

    def wait_ready(self, timeout: float = 0.0) -> dict:
        return {"ready": True, "contract": "v0", "schema_version": 2, "capabilities": {"chunking": True}}

    def post(self, body: bytes) -> tuple[int, Any, dict[str, str]]:
        try:
            env = json.loads(body or b"{}")
        except ValueError as exc:
            return 400, {"error": f"invalid JSON body: {exc}"}, {}
        if not isinstance(env, dict) or "episode_id" not in env or "step" not in env:
            return 400, {"error": "missing episode_id/step"}, {}
        try:
            action = self.policy.act(env)
        except Exception as exc:  # noqa: BLE001
            return 500, {"error": f"policy act() failed: {exc}"}, {}
        # round-trip through JSON like the wire does (catches non-serialisable or non-finite output)
        try:
            out = json.loads(json.dumps({"episode_id": env["episode_id"], "step": env["step"], "action": action},
                                        allow_nan=False))
        except (TypeError, ValueError) as exc:
            return 500, {"error": f"reply not JSON-serialisable: {exc}"}, {}
        return 200, out, {"x-rc-episode-id": str(env["episode_id"]), "x-rc-step": str(env["step"])}

    def close(self) -> None:
        pass


# ============================================================================ one episode
def _check_reply(status: int, payload: Any, headers: dict[str, str], episode_id: str, step: int) -> list[JointDelta]:
    if status != 200:
        raise ValueError(f"HTTP {status}: {payload}")
    if not isinstance(payload, dict):
        raise ValueError(f"reply is not a JSON object: {str(payload)[:200]}")
    extra = [k for k in payload if k not in ("episode_id", "step", "action") and not str(k).startswith("_")]
    if extra:
        raise ValueError(f"reply has unknown fields {extra}")
    if payload.get("episode_id") != episode_id or payload.get("step") != step:
        raise ValueError(f"echo mismatch: got ({payload.get('episode_id')!r}, {payload.get('step')!r})")
    if headers and (headers.get("x-rc-episode-id") != str(episode_id) or headers.get("x-rc-step") != str(step)):
        raise ValueError("X-RC-Episode-Id / X-RC-Step headers missing or wrong")
    return validate_action(payload.get("action"))


def run_episode(env: EnvAdapter, client: Any, task_id: str, seed: int, dr: DRConfig | None = None, *,
                hidden: bool = False, retry_prob: float = RETRY_PROB, budget_s: float = BUDGET_S,
                rng: random.Random | None = None, cameras: tuple[str, ...] = CAMERAS,
                goal_camera: str | None = "overhead", max_steps: int | None = None) -> dict[str, Any]:
    rng = rng or random.Random(seed)
    episode_id = f"{task_id}-s{seed}-{uuid.uuid4().hex[:8]}"
    max_steps = int(max_steps or getattr(env, "episode_length", EPISODE_STEPS) or EPISODE_STEPS)
    t_start = time.monotonic()
    obs = env.reset(task_id, seed, dr)
    lat: list[float] = []
    violations: list[str] = []
    chunk_lens: dict[int, int] = {}
    phases: dict[str, int] = {}
    retries = retry_mismatch = 0
    success = done = timeout = False
    step = int(getattr(obs, "step", 0))
    last_gripper = float(obs.proprio.gripper)
    requests = 0
    while step < max_steps and not done:
        if time.monotonic() - t_start > budget_s:
            timeout = True
            break
        envelope = obs_to_envelope(obs, episode_id, cameras=cameras, goal_camera=goal_camera, hidden_task=hidden)
        body = json.dumps(envelope).encode("utf-8")
        t0 = time.perf_counter()
        try:
            status, payload, headers = client.post(body)
        except Exception as exc:  # noqa: BLE001  transport failure = violation, hold this step
            status, payload, headers = 599, {"error": repr(exc)}, {}
        lat.append(time.perf_counter() - t0)
        requests += 1
        try:
            actions = _check_reply(status, payload, headers, episode_id, step)
        except ValueError as exc:
            violations.append(f"step {step}: {exc}")
            actions = [JointDelta((0.0,) * 6, last_gripper)]
        if rng.random() < retry_prob:
            retries += 1
            try:
                s2, p2, _ = client.post(body)
                if s2 != status or p2 != payload:
                    retry_mismatch += 1
                    violations.append(f"step {step}: byte-identical retry returned a different reply")
            except Exception as exc:  # noqa: BLE001
                violations.append(f"step {step}: retry failed: {exc!r}")
        if isinstance(payload, dict) and isinstance(payload.get("action"), dict):
            dbg = payload["action"].get("_ghost")
            if isinstance(dbg, dict) and dbg.get("phase"):
                phases[dbg["phase"]] = phases.get(dbg["phase"], 0) + 1
        chunk_lens[len(actions)] = chunk_lens.get(len(actions), 0) + 1
        for a in actions:
            if step >= max_steps:
                break
            res = env.step(a)
            obs = res.obs
            step += 1
            last_gripper = a.gripper
            success = success or bool(res.success)
            if res.done:
                done = True
                break
        if time.monotonic() - t_start > budget_s and step < max_steps and not done:
            timeout = True
            break
    a = np.asarray(lat) * 1e3 if lat else np.zeros(1)
    return {
        "task_id": task_id, "seed": int(seed), "episode_id": episode_id, "success": bool(success),
        "steps": int(step), "requests": requests, "timeout": timeout, "wall_s": round(time.monotonic() - t_start, 3),
        "latency_p50": float(np.percentile(a, 50)), "latency_p95": float(np.percentile(a, 95)),
        "latency_max": float(a.max()), "latency_mean": float(a.mean()),
        "violations": len(violations), "violation_samples": violations[:5],
        "retries": retries, "retry_mismatches": retry_mismatch,
        "chunk_hist": {str(k): v for k, v in sorted(chunk_lens.items())}, "phases": phases,
        "dr": asdict(dr) if dr is not None else None, "hidden": hidden,
    }


# ============================================================================ many episodes
def summarise(episodes: list[dict[str, Any]], lat_all: list[float] | None = None) -> dict[str, Any]:
    def agg(eps: list[dict[str, Any]]) -> dict[str, Any]:
        if not eps:
            return {"n": 0}
        return {
            "n": len(eps),
            "success_rate": float(np.mean([e["success"] for e in eps])),
            "mean_steps": float(np.mean([e["steps"] for e in eps])),
            "mean_requests": float(np.mean([e["requests"] for e in eps])),
            "latency_p50_ms": float(np.median([e["latency_p50"] for e in eps])),
            "latency_p95_ms": float(np.max([e["latency_p95"] for e in eps])),
            "violations": int(sum(e["violations"] for e in eps)),
            "timeouts": int(sum(e["timeout"] for e in eps)),
            "retries": int(sum(e["retries"] for e in eps)),
            "retry_mismatches": int(sum(e["retry_mismatches"] for e in eps)),
            "mean_wall_s": float(np.mean([e["wall_s"] for e in eps])),
        }
    ok = [e for e in episodes if "error" not in e]
    per_task: dict[str, Any] = {}
    for t in dict.fromkeys(e["task_id"] for e in episodes):
        per_task[t] = agg([e for e in ok if e["task_id"] == t])
        errs = [e for e in episodes if e["task_id"] == t and "error" in e]
        if errs:
            per_task[t]["errors"] = len(errs)
    return {"summary": agg(ok), "per_task": per_task, "errors": len(episodes) - len(ok)}


def run_practice(env: EnvAdapter, client: Any, tasks: list[str], seeds: list[int],
                 dr_fn: Callable[[int], DRConfig | None] = lambda s: None, *, hidden: bool = False,
                 retry_prob: float = RETRY_PROB, budget_s: float = BUDGET_S, verbose: bool = True) -> dict[str, Any]:
    t0 = time.monotonic()
    ready = client.wait_ready()
    episodes: list[dict[str, Any]] = []
    for task in tasks:
        for seed in seeds:
            try:
                ep = run_episode(env, client, task, seed, dr_fn(seed), hidden=hidden, retry_prob=retry_prob,
                                 budget_s=budget_s, rng=random.Random(_stable(task, seed)))
            except Exception as exc:  # noqa: BLE001  env could not run this task (e.g. not implemented)
                ep = {"task_id": task, "seed": seed, "error": f"{type(exc).__name__}: {exc}"}
            episodes.append(ep)
            if verbose:
                if "error" in ep:
                    print(f"[practice] {task} seed {seed}: ERROR {ep['error']}", flush=True)
                else:
                    print(f"[practice] {task} seed {seed}: success={ep['success']} steps={ep['steps']} "
                          f"req={ep['requests']} p50={ep['latency_p50']:.1f}ms p95={ep['latency_p95']:.1f}ms "
                          f"viol={ep['violations']} timeout={ep['timeout']}", flush=True)
    report = {"policy": client.name, "readyz": ready, "tasks": tasks, "seeds": seeds, "hidden": hidden,
              "retry_prob": retry_prob, "budget_s": budget_s, "wall_s": round(time.monotonic() - t0, 2)}
    report.update(summarise(episodes))
    report["episodes"] = episodes
    return report


# ============================================================================ env + in-process helpers
def make_env(spec: str = "rc.sim.mockcell:MockCell", **kwargs: Any) -> EnvAdapter:
    import importlib
    mod, _, attr = spec.partition(":")
    return getattr(importlib.import_module(mod), attr or "MockCell")(**kwargs)


def env_tasks(env: Any) -> list[str]:
    for attr in ("task_ids", "TASK_IDS", "tasks"):
        v = getattr(env, attr, None)
        if v:
            return list(v() if callable(v) else v)
    return list(TASK_IDS)


def gt_grounding_fn(env: Any, mode: str = "ghost", wrist: bool = False) -> Callable[[dict, dict], Any]:
    """Sim-truth grounding for in-process runs (RCPolicy.grounding_override). Measurement only.

    mode "ghost" (default): the perception pipeline's GT backend with the goal image, i.e. exactly how the
    factory painted the training views (target, destination, robot AND the ghost), minus the mask noise.
    mode "ghost_noisy": as "ghost", plus the mask noise calibrated from SAM 3's measured errors (the same
    augmentation the factory applies): a laptop stand-in for SAM 3 when comparing painted vs raw policies.
    mode "masks": raw simulator masks only, no ghost (what evals before 26 Nov 12:40 used: a train/test
    mismatch for policies trained on ghost views)."""
    from rc.common.types import Grounding

    if mode in ("ghost", "ghost_noisy") and not hasattr(env, "gt_grounding"):
        from rc.perception.api import GhostPerception, default_cfg
        cfg = default_cfg()
        cfg["backend"] = "gt"
        cfg["paint_wrist"] = bool(wrist)           # wrist masks for a policy trained on the painted wrist
        perc = GhostPerception(cfg)

        def ghost_fn(envelope: dict, images: dict) -> Any:
            obs = env.observe()
            goal = (getattr(obs, "goal_images", None) or {}).get("overhead") if envelope.get("goal") else None
            step = int(envelope.get("step", obs.step))
            g = perc.ground(images, envelope.get("instruction", obs.instruction), goal, obs.proprio, step,
                            privileged=env.privileged())
            if mode == "ghost_noisy":
                import zlib
                from rc.perception.augment import augment_grounding
                seed = zlib.crc32(f"{envelope.get('episode_id', '')}:{step}".encode())  # same noise on a retry
                g = augment_grounding(g, seed=seed)
            return g
        return ghost_fn

    def fn(envelope: dict, images: dict) -> Any:
        if hasattr(env, "gt_grounding"):
            return env.gt_grounding()
        pv = env.privileged()
        spec = pv.spec
        pick = lambda name: {c: m[name] for c, m in pv.masks.items() if name and name in m}
        return Grounding(target=pick(spec.target), destination=pick(spec.destination or ""), robot=pick("robot"),
                         target_name=spec.target.replace("_", " "),
                         destination_name=(spec.destination or "").replace("_", " "), source="gt")
    return fn


_POLICIES: dict[str, Any] = {}
_ENV: dict[str, Any] = {}


def load_policy(weights_dir: str) -> Any:
    """RCPolicy loaded from weights_dir, cached per directory (in-process)."""
    key = str(Path(weights_dir).resolve())
    if key not in _POLICIES:
        old = os.environ.get("RC_WEIGHTS_DIR")
        os.environ["RC_WEIGHTS_DIR"] = key
        try:
            from rc.policy.main import RCPolicy
            p = RCPolicy()
            p.load()
        finally:
            if old is None:
                os.environ.pop("RC_WEIGHTS_DIR", None)
            else:
                os.environ["RC_WEIGHTS_DIR"] = old
        _POLICIES[key] = p
    return _POLICIES[key]


def evaluate_weights(weights_dir: str, tasks: list[str], seeds: list[int],
                     dr_fn: Callable[[int], DRConfig | None], *, env: EnvAdapter | None = None,
                     env_spec: str = "rc.sim.mockcell:MockCell", hidden: bool = False,
                     budget_s: float = BUDGET_S, retry_prob: float = 0.0,
                     gt_grounding: bool | str = False) -> list[dict[str, Any]]:
    """In-process evaluation for rc.robust.forecast: one dict per (task, seed) episode with at least
    task_id, seed, success, steps, latency_p50, latency_p95 (ms), violations. The RCPolicy is loaded
    once per weights_dir (RC_WEIGHTS_DIR=weights_dir) and cached; the env once per env_spec."""
    policy = load_policy(weights_dir)
    if env is None:
        if env_spec not in _ENV:
            _ENV[env_spec] = make_env(env_spec)
        env = _ENV[env_spec]
    mode = gt_grounding if isinstance(gt_grounding, str) else "ghost"
    wrist = bool(getattr(policy, "_pcfg", {}).get("paint_wrist"))
    policy.grounding_override = gt_grounding_fn(env, mode, wrist) if gt_grounding else None
    client = InProcessClient(policy, name=f"inprocess:{weights_dir}")
    out: list[dict[str, Any]] = []
    for task in tasks:
        for seed in seeds:
            try:
                ep = run_episode(env, client, task, seed, dr_fn(seed), hidden=hidden, retry_prob=retry_prob,
                                 budget_s=budget_s, rng=random.Random(seed))
            except Exception as exc:  # noqa: BLE001
                ep = {"task_id": task, "seed": seed, "success": False, "steps": 0, "latency_p50": float("nan"),
                      "latency_p95": float("nan"), "violations": 0, "error": f"{type(exc).__name__}: {exc}"}
            out.append(ep)
    return out


# ============================================================================ CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rc.runner.practice")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--policy", help="policy base URL, e.g. http://127.0.0.1:8080")
    src.add_argument("--weights", help="weights dir: run RCPolicy in-process instead of over HTTP")
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--dr", default="none", help="none | perturbed | JSON of DRConfig fields")
    ap.add_argument("--env", default="rc.sim.mockcell:MockCell", help="module:Factory of an EnvAdapter")
    ap.add_argument("--hidden", action="store_true", help="send task_id 'hidden'")
    ap.add_argument("--retry-prob", type=float, default=RETRY_PROB)
    ap.add_argument("--budget", type=float, default=BUDGET_S, help="scenario wall-clock budget per episode (s)")
    ap.add_argument("--gt-grounding", action="store_true",
                    help="in-process only: feed sim-truth masks to the policy (measures the policy, not perception)")
    ap.add_argument("--gt-mode", default="ghost", choices=["ghost", "ghost_noisy", "masks"],
                    help="with --gt-grounding: 'ghost' paints like the training views (GT perception + goal "
                         "image, ghost drawn); 'masks' = raw sim masks, no ghost")
    ap.add_argument("--out", default="", help="report path (default $RC_STORE/runs/practice/...)")
    a = ap.parse_args(argv)

    from rc.common.paths import runs_dir, setup_env
    setup_env()
    env = make_env(a.env)
    tasks = env_tasks(env) if a.tasks == "all" else [t for t in a.tasks.split(",") if t]
    seeds = parse_seeds(a.seeds)
    if a.policy:
        if a.gt_grounding:
            raise SystemExit("--gt-grounding needs --weights (in-process)")
        client: Any = HTTPClient(a.policy)
    else:
        pol = load_policy(a.weights)
        wrist = bool(getattr(pol, "_pcfg", {}).get("paint_wrist"))
        pol.grounding_override = gt_grounding_fn(env, a.gt_mode, wrist) if a.gt_grounding else None
        client = InProcessClient(pol, f"inprocess:{a.weights}" + (f" +gt-grounding:{a.gt_mode}" if a.gt_grounding else ""))
    try:
        report = run_practice(env, client, tasks, seeds, dr_from_arg(a.dr), hidden=a.hidden,
                              retry_prob=a.retry_prob, budget_s=a.budget)
    finally:
        client.close()
    report["dr"] = a.dr
    report["gt_grounding"] = a.gt_mode if a.gt_grounding else False
    out = Path(a.out) if a.out else runs_dir("practice") / f"practice_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({"summary": report["summary"], "per_task": report["per_task"], "errors": report["errors"],
                      "report": str(out)}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
