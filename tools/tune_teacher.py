"""Automatic hill-climbing of the teacher's TeacherConfig (Alex's lane): CMA-ES on official engine points.

The objective is the mean official engine-v2 points of the judge-time teacher package (`submission/teacher`,
`policy.teacher:TeacherPolicy`, the line we submit) on a TUNE set of episodes, run exactly like
`tools/eval_teacher_submission.py` does: the same request envelope, the official per-joint limits and TCP scaling
(no adapter clip), physics only (no rendering). Each episode is played twice, with two state sources:

    truth   FastenerState from simulator truth (the package's skills, measuring nothing)
    noisy   rc.oracle.fastener_noisy.NoisyTruthSource (truth degraded like perception: position/axis/yaw bias,
            in-hand error, re-looks on hints), so a fast config that only works with perfect state loses

Points are weighted like the leaderboard (hidden tasks x1.5 over 4 hidden + 2 public tasks): the two public tasks
together weigh 0.25, the stand-in tasks 0.75, truth and noisy equally.

Three disjoint sets (never public seeds 100-123, which the team uses to judge):
    tune     CMA objective: 2 public tasks + the tune stand-ins, tune seeds
    select   pick the final candidate among the top-K of the run: same tasks, fresh seeds
    confirm  one paired run, chosen vs default config: held-out stand-in tasks (never tuned on) + the public tasks,
             fresh seeds again. The override JSON is written only if the paired weighted diff has its 90 %
             bootstrap CI above 0.

    # sets, and a local smoke (2 candidates x a few episodes, no Modal)
    python tools/tune_teacher.py sets
    python tools/tune_teacher.py run --backend local --out /tmp/tune_smoke --gens 1 --pop 2 --tune-seeds 1 \\
        --tune-tasks 2 --workers 2

    # real run on Modal CPU (one container call per (candidate, task, seed, state); up to 240 containers)
    python tools/tune_teacher.py run --backend modal --engine a4979fc --out $RC_STORE/runs/tune/t1 --gens 12 \\
        --pop 16 --max-usd 30
    # resume: the same command (state.json in --out); then the select + confirm phases run automatically
    python tools/tune_teacher.py report --out $RC_STORE/runs/tune/t1

Engines (--engine): a4979fc (default: the current organiser pack, f864e36 + the always-on safety box; a
protective stop ends the rep unsuccessful and is counted in every summary), f864e36 (event pack; team default tool
mount yaw), 8eda78f (GitHub pack; sets
RC_TOOL_MOUNT_YAW=0), or any engine/ folder path (then set RC_TOOL_MOUNT_YAW yourself). The result is an override
for `--cfg` (tools/teacher_fastener.py, eval_teacher_submission.py, modal_eval.py):
`cfg_string` in the JSON, e.g. `--cfg "$(jq -r .cfg_string configs/teacher_tuned/X.json)"`.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Sequence

import numpy as np

HERE = Path(__file__).resolve().parents[1]           # this worktree (the tuner itself)
# The teacher under test: rc/, submission/teacher, configs/ and the eval tools come from RC_TUNE_REPO (--repo), so
# a teammate's branch can be tuned from its own worktree without merging it here. Default: this worktree.
ROOT = Path(os.environ.get("RC_TUNE_REPO") or HERE).resolve()
SUB = ROOT / "submission" / "teacher"
PUBLIC = ("bolt_to_tray", "bolt_and_nut_to_fixture")
JUDGE_SEEDS = set(range(100, 124))      # the team's public judging seeds: never tuned or selected on
BASELINE_SEEDS = set(range(500, 512))   # main-session baseline eval on fastener_tasks_v3: never tuned or selected on
PUBLIC_WEIGHT = 0.25                    # leaderboard: 2 public + 4 hidden x1.5 -> public share 2/8
ENGINES = {
    "a4979fc": {"path": os.environ.get("RC_ENGINE_A4979FC",
                                       "/home/deploy/team/pack-new-1510/x/reality-check-practice/engine"),
                "env": {}},     # f864e36 + the always-on safety box (contestants/SAFETY.md): the current engine
    "f864e36": {"path": os.environ.get("RC_ENGINE_F864E36",
                                       "/home/deploy/team/pack-f864e36/reality-check-practice/engine"),
                "env": {}},
    "8eda78f": {"path": os.environ.get("RC_ENGINE_8EDA78F",
                                       "/home/deploy/robotics_hack/third_party/reality-check-contestants/engine"),
                "env": {"RC_TOOL_MOUNT_YAW": "0"}},
}

# ---------------------------------------------------------------------------------------------- search space
# name: (lo, hi, kind). Defaults come from the package's TeacherConfig; a default outside the box is clipped.
# Free-space speed params are OFF by default (SPEED_PARAMS): on a4979fc the flange stops the rep above 0.6 m/s
# (protective_stop), and the safety governor for the teacher is not merged yet. Add them with --space.
SPACE: dict[str, tuple[float, float, str]] = {
    "v_fast": (0.30, 1.20, "f"),
    "w_fast": (1.5, 4.5, "f"),
    "v_near": (0.12, 0.40, "f"),
    "v_fine": (0.03, 0.14, "f"),
    "carry_frac": (0.55, 1.0, "f"),
    "carry_frac_bolt": (0.55, 1.0, "f"),
    "release_wait": (0, 6, "i"),
    "transit_z": (0.20, 0.36, "f"),
    "hover": (0.025, 0.08, "f"),
    "preshape_margin": (0.012, 0.035, "f"),
    "release_margin": (0.006, 0.025, "f"),
    "align_tol_hole": (0.0002, 0.0015, "f"),
    "align_tol_pocket": (0.0002, 0.0015, "f"),
    "align_steps_pocket": (6, 40, "i"),
    "flat_align_steps": (4, 16, "i"),
    "verify_steps": (2, 10, "i"),
    "centre_nut": (0, 3, "i"),
    "comply_gain": (0.0, 1.0, "f"),
    "pocket_comply": (0.0, 1.0, "f"),
    "max_attempts": (3, 10, "i"),
    "rim_tries_cam": (2, 9, "i"),
    "flange_vmax": (0.48, 0.55, "f"),     # safety governor (PR #42): predicted flange speed cap, engine stops at 0.6
    "look_steps": (0, 8, "i"),
    "relook_h": (0.10, 0.20, "f"),
}
SPEED_PARAMS = ("v_fast", "w_fast", "carry_frac", "carry_frac_bolt", "v_near")
# Default: the align / insert / release robustness params (camera-path losses are bore, hole and washer placements)
ROBUST_SPACE = ["align_tol_hole", "align_tol_pocket", "align_steps_pocket", "comply_gain", "pocket_comply",
                 "flat_align_steps", "verify_steps", "max_attempts", "rim_tries_cam", "hover", "release_margin",
                 "preshape_margin", "centre_nut", "v_fine"]
# G4 (speed bonus under the 0.6 m/s cap, on the safety governor): transit / carry / approach + the governor's cap
SPEED_SPACE = ["v_fast", "w_fast", "v_near", "carry_frac", "carry_frac_bolt", "transit_z", "hover", "release_wait",
               "verify_steps", "look_steps", "flange_vmax"]
# finish quality (audit 28 Nov: centre_nut 2->3, align_steps_pocket 20->35, ... worth +0.8 to +2.3 total)
FINISH_SPACE = ["centre_nut", "align_steps_pocket", "align_tol_pocket", "align_tol_hole", "flat_align_steps",
                "pocket_comply", "release_margin", "release_wait"]
PRESETS = {"robust": ROBUST_SPACE, "speed": SPEED_SPACE, "finish": FINISH_SPACE,
           "all": SPEED_SPACE + [n for n in ROBUST_SPACE if n not in SPEED_SPACE]}
DEFAULT_SPACE = ROBUST_SPACE


def teacher_defaults() -> dict:
    """TeacherConfig defaults of the package teacher (engine-free import)."""
    for p in (str(ROOT), str(SUB)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import ghost.fastener_teacher as ft
    return {f.name: f.default for f in dataclasses.fields(ft.TeacherConfig)}


class Space:
    def __init__(self, names: Sequence[str], defaults: dict) -> None:
        bad = [n for n in names if n not in defaults]
        if bad:
            raise ValueError(f"not TeacherConfig fields: {bad}")
        self.names = list(names)
        self.defaults = defaults
        self.lo = np.array([SPACE[n][0] for n in self.names], float)
        self.hi = np.array([SPACE[n][1] for n in self.names], float)

    @property
    def n(self) -> int:
        return len(self.names)

    def encode(self, cfg: dict) -> np.ndarray:
        v = np.array([float(cfg.get(n, self.defaults[n])) for n in self.names])
        return np.clip((v - self.lo) / (self.hi - self.lo), 0.0, 1.0)

    def decode(self, x: np.ndarray) -> dict:
        v = self.lo + np.clip(np.asarray(x, float), 0.0, 1.0) * (self.hi - self.lo)
        out = {}
        for n, val in zip(self.names, v):
            val = int(round(val)) if SPACE[n][2] == "i" else float(round(float(val), 6))
            if val != self.defaults[n]:
                out[n] = val
        return out

    @staticmethod
    def box_penalty(x: np.ndarray) -> float:
        x = np.asarray(x, float)
        return float(np.sum((x - np.clip(x, 0.0, 1.0)) ** 2))


class CMA:
    """(mu/mu_w, lambda)-CMA-ES (Hansen's purecma rules), minimising; JSON-checkpointable incl. the RNG."""

    def __init__(self, x0: np.ndarray, sigma: float, popsize: int = 0, seed: int = 0) -> None:
        n = len(x0)
        self.n = n
        self.lam = popsize or 4 + int(3 * math.log(n))
        self.mu = self.lam // 2
        w = math.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / float(np.sum(self.w ** 2))
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0.0, math.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chin = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.mean = np.asarray(x0, float).copy()
        self.sigma = float(sigma)
        self.pc, self.ps, self.C = np.zeros(n), np.zeros(n), np.eye(n)
        self.gen = 0
        self.rng = np.random.default_rng(seed)
        self._eig()

    def _eig(self) -> None:
        self.C = (self.C + self.C.T) / 2
        d, B = np.linalg.eigh(self.C)
        self.B, self.D = B, np.sqrt(np.maximum(d, 1e-20))
        self.invsqrtC = B @ np.diag(1 / self.D) @ B.T

    def ask(self) -> list[np.ndarray]:
        z = self.rng.standard_normal((self.lam, self.n))
        return [self.mean + self.sigma * (self.B @ (self.D * zi)) for zi in z]

    def tell(self, xs: Sequence[np.ndarray], f: Sequence[float]) -> None:
        xs = [np.asarray(x, float) for x in xs]
        order = np.argsort(np.asarray(f, float), kind="stable")
        sel = np.stack([xs[i] for i in order[: self.mu]])
        old = self.mean
        self.mean = self.w @ sel
        y = (self.mean - old) / self.sigma
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * (self.invsqrtC @ y)
        self.gen += 1
        hsig = (np.linalg.norm(self.ps) / math.sqrt(1 - (1 - self.cs) ** (2 * self.gen)) / self.chin
                < 1.4 + 2 / (self.n + 1))
        self.pc = (1 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * y
        art = (sel - old) / self.sigma
        self.C = ((1 - self.c1 - self.cmu) * self.C
                  + self.c1 * (np.outer(self.pc, self.pc) + (1 - hsig) * self.cc * (2 - self.cc) * self.C)
                  + self.cmu * (art.T @ np.diag(self.w) @ art))
        self.sigma *= math.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chin - 1))
        self._eig()

    def to_json(self) -> dict:
        return {"n": self.n, "lam": self.lam, "mean": self.mean.tolist(), "sigma": self.sigma, "pc": self.pc.tolist(),
                "ps": self.ps.tolist(), "C": self.C.tolist(), "gen": self.gen, "rng": self.rng.bit_generator.state}

    @classmethod
    def from_json(cls, d: dict) -> "CMA":
        es = cls(np.asarray(d["mean"]), d["sigma"], d["lam"])
        es.pc, es.ps, es.C = np.asarray(d["pc"]), np.asarray(d["ps"]), np.asarray(d["C"])
        es.gen = int(d["gen"])
        es.rng.bit_generator.state = d["rng"]
        es._eig()
        return es


# ---------------------------------------------------------------------------------------------- sets
def _h(*parts: Any) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()


def pack_ids(pack: str) -> list[str]:
    """Task ids of one or more repo-relative pack folders (comma list, e.g. v3 + v4)."""
    ids = []
    for path in sorted(f for d in pack.split(",") if d for f in (ROOT / d).glob("*.json")):
        doc = json.loads(path.read_text())
        ids += [doc["task_id"]] if "task_id" in doc else [t["task_id"] for t in doc["tasks"]]
    return ids


def build_sets(pack: str, salt: str, held_tasks: int, tune_seeds: int, select_seeds: int, confirm_seeds: int,
               public_confirm_seeds: int, states: Sequence[str], tune_tasks: int = 0) -> dict:
    """Episode keys (task, seed, state) per set. Stand-ins are split by a salted hash into held (confirm only) and
    tune tasks; seed ranges are disjoint per set and never touch 100-123."""
    ids = sorted(pack_ids(pack), key=lambda t: _h(salt, t))
    held, tune = sorted(ids[:held_tasks]), sorted(ids[held_tasks:])
    if tune_tasks:
        tune = tune[:tune_tasks]
    base = 1000 + int(_h(salt)[:4], 16) % 4000          # 1000..4999, far from 0-123
    ranges = {"tune": range(base, base + tune_seeds),
              "select": range(base + 100, base + 100 + select_seeds),
              "confirm": range(base + 200, base + 200 + max(confirm_seeds, public_confirm_seeds))}
    for k, r in ranges.items():
        assert not set(r) & JUDGE_SEEDS, k
        assert k == "confirm" or not set(r) & BASELINE_SEEDS, k
    def eps(tasks, seeds):
        return [(t, s, st) for t in tasks for s in seeds for st in states]
    tasks_tp = list(PUBLIC) + tune
    return {
        "held_tasks": held, "tune_tasks": tune, "seeds": {k: [r.start, r.stop - 1] for k, r in ranges.items()},
        "states": list(states), "resample_base": base + 1000,
        "tune": eps(tasks_tp, ranges["tune"]),
        "select": eps(tasks_tp, ranges["select"]),
        "confirm": (eps(PUBLIC, list(ranges["confirm"])[:public_confirm_seeds])
                    + eps(held, list(ranges["confirm"])[:confirm_seeds])),
    }


def tune_gen_eps(sets: dict, gen: int, n_seeds: int) -> list:
    """--resample: generation `gen` (1-based) plays the tune tasks on its own fresh seeds (base+1000+...), so the
    search cannot overfit one fixed seed sample; disjoint from the select / confirm ranges."""
    lo = sets["resample_base"] + (gen - 1) * n_seeds
    seeds = range(lo, lo + n_seeds)
    assert not set(seeds) & (JUDGE_SEEDS | BASELINE_SEEDS)
    tasks = list(PUBLIC) + sets["tune_tasks"]
    return [(t, s, st) for t in tasks for s in seeds for st in sets["states"]]


# ---------------------------------------------------------------------------------------------- worker side
_W: dict = {}


def _setup_paths() -> None:
    for p in (str(ROOT), str(ROOT / "tools"), str(SUB)):
        if p not in sys.path:
            sys.path.insert(0, p)


def worker_init(pack: str) -> None:
    """Once per process: the engine cell (physics only), the stand-in pack, and two eval-only patches of the package:
    a per-episode TeacherConfig override, and no detector load (truth/noisy sources never use it)."""
    if _W.get("pack") == pack:
        return
    _setup_paths()
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    from rc.sim.tabletop_env import TabletopCell
    if pack:
        from tools.fastener_pack import register_pack
        for d in (x for x in pack.split(",") if x):
            register_pack(str(ROOT / d))
    import ghost.fastener_teacher as ft
    import ghost.perception as gp
    if not hasattr(ft, "_tune_orig_init"):
        ft._tune_orig_init = ft.TeacherConfig.__init__
        ft._TUNE_OVER = {}

        def init(self, *a, **k):
            ft._tune_orig_init(self, *a, **k)
            for name, val in ft._TUNE_OVER.items():
                setattr(self, name, val)
        ft.TeacherConfig.__init__ = init
        gp.load = lambda weights_dir=None: None
    _W.update(pack=pack, cell=TabletopCell(render=False), ft=ft)


class _NoisyPerception:
    """Eval-only perception for the package: rc.oracle NoisyTruthSource (built after the reset), hints forwarded."""
    STUB = False

    def __init__(self, cell, scale: float) -> None:
        self.cell, self.scale, self.src = cell, scale, None

    def start(self) -> None:
        from rc.oracle.fastener_noisy import NoiseSpec, NoisyTruthSource
        self.src = NoisyTruthSource(self.cell, NoiseSpec().scaled(self.scale))

    def estimate(self, obs, prev_state=None):
        return self.src.observe(int(obs.get("step", 0)) if isinstance(obs, dict) else 0)

    def hint(self, event: str, part: str, step: int) -> None:
        self.src.hint(event, part, step)


class _NoisyFixturePerception(_NoisyPerception):
    """NoisyTruthSource plus a fixture x offset like the camera path's (Tejas, 28 Nov: the fixture estimate is off
    by ~5-7 mm in x on most seeds, bimodal): with probability FX_P the fixture and every seat move by +-U(5, 7) mm
    along the base x (sign drawn per episode), otherwise only the default small fixture bias."""
    FX_P, FX_LO, FX_HI = 0.75, 0.005, 0.007

    def start(self) -> None:
        super().start()
        rng = np.random.default_rng(int(getattr(self.cell, "seed", 0)) * 31 + 5)
        dx = 0.0
        if rng.random() < self.FX_P:
            dx = float(rng.choice([-1.0, 1.0]) * rng.uniform(self.FX_LO, self.FX_HI)) * self.scale
        src = self.src
        src.fixture = dataclasses.replace(src.fixture, x=src.fixture.x + dx)
        src.seats = {k: dataclasses.replace(v, xy=np.asarray(v.xy, float) + np.array([dx, 0.0]))
                     for k, v in src.seats.items()}
        self.dx = dx


class _CamPerception(_NoisyPerception):
    """Camera-like noise after the fixture fix (Ian's #36): NoisyTruthSource (parts ~10 mm before a wrist re-look,
    ~2.5 mm after) plus a fixture/seat offset of U(1.5, 3) mm in a random base-frame direction, every episode."""
    LO, HI = 0.0015, 0.003

    def start(self) -> None:
        super().start()
        rng = np.random.default_rng(int(getattr(self.cell, "seed", 0)) * 37 + 11)
        ang, mag = rng.uniform(0, 2 * math.pi), rng.uniform(self.LO, self.HI) * self.scale
        d = np.array([math.cos(ang), math.sin(ang)]) * mag
        src = self.src
        src.fixture = dataclasses.replace(src.fixture, x=src.fixture.x + d[0], y=src.fixture.y + d[1])
        src.seats = {k: dataclasses.replace(v, xy=np.asarray(v.xy, float) + d) for k, v in src.seats.items()}
        self.dx = float(mag)


def make_perception(cell, state: str):
    if state == "truth":
        from eval_teacher_submission import _TruthPerception
        return _TruthPerception(cell)
    kind, _, scale = state.partition(":")
    cls = {"noisy": _NoisyPerception, "noisyfx": _NoisyFixturePerception, "cam": _CamPerception}[kind]
    return cls(cell, float(scale) if scale else 1.0)


def run_job(job: dict) -> dict:
    """One episode: {task, seed, state ('truth' | 'noisy[:scale]' | 'noisyfx[:scale]'), cfg {field: value}, pack,
    nudge}."""
    t0 = time.time()
    out = {"task": job["task"], "seed": job["seed"], "state": job["state"], "key": job.get("key", ""),
           "points": 0.0, "success": False, "steps": 0, "quality": None}
    try:
        worker_init(job.get("pack", ""))
        from eval_fastener import _actions
        from eval_teacher_submission import _official_step
        from policy.teacher import TeacherPolicy
        from rc.common.types import obs_to_envelope
        ft, cell = _W["ft"], _W["cell"]
        ft._TUNE_OVER = dict(job.get("cfg") or {})
        pol = TeacherPolicy()
        pol.load()
        obs = cell.reset(job["task"], int(job["seed"]), nudge=bool(job.get("nudge", True)))
        cell.peak_flange = 0.0          # eval tools on the safety branch track the end-of-step flange speed
        st = job["state"]
        tp = make_perception(cell, st)
        tp.start()
        pol._perception = tp
        eid = f"{job['task']}-{job['seed']}-{st}"
        step, res = 0, None
        while step < cell.episode_length:
            acts = _actions(pol.act(obs_to_envelope(obs, eid, cameras=(), goal_camera=None)))
            for a in acts:
                res = _official_step(cell, a)
                obs, step = res.obs, step + 1
                if res.done:
                    break
            if res is not None and res.done:
                break
        info = res.info if res is not None else {}
        ev = cell.evaluation()
        stop = getattr(cell.env, "protective_stop", None)
        if stop:
            out["protective_stop"] = dict(stop)
        if getattr(cell, "peak_flange", 0.0):
            out["peak_flange"] = round(float(cell.peak_flange), 3)
        out.update(points=round(float(info.get("score", 0.0)), 4), success=bool(res.success) if res else False,
                   steps=step, quality=info.get("quality"), policy_errors=pol.errors,
                   goals_met=[bool(g.met) for g in ev.goals])
        if getattr(tp, "dx", None) is not None:
            out["fixture_dx"] = round(tp.dx, 4)
    except Exception as exc:  # noqa: BLE001  an exception is a 0-point episode, reported
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["trace"] = traceback.format_exc()[-800:]
    out["wall_s"] = round(time.time() - t0, 2)
    return out


# ---------------------------------------------------------------------------------------------- evaluators
class LocalEvaluator:
    def __init__(self, workers: int, pack: str) -> None:
        self.workers, self.pack = workers, pack

    def __enter__(self):
        from multiprocessing import get_context
        self.pool = get_context("spawn").Pool(self.workers, initializer=worker_init, initargs=(self.pack,))
        return self

    def __exit__(self, *a):
        self.pool.terminate()

    def run(self, jobs: list[dict]) -> tuple[list[dict], float]:
        rows = list(self.pool.imap(run_job, jobs, chunksize=1))
        return rows, 0.0


class ModalEvaluator:
    """tools/modal_tune.py: `episode.map` over jobs, one call each, warm containers reused across generations."""

    def __init__(self, max_containers: int) -> None:
        self.max_containers = max_containers
        self.spent = 0.0

    def __enter__(self):
        import modal
        sys.path.insert(0, str(ROOT / "tools"))
        import modal_tune
        self.mt = modal_tune
        self._out = modal.enable_output()
        self._out.__enter__()
        for attempt in range(8):        # app creation is rate-limited per workspace (other agents share it)
            try:
                self._app = modal_tune.app.run()
                self._app.__enter__()
                break
            except Exception as e:  # noqa: BLE001
                msg = f"{type(e).__name__}: {e}"
                if attempt == 7 or not any(k in msg for k in ("rate limit", "modified during", "RESOURCE",
                                                               "ResourceExhausted")):
                    raise
                print(f"[tune] app start failed ({msg[:100]}); retry in {20 * (attempt + 1)}s", flush=True)
                time.sleep(20 * (attempt + 1))
        self.fn = modal_tune.episode.with_options(max_containers=self.max_containers)
        return self

    def __exit__(self, *a):
        self._app.__exit__(*a)
        self._out.__exit__(*a)

    def _map(self, jobs: list[dict]) -> list[dict | None]:
        rows: list[dict | None] = []
        t0, done = time.time(), 0
        for r in self.fn.map(jobs, order_outputs=True, return_exceptions=True):
            rows.append(None if isinstance(r, BaseException) else r)
            done += 1
            if done % 500 == 0:
                print(f"[tune]   {done}/{len(jobs)} episodes {time.time() - t0:.0f}s", flush=True)
        return rows

    def run(self, jobs: list[dict]) -> tuple[list[dict], float]:
        rows = self._map(jobs)
        bad = [i for i, r in enumerate(rows) if r is None]
        if bad:
            print(f"[tune] retrying {len(bad)} container failures", flush=True)
            for i, r in zip(bad, self._map([jobs[i] for i in bad])):
                rows[i] = r
        bad = [i for i, r in enumerate(rows) if r is None]
        if bad:
            raise RuntimeError(f"{len(bad)} episodes failed twice on infrastructure; rerun to resume")
        cost = container_cost(rows)
        self.spent += cost
        return rows, cost  # type: ignore[return-value]


RATE_H = 1.0 * 0.0472 + 2.0 * 0.008     # $/h of one modal_tune container (1 physical core, 2 GiB)
OVERHEAD_S = 45.0                       # cold start + scaledown window per container and batch


def container_cost(rows: Sequence[dict]) -> float:
    """Billed container time ~ each host's busy span in this batch + a start/scaledown overhead (conservative)."""
    span: dict[str, list[float]] = {}
    for r in rows:
        h = r.get("host", "")
        a, b = r.get("t_start"), r.get("t_end")
        if a is None or b is None:
            continue
        s = span.setdefault(h, [a, b])
        s[0], s[1] = min(s[0], a), max(s[1], b)
    busy = sum(b - a for a, b in span.values())
    return (busy + OVERHEAD_S * len(span)) / 3600 * RATE_H


# ---------------------------------------------------------------------------------------------- statistics
def is_public(task: str) -> bool:
    return task in PUBLIC


def weighted_mean(rows: Sequence[dict]) -> float:
    pub = [r["points"] for r in rows if is_public(r["task"])]
    oth = [r["points"] for r in rows if not is_public(r["task"])]
    if pub and oth:
        return PUBLIC_WEIGHT * float(np.mean(pub)) + (1 - PUBLIC_WEIGHT) * float(np.mean(oth))
    return float(np.mean(pub or oth))


def summary(rows: Sequence[dict]) -> dict:
    def part(rs):
        if not rs:
            return None
        succ = [r for r in rs if r["success"]]
        return {"n": len(rs), "mean": round(float(np.mean([r["points"] for r in rs])), 3),
                "success": round(len(succ) / len(rs), 3),
                "steps_succ": round(float(np.mean([r["steps"] for r in succ])), 1) if succ else None}
    return {"weighted": round(weighted_mean(rows), 3),
            "public": part([r for r in rows if is_public(r["task"])]),
            "standin": part([r for r in rows if not is_public(r["task"])]),
            "truth": part([r for r in rows if r["state"] == "truth"]),
            "noisy": part([r for r in rows if r["state"] != "truth"]),
            "errors": sum(1 for r in rows if r.get("error")),
            "protective_stops": sum(1 for r in rows if r.get("protective_stop")),
            "stop_limits": sorted({r["protective_stop"].get("limit", "?") for r in rows if r.get("protective_stop")})}


def paired_bootstrap(a: Sequence[dict], b: Sequence[dict], n_boot: int = 10000, seed: int = 0,
                     ci: float = 0.90) -> dict:
    """Weighted mean diff b - a, paired on (task, seed, state); resampling within the public / stand-in strata."""
    ka = {(r["task"], r["seed"], r["state"]): r["points"] for r in a}
    kb = {(r["task"], r["seed"], r["state"]): r["points"] for r in b}
    keys = sorted(set(ka) & set(kb))
    d_pub = np.array([kb[k] - ka[k] for k in keys if is_public(k[0])])
    d_oth = np.array([kb[k] - ka[k] for k in keys if not is_public(k[0])])
    rng = np.random.default_rng(seed)

    def wmean(dp, do):
        if len(dp) and len(do):
            return PUBLIC_WEIGHT * dp.mean() + (1 - PUBLIC_WEIGHT) * do.mean()
        return (dp if len(dp) else do).mean()
    point = float(wmean(d_pub, d_oth))
    boots = np.empty(n_boot)
    for i in range(n_boot):
        bp = d_pub[rng.integers(0, len(d_pub), len(d_pub))] if len(d_pub) else d_pub
        bo = d_oth[rng.integers(0, len(d_oth), len(d_oth))] if len(d_oth) else d_oth
        boots[i] = wmean(bp, bo)
    lo, hi = np.percentile(boots, [100 * (1 - ci) / 2, 100 * (1 + ci) / 2])
    out = {"n": len(keys), "n_public": len(d_pub), "n_standin": len(d_oth), "diff": round(point, 3),
           "ci": [round(float(lo), 3), round(float(hi), 3)], "ci_level": ci}
    for name, d in (("public", d_pub), ("standin", d_oth)):
        if len(d):
            bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot // 2)])
            out[name] = {"diff": round(float(d.mean()), 3),
                         "ci": [round(float(x), 3) for x in np.percentile(bs, [100 * (1 - ci) / 2, 100 * (1 + ci) / 2])],
                         "wins": int((d > 0.5).sum()), "losses": int((d < -0.5).sum())}
    return out


# ---------------------------------------------------------------------------------------------- driver
def n_stops(rows: Sequence[dict]) -> int:
    return sum(1 for r in rows if r.get("protective_stop"))


def fitness(rows: Sequence[dict], stop_penalty: float) -> float:
    """Leaderboard-weighted points minus `stop_penalty` per protective stop (a stop is a near-certain judged 0 and
    a real-arm protective stop: treated as a hard constraint)."""
    return weighted_mean(rows) - stop_penalty * n_stops(rows)


def cfg_key(cfg: dict) -> str:
    return _h(json.dumps(cfg, sort_keys=True))[:12] if cfg else "default"


def cfg_string(cfg: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in sorted(cfg.items()))


class Run:
    def __init__(self, out: Path, args: argparse.Namespace) -> None:
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        (out / "rows").mkdir(exist_ok=True)
        self.path = out / "state.json"
        self.a = args
        if self.path.exists():
            self.st = json.loads(self.path.read_text())
            print(f"[tune] resuming {out} at gen {self.st['cma']['gen'] if self.st.get('cma') else 0}", flush=True)
        else:
            defaults = teacher_defaults()
            names = (list(PRESETS[args.space]) if args.space in PRESETS
                     else [n for n in args.space.split(",") if n] if args.space else list(DEFAULT_SPACE))
            sets = build_sets(args.pack, args.salt, args.held_tasks, args.tune_seeds, args.select_seeds,
                              args.confirm_seeds, args.public_confirm_seeds, args.states.split(","), args.tune_tasks)
            self.st = {"args": {k: v for k, v in vars(args).items() if k != "func"}, "names": names,
                       "defaults": {n: defaults[n] for n in names}, "sets": sets, "cma": None, "history": [],
                       "cost_usd": 0.0, "phase": "tune", "created": time.strftime("%Y-%m-%d %H:%M:%S")}
            self.save()
        self.space = Space(self.st["names"], {**teacher_defaults(), **self.st["defaults"]})
        self.pen = float(self.st["args"].get("stop_penalty", 0.0))

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.st, indent=1))
        tmp.replace(self.path)

    def rows_path(self, set_name: str, cfg: dict) -> Path:
        return self.out / "rows" / f"{set_name}_{cfg_key(cfg)}.json"

    def evaluate(self, ev: Any, set_name: str, cfgs: list[dict]) -> list[list[dict]]:
        """Rows per cfg on a set (cached per cfg key; all uncached cfgs go out in one fan-out)."""
        eps = self.st["sets"][set_name]
        todo, jobs = [], []
        for c in cfgs:
            if not self.rows_path(set_name, c).exists() and cfg_key(c) not in [cfg_key(t) for t in todo]:
                todo.append(c)
                jobs += [{"task": t, "seed": s, "state": st, "cfg": c, "pack": self.st["args"]["pack"],
                          "nudge": True, "key": cfg_key(c)} for t, s, st in eps]
        if jobs:
            t0 = time.time()
            rows, cost = ev.run(jobs)
            self.st["cost_usd"] = round(self.st["cost_usd"] + cost, 4)
            by = {}
            for r in rows:
                by.setdefault(r["key"], []).append(r)
            for c in todo:
                self.rows_path(set_name, c).write_text(json.dumps(by.get(cfg_key(c), [])))
            errs = sum(1 for r in rows if r.get("error"))
            print(f"[tune] {set_name}: {len(todo)} cfgs x {len(eps)} eps = {len(jobs)} episodes in "
                  f"{time.time() - t0:.0f}s, est ${cost:.3f} (total ${self.st['cost_usd']:.2f}), errors {errs}",
                  flush=True)
            if errs:
                e = next(r for r in rows if r.get("error"))
                print(f"[tune]   e.g. {e['task']} s{e['seed']} {e['state']}: {e['error']}", flush=True)
            self.save()
            if errs > 0.1 * len(rows):      # a broken image/engine, not a bad config: never rank on it
                for c in todo:
                    self.rows_path(set_name, c).unlink(missing_ok=True)
                raise RuntimeError(f"{errs}/{len(rows)} episodes raised; fix the setup and rerun to resume")
        return [json.loads(self.rows_path(set_name, c).read_text()) for c in cfgs]

    # ------------------------------------------------------------------ phases
    def tune(self, ev: Any) -> None:
        if self.st["args"].get("resample"):
            return self.tune_resampled(ev)
        a = self.a
        base = self.evaluate(ev, "tune", [{}])[0]
        f0 = fitness(base, self.pen)
        if not self.st["history"]:
            self.st["history"].append({"gen": 0, "cfg": {}, "key": "default", "fit": f0, "sum": summary(base)})
            print(f"[tune] default: tune weighted {f0:.2f} {summary(base)}", flush=True)
        es = (CMA.from_json(self.st["cma"]) if self.st["cma"]
              else CMA(self.space.encode(self.st["defaults"]), a.sigma, a.pop, seed=a.cma_seed))
        while es.gen < a.gens:
            if self.st["cost_usd"] >= a.max_usd:
                print(f"[tune] budget cap ${a.max_usd} reached (${self.st['cost_usd']:.2f}); stopping the search")
                break
            xs = es.ask()
            cfgs = [self.space.decode(x) for x in xs]
            rows = self.evaluate(ev, "tune", cfgs)
            fits = [fitness(r, self.pen) for r in rows]
            es.tell(xs, [-f + 100.0 * self.space.box_penalty(x) for f, x in zip(fits, xs)])
            for c, f, r in zip(cfgs, fits, rows):
                self.st["history"].append({"gen": es.gen, "cfg": c, "key": cfg_key(c), "fit": f, "sum": summary(r)})
            self.st["cma"] = es.to_json()
            best = max(self.st["history"], key=lambda h: h["fit"])
            print(f"[tune] gen {es.gen}: max {max(fits):.2f} mean {np.mean(fits):.2f} (default {f0:.2f}) "
                  f"best-so-far {best['fit']:.2f} {best['key']} sigma {es.sigma:.3f} ${self.st['cost_usd']:.2f}",
                  flush=True)
            self.save()
        self.st["phase"] = "select"
        self.save()

    def tune_resampled(self, ev: Any) -> None:
        """CMA on fresh tune seeds every generation, the default config re-run on the same seeds in the same batch;
        `adv` = fit - default fit of that generation (what select ranks on)."""
        a = self.a
        es = (CMA.from_json(self.st["cma"]) if self.st["cma"]
              else CMA(self.space.encode(self.st["defaults"]), a.sigma, a.pop, seed=a.cma_seed))
        n_seeds = self.st["args"]["tune_seeds"]
        while es.gen < a.gens:
            if self.st["cost_usd"] >= a.max_usd:
                print(f"[tune] budget cap ${a.max_usd} reached (${self.st['cost_usd']:.2f}); stopping the search")
                break
            g = es.gen + 1
            name = f"tune_g{g}"
            self.st["sets"].setdefault(name, tune_gen_eps(self.st["sets"], g, n_seeds))
            xs = es.ask()
            cfgs = [self.space.decode(x) for x in xs]
            rows = self.evaluate(ev, name, [{}] + cfgs)
            f0, fits = fitness(rows[0], self.pen), [fitness(r, self.pen) for r in rows[1:]]
            es.tell(xs, [-f + 100.0 * self.space.box_penalty(x) for f, x in zip(fits, xs)])
            self.st["history"].append({"gen": g, "cfg": {}, "key": "default", "fit": f0, "adv": 0.0,
                                       "sum": summary(rows[0])})
            for c, f, r in zip(cfgs, fits, rows[1:]):
                self.st["history"].append({"gen": g, "cfg": c, "key": cfg_key(c), "fit": f, "adv": f - f0,
                                           "sum": summary(r)})
            self.st["cma"] = es.to_json()
            best = max((h for h in self.st["history"] if h["cfg"]), key=lambda h: h["adv"])
            print(f"[tune] gen {g}: default {f0:.2f} max {max(fits):.2f} mean {np.mean(fits):.2f} | adv max "
                  f"{max(fits) - f0:+.2f} mean {np.mean(fits) - f0:+.2f} | best adv so far {best['adv']:+.2f} "
                  f"{best['key']} | stops default {rows[0] and summary(rows[0])['protective_stops']} | "
                  f"sigma {es.sigma:.3f} ${self.st['cost_usd']:.2f}", flush=True)
            self.save()
        self.st["phase"] = "select"
        self.save()

    def select(self, ev: Any) -> dict:
        """Top-K distinct configs by tune fitness (advantage over the default of the same generation with
        --resample), plus the CMA mean, re-run on fresh seeds; the best one wins."""
        rank = "adv" if self.st["args"].get("resample") else "fit"
        hist = sorted([h for h in self.st["history"] if h["cfg"]], key=lambda h: -h[rank])
        cands, seen = [], set()
        for h in hist:
            if h["key"] not in seen:
                cands.append(h["cfg"])
                seen.add(h["key"])
            if len(cands) >= self.a.top_k:
                break
        if self.st.get("cma"):
            m = self.space.decode(np.asarray(self.st["cma"]["mean"]))
            if m and cfg_key(m) not in seen:
                cands.append(m)
        rows = self.evaluate(ev, "select", [{}] + cands)
        scores = [fitness(r, self.pen) for r in rows]
        allrows = rows
        table = [{"key": cfg_key(c), "cfg": c, "select": round(s, 3),
                  "tune": next((h["fit"] for h in self.st["history"] if h["key"] == cfg_key(c)), None),
                  "tune_adv": next((h.get("adv") for h in self.st["history"] if h["key"] == cfg_key(c)), None),
                  "stops": summary(r)["protective_stops"]}
                 for c, s, r in zip([{}] + cands, scores, allrows)]
        for t in table:
            print(f"[tune] select {t['key']:12s} tune {t['tune'] if t['tune'] is None else round(t['tune'], 2)} "
                  f"adv {t['tune_adv'] if t['tune_adv'] is None else round(t['tune_adv'], 2)} "
                  f"select {t['select']:.2f} stops {t['stops']}", flush=True)
        best = max(table[1:], key=lambda t: t["select"]) if len(table) > 1 else table[0]
        self.st["select"] = {"table": table, "chosen": best["key"], "chosen_cfg": best["cfg"]}
        self.st["phase"] = "confirm"
        self.save()
        return best["cfg"]

    def confirm(self, ev: Any) -> dict:
        chosen = self.st["select"]["chosen_cfg"]
        base, cand = self.evaluate(ev, "confirm", [{}, chosen])
        pb = paired_bootstrap(base, cand, seed=1)
        res = {"chosen": cfg_key(chosen), "cfg": chosen, "default": summary(base), "candidate": summary(cand),
               "paired": pb, "stops": {"default": n_stops(base), "candidate": n_stops(cand)},
               "pass": bool(pb["ci"][0] > 0 and n_stops(cand) == 0)}
        tname = next((f"tune_g{h['gen']}" if self.st["args"].get("resample") else "tune")
                     for h in self.st["history"] if h["key"] == cfg_key(chosen)) \
            if any(h["key"] == cfg_key(chosen) for h in self.st["history"]) else "tune"
        pt = paired_bootstrap(json.loads(self.rows_path(tname, {}).read_text()),
                              json.loads(self.rows_path(tname, chosen).read_text()), seed=2) \
            if self.rows_path(tname, chosen).exists() and self.rows_path(tname, {}).exists() else None
        ps = paired_bootstrap(*self.evaluate(ev, "select", [{}, chosen]), seed=3)
        res["tune_paired"], res["select_paired"] = pt, ps
        self.st["confirm"] = res
        self.st["phase"] = "done"
        self.save()
        print(f"[tune] confirm (held-out tasks + public, fresh seeds): {json.dumps(pb)}", flush=True)
        if res["pass"]:
            self.write_override(chosen, res)
        else:
            print(f"[tune] no override written (needs held-out paired CI > 0 and 0 candidate stops; stops "
                  f"{res['stops']})", flush=True)
        return res

    def write_override(self, cfg: dict, res: dict) -> Path:
        eng = self.st["args"]["engine"]
        eng = eng if eng in ENGINES else Path(eng).parent.name
        path = ROOT / "configs" / "teacher_tuned" / f"{eng}_{self.out.name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        doc = {"engine": eng, "teacher_rev": self.st["args"].get("repo_rev"), "run": self.out.name, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
               "overrides": cfg, "cfg_string": cfg_string(cfg),
               "evidence": {"confirm_paired": res["paired"], "confirm_default": res["default"],
                            "confirm_candidate": res["candidate"], "select_paired": res["select_paired"],
                            "tune_paired": res["tune_paired"], "sets": {k: self.st["sets"][k] for k in
                                                                         ("held_tasks", "tune_tasks", "seeds")}},
               "note": "TeacherConfig overrides for --cfg (eval tools) / the package teacher. Judged on the "
                       "confirm set: held-out stand-in tasks and fresh seeds, paired vs the default config."}
        path.write_text(json.dumps(doc, indent=1) + "\n")
        self.st["override"] = str(path)
        self.save()
        print(f"[tune] wrote {path}", flush=True)
        return path


def set_engine(engine: str) -> str:
    spec = ENGINES.get(engine)
    path = spec["path"] if spec else engine
    if not (Path(path) / "rc_engine").is_dir():
        raise SystemExit(f"--engine {engine}: no rc_engine/ under {path}")
    os.environ["RC_ENGINE"] = path
    os.environ["RC_TUNE_ENGINE"] = path
    for k, v in (spec["env"] if spec else {}).items():
        os.environ[k] = v
    if spec and "RC_TOOL_MOUNT_YAW" not in spec["env"]:
        os.environ.pop("RC_TOOL_MOUNT_YAW", None)
    return path


def set_repo(repo: str) -> str:
    """Point the tuner (and spawned / Modal workers, via RC_TUNE_REPO) at the teacher repo under test."""
    global ROOT, SUB
    path = Path(repo or HERE).resolve()
    if not (path / "submission" / "teacher" / "ghost" / "fastener_teacher.py").is_file():
        raise SystemExit(f"--repo {path}: no submission/teacher/ghost/fastener_teacher.py")
    os.environ["RC_TUNE_REPO"] = str(path)
    ROOT, SUB = path, path / "submission" / "teacher"
    return path


def repo_rev(path: Path) -> str:
    import subprocess
    try:
        rev = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
        dirty = subprocess.run(["git", "-C", str(path), "status", "--porcelain", "--", "rc", "submission/teacher"],
                               capture_output=True, text=True).stdout
        return rev.strip()[:12] + ("+dirty" if dirty.strip() else "")
    except OSError:
        return "?"


def cmd_run(a: argparse.Namespace) -> None:
    set_engine(a.engine)
    a.repo = str(set_repo(a.repo))
    a.repo_rev = repo_rev(Path(a.repo))
    print(f"[tune] teacher repo {a.repo} @ {a.repo_rev}, engine {a.engine} -> {os.environ['RC_ENGINE']}", flush=True)
    run = Run(Path(a.out), a)
    if run.st["args"]["engine"] != a.engine:
        raise SystemExit(f"{a.out} was started with --engine {run.st['args']['engine']}")
    if run.st["args"].get("repo_rev", a.repo_rev) != a.repo_rev:
        raise SystemExit(f"{a.out} was started on teacher {run.st['args']['repo_rev']}, now {a.repo_rev}")
    ev = (ModalEvaluator(a.max_containers) if a.backend == "modal" else LocalEvaluator(a.workers, a.pack))
    gen_done = (run.st.get("cma") or {}).get("gen", 0)
    if run.st["phase"] != "tune" and a.gens > gen_done:      # extend a finished run: keep the earlier look on record
        run.st.setdefault("looks", []).append({"gen": gen_done, "select": run.st.pop("select", None),
                                               "confirm": run.st.pop("confirm", None)})
        run.st["phase"] = "tune"
        run.save()
        print(f"[tune] extending to {a.gens} gens; confirm looks so far: {len(run.st['looks'])}", flush=True)
    with ev:
        if run.st["phase"] == "tune":
            run.tune(ev)
        if run.st["phase"] == "select":
            run.select(ev)
        if run.st["phase"] == "confirm":
            run.confirm(ev)
    cmd_report(a)


def cmd_report(a: argparse.Namespace) -> None:
    st = json.loads((Path(a.out) / "state.json").read_text())
    hist = st["history"]
    print(f"engine {st['args']['engine']}  teacher {st['args'].get('repo_rev', '?')}  states {st['args']['states']}  "
          f"space {','.join(st['names'])}")
    print(f"phase {st['phase']}  est cost ${st['cost_usd']:.2f}  "
          f"candidates {len(hist)}  sets: tune {len(st['sets']['tune'])} select {len(st['sets']['select'])} "
          f"confirm {len(st['sets']['confirm'])} episodes per cfg")
    gens = sorted({h["gen"] for h in hist})
    for g in gens:
        fs = [h["fit"] for h in hist if h["gen"] == g and h["cfg"]] or [h["fit"] for h in hist if h["gen"] == g]
        d = [h["fit"] for h in hist if h["gen"] == g and not h["cfg"]]
        print(f"  gen {g:2d}: max {max(fs):7.2f} mean {np.mean(fs):7.2f}" + (f"  default {d[0]:7.2f}" if d else ""))
    if st.get("select"):
        print("select:", json.dumps(st["select"]["table"], indent=None)[:2000])
    if st.get("confirm"):
        c = st["confirm"]
        print("confirm default  ", json.dumps(c["default"]))
        print("confirm candidate", json.dumps(c["candidate"]))
        print("confirm paired   ", json.dumps(c["paired"]))
        print("select paired    ", json.dumps(c["select_paired"]))
        print("tune paired      ", json.dumps(c["tune_paired"]))
        print("cfg", cfg_string(c["cfg"]), "PASS" if c["pass"] else "NO PASS", st.get("override", ""))


def cmd_sets(a: argparse.Namespace) -> None:
    set_repo(a.repo)
    s = build_sets(a.pack, a.salt, a.held_tasks, a.tune_seeds, a.select_seeds, a.confirm_seeds,
                   a.public_confirm_seeds, a.states.split(","), a.tune_tasks)
    print(json.dumps({k: s[k] for k in ("held_tasks", "tune_tasks", "seeds")}, indent=1))
    print({k: len(s[k]) for k in ("tune", "select", "confirm")}, "episodes per cfg")


def cmd_episode(a: argparse.Namespace) -> None:
    """One local episode (debugging): --task --seed --state [--cfg k=v,...]."""
    set_engine(a.engine)
    set_repo(a.repo)
    cfg = {}
    for kv in (x for x in a.cfg.split(",") if x):
        k, v = kv.split("=", 1)
        cfg[k] = int(v) if v.lstrip("-").isdigit() else float(v)
    print(json.dumps(run_job({"task": a.task, "seed": a.seed, "state": a.state, "cfg": cfg, "pack": a.pack}),
                     indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--repo", default="", help="teacher repo/worktree under test (default: this one)")
        p.add_argument("--pack", default="configs/fastener_tasks_v3",
                       help="stand-in task pack(s), repo-relative, comma list (e.g. ...v3,configs/fastener_tasks_v4)")
        p.add_argument("--salt", default="tune-v1", help="task split + seed base (change it for a fresh split)")
        p.add_argument("--held-tasks", type=int, default=8, help="stand-ins kept out of tuning (confirm only)")
        p.add_argument("--tune-tasks", type=int, default=0, help="use only the first N tune stand-ins (smoke)")
        p.add_argument("--tune-seeds", type=int, default=3)
        p.add_argument("--select-seeds", type=int, default=4)
        p.add_argument("--confirm-seeds", type=int, default=12, help="seeds per held-out stand-in task")
        p.add_argument("--public-confirm-seeds", type=int, default=16, help="seeds per public task in confirm")
        p.add_argument("--states", default="truth,noisyfx:1.0",
                       help="truth | noisy[:scale] | noisyfx[:scale] (noisy + a 5-7 mm fixture x offset, pre-#36) | "
                            "cam[:scale] (noisy + a 1.5-3 mm fixture offset, post-#36)")
    p = sub.add_parser("run")
    common(p)
    p.add_argument("--out", required=True)
    p.add_argument("--engine", default="a4979fc", help="a4979fc | f864e36 | 8eda78f | path to an engine/ folder")
    p.add_argument("--backend", default="modal", choices=["modal", "local"])
    p.add_argument("--workers", type=int, default=2, help="local backend processes")
    p.add_argument("--max-containers", type=int, default=200)
    p.add_argument("--gens", type=int, default=12)
    p.add_argument("--pop", type=int, default=16)
    p.add_argument("--sigma", type=float, default=0.2, help="CMA step size in the unit box")
    p.add_argument("--cma-seed", type=int, default=0)
    p.add_argument("--top-k", type=int, default=4, help="candidates re-run on the select set")
    p.add_argument("--resample", action="store_true",
                   help="fresh tune seeds every generation (+ the default re-run on them); select ranks on the "
                        "advantage over that default")
    p.add_argument("--space", default="", help="preset robust | speed | finish | all, or a comma list of SPACE names "
                                               "(default: robust)")
    p.add_argument("--stop-penalty", type=float, default=20.0,
                   help="fitness minus this x protective stops (hard constraint: any stop is a big penalty)")
    p.add_argument("--max-usd", type=float, default=30.0, help="stop the search at this estimated spend")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("report")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_report)
    p = sub.add_parser("sets")
    common(p)
    p.set_defaults(func=cmd_sets)
    p = sub.add_parser("episode")
    p.add_argument("--pack", default="configs/fastener_tasks_v3")
    p.add_argument("--engine", default="a4979fc")
    p.add_argument("--repo", default="")
    p.add_argument("--task", default="bolt_to_tray")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--state", default="truth")
    p.add_argument("--cfg", default="")
    p.set_defaults(func=cmd_episode)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
