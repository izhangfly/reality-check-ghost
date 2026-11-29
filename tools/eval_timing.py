"""Eval-only timing, engine pin and per-row provenance for every in-process harness (issue #120).

Why: harness containers are 3-7x slower than the judge (RTX PRO 6000), so the teacher's wall-clock guards fire in
about half of harness reps and almost never on the judge. That adds pair noise and favours changes that only save
compute. RC_TIME_SCALE (default 5) multiplies every guard of the package under test, so the harness gets roughly the
judge's compute headroom:

    guard                                 submission default   x RC_TIME_SCALE=5
    RC_TEACHER_LEAN_S   (perception off)  35 s per episode     175 s
    RC_TEACHER_HOLD_S   (hold still)      50 s per episode     250 s
    TeacherConfig.plan_soft_s             0.6 s per call       3.0 s
    TeacherConfig.plan_hard_s             2.0 s per call       10.0 s
    TeacherConfig.plan_step_s  (#113)     2.0 s per /act       10.0 s
    TeacherConfig.plan_min_s   (#113)     0.25 s per call      1.25 s

The submission's own defaults are untouched: only the harness process changes them (module globals of
`policy.teacher` and a TeacherConfig.__init__ wrapper). RC_TIME_SCALE=1 = the package's own timings (the old harness
behaviour). The scale always wins over RC_TEACHER_LEAN_S/HOLD_S set in the environment, so it never double-scales.

Engine pin: `require_engine()` refuses to run unless RC_ENGINE points to a pack whose PUBLISHED_FROM is 60b22ac or
b19c5a6 (identical engines; the judged one). PUBLISHED_FROM is looked up in $RC_ENGINE, its parent, or
$RC_ENGINE_PUBLISHED_FROM (Modal images that copy only engine/ set it). RC_ENGINE_ALLOW=<sha prefix,...> adds packs.

Every row gets `timing()`: profile_played (read back at reset), engine sha, weights hash, time scale, the guard
values used and per-guard fire counts (lean, hold steps, orient soft/hard cuts, #113 step-budget cuts).
"""
from __future__ import annotations

import dataclasses
import hashlib
import os
import re
from pathlib import Path

DEFAULT_SCALE = 5.0
ENGINES_OK = ("60b22ac", "b19c5a6")
# guard fields of TeacherConfig scaled by RC_TIME_SCALE (any that the package's TeacherConfig lacks are skipped)
CFG_FIELDS = ("plan_soft_s", "plan_hard_s", "plan_step_s", "plan_min_s")
_STATE: dict = {}


def scale() -> float:
    v = os.environ.get("RC_TIME_SCALE", "")
    s = float(v) if v.strip() else DEFAULT_SCALE
    if not s > 0:
        raise SystemExit(f"RC_TIME_SCALE must be > 0 (got {v!r})")
    return s


# ------------------------------------------------------------------ engine

def engine_sha(engine: str | None = None) -> str | None:
    eng = engine or os.environ.get("RC_ENGINE", "")
    if eng:
        for p in (Path(eng) / "PUBLISHED_FROM", Path(eng).parent / "PUBLISHED_FROM"):
            if p.is_file():
                return p.read_text().strip()
    return os.environ.get("RC_ENGINE_PUBLISHED_FROM", "").strip() or None


def require_engine(engine: str | None = None) -> str:
    """Return the engine's PUBLISHED_FROM sha; SystemExit if RC_ENGINE is missing or not an allowed pack."""
    eng = engine or os.environ.get("RC_ENGINE", "")
    if not eng:
        raise SystemExit("eval_timing: set RC_ENGINE explicitly (the 60b22ac / b19c5a6 practice pack engine dir); "
                         "harnesses refuse to guess the engine")
    if not Path(eng).is_dir():
        raise SystemExit(f"eval_timing: RC_ENGINE={eng} is not a directory")
    sha = engine_sha(eng)
    ok = ENGINES_OK + tuple(x.strip() for x in os.environ.get("RC_ENGINE_ALLOW", "").split(",") if x.strip())
    if not sha or not any(sha.startswith(x) for x in ok):
        raise SystemExit(f"eval_timing: RC_ENGINE={eng} PUBLISHED_FROM={sha!r}, need one of {ok} "
                         "(copy the pack's PUBLISHED_FROM next to engine/ or set RC_ENGINE_PUBLISHED_FROM)")
    _STATE["engine_sha"] = sha
    return sha


# ------------------------------------------------------------------ weights

def weights_hash(wdir: str | None = None) -> str | None:
    """sha256 over (relative path, bytes) of every file in RC_WEIGHTS_DIR, first 16 hex; cached per dir."""
    d = wdir or os.environ.get("RC_WEIGHTS_DIR") or "/weights"
    key = ("wh", d)
    if key in _STATE:
        return _STATE[key]
    p = Path(d)
    if not p.is_dir():
        _STATE[key] = None
        return None
    h = hashlib.sha256()
    for f in sorted(x for x in p.rglob("*") if x.is_file() and "__pycache__" not in x.parts
                    and not x.name.endswith((".mp4", ".pyc"))):
        h.update(str(f.relative_to(p)).encode())
        with f.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    _STATE[key] = h.hexdigest()[:16]
    return _STATE[key]


# ------------------------------------------------------------------ guards

def apply() -> dict:
    """Scale the package's compute guards in this process. Call before the first episode, after the package's
    folder is on sys.path (imports policy.teacher and ghost.fastener_teacher). Idempotent per process."""
    s = scale()
    if _STATE.get("applied") == s:
        return _STATE["guards"]
    import policy.teacher as pt
    src = Path(pt.__file__).read_text()
    guards: dict = {"time_scale": s}
    for env, glob in (("RC_TEACHER_LEAN_S", "EP_LEAN_S"), ("RC_TEACHER_HOLD_S", "EP_HOLD_S")):
        m = re.search(rf'"{env}",\s*"([0-9.]+)"', src)
        if m is None or not hasattr(pt, glob):
            continue
        val = float(m.group(1)) * s            # the package's own default x scale (never the env value)
        os.environ[env] = repr(val)
        setattr(pt, glob, val)
        guards[env] = val
    import ghost.fastener_teacher as ft
    names = {f.name: f.default for f in dataclasses.fields(ft.TeacherConfig)}
    scaled = {k: float(names[k]) * s for k in CFG_FIELDS if k in names}
    if s != 1.0 and scaled and not getattr(ft.TeacherConfig.__init__, "_eval_timing", False):
        orig = ft.TeacherConfig.__init__

        def init(self, *a, **k):
            orig(self, *a, **k)
            for name, val in scaled.items():
                if name not in k:              # an explicit TeacherConfig(plan_*=...) argument stays as given
                    setattr(self, name, val)
        init._eval_timing = True
        ft.TeacherConfig.__init__ = init
    guards.update(scaled)
    _STATE["applied"], _STATE["guards"] = s, guards
    print(f"[eval_timing] RC_TIME_SCALE={s:g}: " + ", ".join(f"{k}={v:g}" for k, v in guards.items()
                                                               if k != "time_scale"), flush=True)
    return guards


class GuardMeter:
    """Per-episode guard fire counter: call `tick(pol)` after every act()."""

    def __init__(self) -> None:
        self.lean_step = None
        self.hold_steps = 0

    def tick(self, pol, step: int) -> None:
        import policy.teacher as pt
        if self.lean_step is None and getattr(pol, "lean", False):
            self.lean_step = step
        if pol.ctrl is not None and pol.ep_compute > pt.EP_HOLD_S:
            self.hold_steps += 1

    def counts(self, pol) -> dict:
        ev = list(pol.ctrl.teacher.trace.events) if pol.ctrl is not None else []
        soft = sum(1 for e in ev if "orient search stopped" in e and "kept best" in e)
        hard = sum(1 for e in ev if "orient search stopped" in e and "nothing found" in e)
        return {"lean": int(self.lean_step is not None), "lean_step": self.lean_step,
                "hold_steps": self.hold_steps, "hold": int(self.hold_steps > 0),
                "plan_soft": soft, "plan_hard": hard,
                "any": int(self.lean_step is not None or self.hold_steps > 0 or soft + hard > 0),
                "ep_compute_s": round(float(getattr(pol, "ep_compute", 0.0)), 2)}


def profile_played(cell) -> str | None:
    """The scene profile the engine actually drew this episode (read after reset)."""
    ep = getattr(getattr(cell, "env", None), "episode", None)
    return getattr(ep, "profile", None)


def row_meta(pol, cell, meter: GuardMeter, played: str | None) -> dict:
    return {"profile_played": played, "engine_sha": _STATE.get("engine_sha") or engine_sha(),
            "weights_hash": weights_hash(), "time_scale": _STATE.get("applied", scale()),
            "guards_used": _STATE.get("guards"), "guard_fires": meter.counts(pol)}
