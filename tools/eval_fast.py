"""Eval-harness speedups and pool-worker helpers for packed evaluation (tools/modal_eval_packed.py).

Nothing here touches the judged package (`submission/teacher`): the only patch is on the HARNESS side, the
`rc.common.types.obs_to_envelope` that `tools/eval_teacher_submission.run_one` calls to build each /act request.

`install_lazy_envelope()` (turned on by `--eval-fast`, default off):
  * the goal view(s) are JPEG-encoded once per episode instead of every step (cache keyed on episode_id, goal camera,
    JPEG quality and an adler32 of the goal pixels, so a new episode or changed goal pixels re-encode);
  * the camera images become a dict that encodes a view the first time the policy reads it. Same encoder, same
    arrays, so every string the policy reads is byte-identical to the eager envelope; views the policy never reads
    are never encoded.
  Keep it OFF for latency audits (act_ms counts decode work the eager envelope did up front) and for envelope-size
  or envelope-content audits.

`deterministic_env()` (turned on by `--deterministic`, default off): pins SIMD paths so rows do not depend on whether
the container landed on an AVX-512 host (without it, physics bits differ between host CPU types).

Pool-worker entry points (spawn-safe: no Modal import):
  worker_init(state, pack, cfg, eval_fast)  -> eval_teacher_submission._init (+ the lazy envelope when eval_fast)
  worker_run(job)                           -> eval_teacher_submission.run_one + state_hash, pid, eval_fast

`state_hash(cell)`: SHA1 (16 hex) of the final MjData qpos/qvel bytes, so two runs of the same (task, seed) can be
diffed exactly and cheaply.
"""
from __future__ import annotations

import hashlib
import os
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_INFO: dict = {"eval_fast": False}


# ----------------------------------------------------------------------------------------------- lazy envelope
class LazyImages(dict):
    """camera -> base64 JPEG, encoded on first read. Every read path returns the encoded string (item access, get,
    values, items, iteration-based copies such as dict(x) / {**x} / json / pickle), never the placeholder."""

    __slots__ = ("_enc", "_q", "_raw")

    def __init__(self, raw: dict, quality: int, enc) -> None:
        super().__init__((k, None) for k in raw)
        self._raw, self._q, self._enc = raw, quality, enc

    def __getitem__(self, k):
        v = dict.__getitem__(self, k)
        if v is None and k in self._raw:
            v = self._enc(self._raw[k], self._q)
            dict.__setitem__(self, k, v)
        return v

    def get(self, k, default=None):
        return self[k] if k in self else default  # noqa: SIM401 (self.get would recurse)

    def __iter__(self):              # overriding tp_iter makes dict(x)/{**x}/update(x) go through keys()+__getitem__
        return iter(list(dict.keys(self)))

    def values(self):
        return [self[k] for k in self]

    def items(self):
        return [(k, self[k]) for k in self]

    def copy(self):
        return {k: self[k] for k in self}

    def pop(self, k, *default):
        if k in self:
            v = self[k]
            dict.pop(self, k)
            return v
        if default:
            return default[0]
        raise KeyError(k)

    def popitem(self):
        k = next(reversed(list(dict.keys(self))))
        return k, self.pop(k)

    def setdefault(self, k, default=None):
        if k in self:
            return self[k]
        dict.__setitem__(self, k, default)
        return default

    def __eq__(self, other):
        return self.copy() == (other.copy() if isinstance(other, LazyImages) else other)

    __hash__ = None

    def __repr__(self) -> str:
        return f"LazyImages({list(dict.keys(self))})"

    def __reduce__(self):
        return (dict, (self.copy(),))


def install_lazy_envelope() -> None:
    """Patch rc.common.types.obs_to_envelope in THIS process (eval harness only). Idempotent."""
    import numpy as np

    import rc.common.types as ty
    if getattr(ty.obs_to_envelope, "_eval_fast", False):
        return
    enc = ty.encode_jpeg_b64
    orig = ty.obs_to_envelope
    cache: dict = {}

    def lazy(obs, episode_id, *, cameras=ty.CAMERAS, goal_camera="overhead", jpeg_quality=ty.JPEG_QUALITY,
             hidden_task=False):
        gi = obs.goal_images or {}
        key = (episode_id, goal_camera, jpeg_quality, hidden_task,
               tuple((r, np.shape(gi[r]), zlib.adler32(np.ascontiguousarray(gi[r]).data)) for r in sorted(gi)))
        if cache.get("key") != key:
            cache.clear()
            cache["env"] = orig(obs, episode_id, cameras=(), goal_camera=goal_camera, jpeg_quality=jpeg_quality,
                                hidden_task=hidden_task)
            cache["key"] = key
        env = dict(cache["env"])                    # same key order as the eager envelope
        if isinstance(env.get("goal"), dict):       # schema v3 multi-view goal: fresh dict per step
            env["goal"] = dict(env["goal"])
        env["step"] = int(obs.step)
        env["task_id"] = "hidden" if hidden_task else obs.task_id
        env["instruction"] = obs.instruction
        env["images"] = LazyImages({c: obs.images[c] for c in cameras if c in obs.images}, jpeg_quality, enc)
        env["proprio"] = obs.proprio.to_json()
        return env

    lazy._eval_fast = True
    lazy._orig = orig
    ty.obs_to_envelope = lazy
    _INFO["eval_fast"] = True


def uninstall_lazy_envelope() -> None:
    import rc.common.types as ty
    if getattr(ty.obs_to_envelope, "_eval_fast", False):
        ty.obs_to_envelope = ty.obs_to_envelope._orig
    _INFO["eval_fast"] = False


# ----------------------------------------------------------------------------------------------- identity hash
def state_hash(cell) -> str | None:
    """SHA1 (first 16 hex) of the final physics state: exact qpos + qvel bytes of the engine's MjData."""
    data = getattr(getattr(cell, "env", None), "data", None)
    if data is None or not hasattr(data, "qpos"):
        return None
    import numpy as np
    h = hashlib.sha1(np.ascontiguousarray(data.qpos).tobytes())
    h.update(np.ascontiguousarray(data.qvel).tobytes())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------------------------- host-independent numerics
OPENCV_AVX512 = "AVX512_SKX,AVX512_COMMON,AVX512_KNL,AVX512_KNM,AVX512_CNL,AVX512_CLX,AVX512_ICL"


def host_has_avx512() -> bool:
    try:
        return "avx512f" in Path("/proc/cpuinfo").read_text()
    except Exception:  # noqa: BLE001
        return False


def deterministic_env() -> dict:
    """Env for WORKER processes (must be set before they import numpy / OpenCV / torch) that pins the SIMD code paths
    which otherwise differ between AVX-512 and AVX2-only hosts: numpy's AVX-512 dispatch (transcendentals, reductions),
    OpenBLAS kernel choice, OpenCV's AVX-512 dispatch, torch CPU kernels. Eval-only; the judged package is untouched.
    Rows from a --deterministic run are comparable across containers; they are NOT bit-comparable with rows from a
    default run on an AVX-512 host (different, equally valid numerics)."""
    env = {"OPENBLAS_CORETYPE": "Haswell", "ATEN_CPU_CAPABILITY": "avx2", "RC_DETERMINISTIC": "1"}
    if host_has_avx512():         # only disable what this host would otherwise dispatch to (numpy errors otherwise)
        try:
            from numpy._core._multiarray_umath import __cpu_dispatch__
        except ImportError:  # numpy < 2
            from numpy.core._multiarray_umath import __cpu_dispatch__
        env["NPY_DISABLE_CPU_FEATURES"] = " ".join(f for f in __cpu_dispatch__ if f.startswith("AVX512"))
        env["OPENCV_CPU_DISABLE"] = OPENCV_AVX512
    return env


DETERMINISTIC_KEYS = ("OPENBLAS_CORETYPE", "ATEN_CPU_CAPABILITY", "RC_DETERMINISTIC", "NPY_DISABLE_CPU_FEATURES",
                      "OPENCV_CPU_DISABLE")


# ----------------------------------------------------------------------------------------------- pool workers
def _paths() -> None:
    os.chdir(str(ROOT))
    for p in (str(ROOT / "submission" / "teacher"), str(ROOT / "tools"), str(ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)


def worker_init(state: str, pack: str, cfg: str, eval_fast: bool = False) -> None:
    """multiprocessing initializer: the same _init call as tools/modal_eval.py's warm container."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)      # container shutdown: no KeyboardInterrupt spew from workers
    _paths()
    import eval_teacher_submission as m
    m._init(state, pack, state == "perception", "official", False, cfg)
    _INFO["cfg"], _INFO["pack"] = cfg, pack
    if eval_fast:
        install_lazy_envelope()


_JOB_CFG: dict = {}


def worker_run(job) -> dict:
    """job = (task, seed, nudge) or (task, seed, nudge, cfg, profile, arm): a per-job TeacherConfig override (on top
    of the run's --cfg), scene profile ("public" | "wide" = the pack's profiles/eval.json) and A/B arm label, so
    paired arms and profiles share one app and its containers."""
    import eval_teacher_submission as m
    job = tuple(job)
    extra = {}
    if len(job) > 3:
        cfg, profile, arm = (list(job[3:]) + ["", "public", ""])[:3]
        # "env.NAME=value" items in the job cfg set environment variables for this job only (flags read per call)
        env = dict(kv[4:].split("=", 1) for kv in cfg.split(",") if kv.startswith("env."))
        cfg = ",".join(kv for kv in cfg.split(",") if kv and not kv.startswith("env."))
        for k in _JOB_CFG.pop("env", ()):
            os.environ.pop(k, None)
        os.environ.update(env)
        _JOB_CFG["env"] = list(env)
        base = _JOB_CFG.setdefault("base", _INFO.get("cfg", ""))
        if _JOB_CFG.get("cur") != cfg:
            m._apply_cfg(",".join(x for x in (base, cfg) if x))
            _JOB_CFG["cur"] = cfg
        if profile == "wide":
            from rc_engine.tasks import variation
            if variation.eval_profile() is None and (not _INFO.get("pack")
                                                     or variation.load_eval_profile(_INFO["pack"]) is None):
                raise SystemExit("profile wide needs a --pack with profiles/eval.json")
            m._W["profile"] = "eval"
        else:
            m._W["profile"] = "public"
        extra = {"arm": arm, "job_cfg": cfg, "profile": profile}
        job = job[:3]
    r = m.run_one(job)
    r.update(extra)
    try:
        r["state_hash"] = state_hash(m._W["cell"])
    except Exception as exc:  # noqa: BLE001
        r["state_hash"] = f"err {type(exc).__name__}"
    r["eval_fast"] = bool(_INFO["eval_fast"])
    r["deterministic"] = os.environ.get("RC_DETERMINISTIC") == "1"
    r["avx512_host"] = host_has_avx512()
    r["pid"] = os.getpid()
    return r


# ----------------------------------------------------------------------------------------------- diffing
IDENTITY_FIELDS = ("success", "points", "steps", "quality", "quality_limit", "goals", "end_reason", "measures",
                   "protective_stop", "peak_flange_mps", "seat_err_mm", "planned", "policy_errors", "error")


TIMING_MARK = "orient search stopped"   # ghost.fastener_teacher orient search: wall-clock bound (plan_soft_s/hard_s)


def timing_bound(r: dict) -> bool:
    """True when the episode's trace shows the teacher's wall-clock-bounded orient search hit its time limit: such
    an episode may legitimately differ between ANY two runs (CPU speed/load), packed or not."""
    return any(TIMING_MARK in str(e) for e in (r.get("events") or []))


def diff_runs(a: list[dict], b: list[dict], fields=IDENTITY_FIELDS, with_hash: bool = True) -> dict:
    """Per-(task, seed, nudge) comparison of two row lists on the deterministic fields (+ state_hash when both
    have it). Returns {"n_common", "identical", "diffs": [...]}; each diff says whether either side hit the
    wall-clock orient bound (`timing_bound`), the one known source of run-to-run variation."""
    key = lambda r: (r["task"], r["seed"], bool(r.get("nudge")))
    A, B = {key(r): r for r in a}, {key(r): r for r in b}
    common = sorted(set(A) & set(B), key=str)
    diffs = []
    for k in common:
        fs = list(fields) + (["state_hash"] if with_hash and A[k].get("state_hash") and B[k].get("state_hash") else [])
        bad = [f for f in fs if A[k].get(f) != B[k].get(f)]
        if bad:
            diffs.append({"key": list(k), "fields": bad, "timing_bound": timing_bound(A[k]) or timing_bound(B[k])})
    return {"n_a": len(A), "n_b": len(B), "n_common": len(common), "identical": len(common) - len(diffs),
            "timing_bound_eps": sum(timing_bound(A[k]) or timing_bound(B[k]) for k in common),
            "diffs_not_timing": sum(not d["timing_bound"] for d in diffs),
            "only_a": len(set(A) - set(B)), "only_b": len(set(B) - set(A)), "diffs": diffs}


if __name__ == "__main__":   # python tools/eval_fast.py A.json B.json  -> identity diff of two eval outputs
    import json

    def _rows(p):
        t = Path(p).read_text()
        if p.endswith(".jsonl"):
            return [json.loads(x) for x in t.splitlines() if x.strip()]
        d = json.loads(t)
        return d["episodes"] if isinstance(d, dict) else d
    out = diff_runs(_rows(sys.argv[1]), _rows(sys.argv[2]))
    print(json.dumps({k: v for k, v in out.items() if k != "diffs"}))
    for d in out["diffs"][:40]:
        print("DIFF", d)
    sys.exit(0 if not out["diffs_not_timing"] and out["only_a"] == out["only_b"] == 0 else 1)
