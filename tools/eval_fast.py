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
import json
import os
import sys
import zlib
from collections import Counter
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


def episode_key(row: dict) -> tuple:
    """Identity shared by legacy single runs, packed A/B plans and factor sweeps."""
    profile = row.get("profile_requested") or row.get("profile") or row.get("profile_played") or "public"
    return (row["task"], row["seed"], bool(row.get("nudge")), row.get("pack") or row.get("pack_dir") or "",
            "eval" if profile == "wide" else profile, row.get("arm") or "", row.get("factor") or "",
            row.get("job_cfg") or "")


def mapped_results(worker, jobs, kwargs, errors):
    """Drain successful Modal results and retain returned exceptions or an interrupted result stream."""
    try:
        for result in worker.map(jobs, kwargs=kwargs, order_outputs=False, return_exceptions=True):
            if isinstance(result, Exception):
                errors.append(repr(result))
                print(f"Evaluation worker failed: {result!r}", flush=True)
            else:
                yield result
    except Exception as exc:
        errors.append(repr(exc))
        print(f"Evaluation result stream failed: {exc!r}", flush=True)


def require_complete_collection(path, planned, rows, errors):
    """Keep partial rows and their exact missing jobs for retry. Only complete runs reach scoring."""
    expected = Counter(episode_key(row) for row in planned)
    observed = Counter(episode_key(row) for row in rows)
    failed = [{"key": episode_key(row), "error": row["error"]} for row in rows if row.get("error")]
    mismatches = []
    for row in rows:
        requested = row.get("profile_requested") or row.get("profile")
        played = row.get("profile_played")
        if requested and played and ("eval" if requested == "wide" else requested) != played:
            mismatches.append({"key": episode_key(row), "requested": requested, "played": played})
    if expected and expected == observed and not errors and not failed and not mismatches:
        return
    collection = {"expected": expected.total(), "received": len(rows), "missing": list((expected - observed).elements()),
                  "unexpected": list((observed - expected).elements()), "container_errors": errors, "failed_rows": failed,
                  "profile_mismatches": mismatches}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"complete": False, "summary": None, "collection": collection, "episodes": rows},
                               indent=1, default=str))
    raise SystemExit(f"Incomplete evaluation: received {len(rows)}/{expected.total()} rows, "
                     f"{len(errors)} container errors, {len(failed)} episode errors. Details: {path}")


def pack_plan_rows(jobs):
    """Three-field legacy jobs and the six-field per-arm plans used on release branches."""
    fields = ("task", "seed", "nudge", "job_cfg", "profile", "arm")
    return (dict(zip(fields, job)) for job in jobs)


def _index_run(rows, side):
    if not rows:
        raise ValueError(f"run {side} has no episode rows")
    index = {}
    for row in rows:
        key = episode_key(row)
        if key in index:
            raise ValueError(f"run {side} repeats episode {key}; rows cannot be paired uniquely")
        if row.get("error"):
            raise ValueError(f"run {side} episode {key} failed: {row['error']}")
        index[key] = row
    return index


def diff_runs(a: list[dict], b: list[dict], fields=IDENTITY_FIELDS, with_hash: bool = True) -> dict:
    """Match each episode across files independently of completion order. Duplicate identities are ambiguous."""
    A, B = _index_run(a, "A"), _index_run(b, "B")
    common = sorted(set(A) & set(B), key=str)
    diffs = []
    for k in common:
        fs = list(fields) + (["state_hash"] if with_hash and A[k].get("state_hash") and B[k].get("state_hash") else [])
        if A[k].get("profile_played") and B[k].get("profile_played"):
            fs.append("profile_played")
        bad = [f for f in fs if A[k].get(f) != B[k].get(f)]
        if bad:
            timed = timing_bound(A[k]) or timing_bound(B[k])
            # A time-limited planner search can alter a trajectory. It cannot change the scene that was loaded.
            diffs.append({"key": list(k), "fields": bad, "timing_bound": timed,
                          "timing_exempt": timed and not {"profile_played", "policy_errors"}.intersection(bad)})
    return {"n_a": len(A), "n_b": len(B), "n_common": len(common), "identical": len(common) - len(diffs),
            "timing_bound_eps": sum(timing_bound(A[k]) or timing_bound(B[k]) for k in common),
            "diffs_not_timing": sum(not d["timing_exempt"] for d in diffs),
            "only_a": len(set(A) - set(B)), "only_b": len(set(B) - set(A)), "diffs": diffs}


if __name__ == "__main__":   # python tools/eval_fast.py A.json B.json  -> identity diff of two eval outputs
    def _rows(p):
        t = Path(p).read_text()
        if p.endswith(".jsonl"):
            return [json.loads(x) for x in t.splitlines() if x.strip()]
        d = json.loads(t)
        if isinstance(d, dict) and d.get("complete") is False:
            raise ValueError(f"{p} is marked incomplete")
        return d["episodes"] if isinstance(d, dict) else d
    try:
        out = diff_runs(_rows(sys.argv[1]), _rows(sys.argv[2]))
    except ValueError as exc:
        sys.exit(str(exc))
    print(json.dumps({k: v for k, v in out.items() if k != "diffs"}))
    for d in out["diffs"][:40]:
        print("DIFF", d)
    sys.exit(0 if not out["diffs_not_timing"] and out["only_a"] == out["only_b"] == 0 else 1)
