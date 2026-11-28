"""Profile camera-path episodes of the judge-time package: per-/act latency, per-component perception time, and the
tripod (left/right) calibration error against the simulator's true cameras over the episode.

    python tools/prof_perception.py bolt_and_nut_to_fixture 7001 [--pack P --profile wide] [--out F.json]
    modal run tools/modal_prof.py ...                      (same rows on Modal)

Eval-only: wraps functions of the vendored perception at runtime, never changes them. Rows hold `act` / `full` /
`classical` / `det` / `yolo` / `calib` timing stats (n, sum_s, p50_ms, p95_ms, max_ms), `tri_err_mm` (triangulation
error of a workspace grid through the estimated tripod cameras, per perception refresh) and the episode's score.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "tools"), str(ROOT / "submission" / "teacher"),
           str(ROOT / "submission" / "teacher" / "ghost" / "perception")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_S: dict = {}


def setup(pack: str = "", profile: str = "public", cfg: str = "") -> None:
    import eval_teacher_submission as m
    if "profile" in inspect.signature(m._init).parameters:
        m._init("perception", pack, True, "official", False, cfg, profile)
    else:
        if profile != "public":
            raise SystemExit("this eval_teacher_submission has no --profile support")
        m._init("perception", pack, True, "official", False, cfg)
    if _S.get("wrapped"):          # a later (pack, profile) in the same process: re-init only, wrappers stay
        _S["m"] = m
        return
    from vlm_local.classical import detector as D
    from vlm_local.classical import vision as V
    import policy.teacher as PT
    T: dict = {}
    _S["wrapped"] = True
    _S.update(m=m, T=T, cams=[], step=[-1], acts=[])

    def wrap(mod, name, key, post=None):
        f = getattr(mod, name)

        def g(*a, **kw):
            t = time.perf_counter()
            r = f(*a, **kw)
            T.setdefault(key, []).append((_S["step"][0], time.perf_counter() - t))
            if post:
                post(r)
            return r
        setattr(mod, name, g)

    def rec_cams(r):
        cams = (r or {}).get("cameras") or {}
        _S["cams"].append({"step": _S["step"][0], **{
            k: {"pos": [float(x) for x in c.pos], "mat": [[float(x) for x in row] for row in c.mat],
                "fovy": float(c.fovy_deg), "w": int(c.width), "h": int(c.height)} for k, c in cams.items()}})

    wrap(V, "estimate_scene", "full", rec_cams)
    wrap(V, "_estimate_scene_classical", "classical")
    wrap(V, "_wrist_fixture_hint", "hint")
    wrap(D, "estimate_scene_from_detector", "det")
    wrap(V, "_calibrate_side_camera", "calib")
    try:        # sub9+: the learned state head and the 3-D reconstruction, the teacher's IK / collision search
        if hasattr(D, "_statehead_annotate"):
            wrap(D, "_statehead_annotate", "statehead")
        wrap(D, "reconstruct_scene_3d", "reconstruct")
        import ghost.fastener_teacher as FT
        import ghost.arm as GA
        for cls, names in ((FT.Teacher, ("orient_part",)), (GA.NumpyArm, ("solve", "collisions"))):
            for nm in names:
                f0 = getattr(cls, nm)

                def mk(f0, key):
                    def g(*a, **kw):
                        t = time.perf_counter()
                        r = f0(*a, **kw)
                        T.setdefault(key, []).append((_S["step"][0], time.perf_counter() - t))
                        return r
                    return g
                setattr(cls, nm, mk(f0, nm))
    except Exception as exc:  # noqa: BLE001
        print("[prof] extra wrappers skipped:", repr(exc))
    pv = D._YOLOPartDetector.predict_views

    def pv2(self, imgs):
        t = time.perf_counter()
        r = pv(self, imgs)
        T.setdefault("yolo", []).append((_S["step"][0], time.perf_counter() - t))
        return r
    D._YOLOPartDetector.predict_views = pv2
    act = PT.TeacherPolicy.act

    def act2(self, obs):
        _S["step"][0] = int(obs.get("step", _S["step"][0] + 1)) if isinstance(obs, dict) else _S["step"][0] + 1
        t = time.perf_counter()
        r = act(self, obs)
        T.setdefault("act", []).append((_S["step"][0], time.perf_counter() - t))
        _S["acts"].append(hashlib.sha1(json.dumps(r, sort_keys=True, default=str).encode()).hexdigest()[:12])
        return r
    PT.TeacherPolicy.act = act2


def _truth_cams(cell) -> dict:
    import mujoco
    env = cell.env
    d = None
    for k in dir(env):
        try:
            v = getattr(env, k)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(v, mujoco.MjData):
            d = v
            break
    if d is None:
        return {}
    out = {}
    for nm in ("left", "right"):
        cid = mujoco.mj_name2id(d.model, mujoco.mjtObj.mjOBJ_CAMERA, nm)
        if cid >= 0:
            out[nm] = {"pos": d.cam_xpos[cid].tolist(), "mat": d.cam_xmat[cid].reshape(3, 3).tolist(),
                       "fovy": float(d.model.cam_fovy[cid])}
    return out


def tri_errors(cams: list, truth: dict) -> list:
    """Per refresh: mean/max 3D error (mm) of a workspace grid triangulated through the estimated left/right
    cameras from its true pixels, and its drift against the episode's first calibration."""
    import numpy as np

    def proj(c, P, fovy, w, h):
        pc = (P - np.asarray(c["pos"])) @ np.asarray(c["mat"])
        f = 0.5 * h / np.tan(np.radians(fovy) / 2)
        return np.stack([w / 2 + f * pc[:, 0] / -pc[:, 2], h / 2 - f * pc[:, 1] / -pc[:, 2]], 1)

    def ray(c, uv, fovy, w, h):
        f = 0.5 * h / np.tan(np.radians(fovy) / 2)
        dc = np.stack([(uv[:, 0] - w / 2) / f, -(uv[:, 1] - h / 2) / f, -np.ones(len(uv))], 1)
        dc /= np.linalg.norm(dc, axis=1, keepdims=True)
        return np.asarray(c["pos"]), dc @ np.asarray(c["mat"]).T

    g = np.array([[x, y, z] for x in np.linspace(0.45, 0.95, 6) for y in np.linspace(-0.35, 0.35, 6)
                  for z in (0.0, 0.05)])
    rows, first = [], None
    if "left" not in truth or "right" not in truth:
        return rows
    for c in cams:
        if "left" not in c or "right" not in c:
            continue
        w, h = c["left"]["w"], c["left"]["h"]
        oL, dL = ray(c["left"], proj(truth["left"], g, truth["left"]["fovy"], w, h), c["left"]["fovy"], w, h)
        oR, dR = ray(c["right"], proj(truth["right"], g, truth["right"]["fovy"], w, h), c["right"]["fovy"], w, h)
        P = []
        for a, b in zip(dL, dR):
            t = np.linalg.lstsq(np.stack([a, -b], 1), oR - oL, rcond=None)[0]
            P.append(0.5 * (oL + t[0] * a + oR + t[1] * b))
        P = np.array(P)
        err = 1000 * np.linalg.norm(P - g, axis=1)
        first = P if first is None else first
        drift = 1000 * np.linalg.norm(P - first, axis=1)
        rows.append({"step": c["step"], "err_mean": round(float(err.mean()), 2), "err_max": round(float(err.max()), 2),
                     "drift_mean": round(float(drift.mean()), 2), "drift_max": round(float(drift.max()), 2)})
    return rows


def _stats(xs: list) -> dict:
    v = sorted(x[1] for x in xs)
    if not v:
        return {}
    q = lambda p: v[min(len(v) - 1, int(p * len(v)))]  # noqa: E731
    return {"n": len(v), "sum_s": round(sum(v), 3), "p50_ms": round(1000 * q(.5), 1), "p95_ms": round(1000 * q(.95), 1),
            "max_ms": round(1000 * v[-1], 1)}


def run(task: str, seed: int) -> dict:
    m, T = _S["m"], _S["T"]
    for k in list(T):
        T[k] = []
    _S["cams"].clear()
    _S["acts"].clear()
    _S["step"][0] = -1
    r = m.run_one((task, seed, False))
    truth = _truth_cams(m._W["cell"])
    acts = T.get("act", [])
    return {"task": task, "seed": seed, "success": r.get("success"), "points": r.get("points"),
            "end_reason": r.get("end_reason"), "protective_stop": r.get("protective_stop"), "steps": r.get("steps"),
            "error": r.get("error"), "stats": {k: _stats(v) for k, v in T.items()},
            "act_top": [(s, round(1000 * d, 1)) for s, d in sorted(acts, key=lambda x: -x[1])[:8]],
            "full_steps": [s for s, _ in T.get("full", [])], "act_hashes": list(_S["acts"]),
            "act_digest": hashlib.sha1("".join(_S["acts"]).encode()).hexdigest()[:16], "tri_err_mm": tri_errors(_S["cams"], truth),
            "env": {k: v for k, v in os.environ.items() if k.startswith("RC_") and k not in ("RC_STORE",)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("seed", type=int)
    ap.add_argument("--pack", default="")
    ap.add_argument("--profile", default="public", choices=["public", "wide"])
    ap.add_argument("--cfg", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    os.chdir(ROOT)
    setup(a.pack, a.profile, a.cfg)
    out = run(a.task, a.seed)
    print(json.dumps({k: out[k] for k in ("task", "seed", "success", "points", "end_reason", "steps", "error", "stats",
                                          "act_top", "act_digest")}, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, default=str))


if __name__ == "__main__":
    main()
