"""Sim side of learned_grasp: self-supervised grasp trials of thin washers and small nuts from teacher rollouts.

A rollout runs the teacher on a noisy-truth source (camera-like position errors, no in-hand truth), so its grasps
are aimed exactly as on the camera path: hover over the estimate, wrist looks, freeze, descend. At every in-scope
grasp hover (`Teacher._lg_pick`, the learned_grasp decision point) the engine state, the engine's Python state, the
teacher and the source are saved; the wrist frame is rendered (the engine's own `_grab`, JPEG q90 round trip like
the judged wire) and cropped around the estimate; then K candidate grasps (row 0 = the nominal one) are executed
from that state with the teacher's own skills (descend, close, centre squeeze, touch check, soft_final re-grip,
lift 6 cm, carry 10 cm) and labelled from the engine's truth. Everything is restored after each trial, so the
rollout continues as if nothing happened (with probability `explore` it continues with a random candidate instead,
which produces the knocked / re-grasp states the episodes really meet).

Label (success): the part is between the pads, more than 4 cm above where it lay, after the lift AND after the
carry, the teacher's proprio checks (`grasped`) said held throughout, and the touch size check read the right kit.

Not judge-safe (imports the engine through the cell).
"""
from __future__ import annotations

import copy
import io
import math
import time
from typing import Any, Callable

import numpy as np

from rc.oracle import grasp_model as GM
from rc.oracle.fastener_teacher import Teacher

SUB = ("grasped", "touch_ok", "regrip_ok", "lift_held", "carry_held", "steps")


def _jpeg_roundtrip(img: np.ndarray, q: int = 90) -> np.ndarray:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=q, subsampling=0)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def _camera(env, name: str, w: int, h: int) -> dict:
    m, d = env.model, env.data
    i = m.camera(name).id
    T = np.eye(4)
    T[:3, :3] = np.asarray(d.cam_xmat[i]).reshape(3, 3)
    T[:3, 3] = d.cam_xpos[i]
    return {"T": T, "fovy": float(m.cam_fovy[i]), "w": w, "h": h}


class _Snap:
    """Engine (MuJoCo + Python), cell, teacher and source state at one instant; restore() puts all of it back."""

    def __init__(self, cell, teacher, src):
        import mujoco
        self.cell, self.t, self.src = cell, teacher, src
        env = cell.env
        self.env = env
        m, d = env.model, env.data
        self.kind = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.state = np.empty(mujoco.mj_stateSize(m, self.kind))
        mujoco.mj_getState(m, d, self.state, self.kind)
        self._keep = self._keep_list()
        self.env_attrs = {}
        for k, v in env.__dict__.items():
            if isinstance(v, np.ndarray):
                self.env_attrs[k] = v.copy()
            elif isinstance(v, (int, float, bool, str, type(None))):
                self.env_attrs[k] = v
            elif k in self.ENV_COPY:
                self.env_attrs[k] = copy.deepcopy(v, self._memo())
        self.cell_attrs = {k: v for k, v in cell.__dict__.items() if k in ("last", "_obs", "peak_flange")}
        self.t_dict = copy.deepcopy(teacher.__dict__, self._memo())
        self.src_dict = copy.deepcopy(src.__dict__, self._memo())

    ENV_COPY = ("safety_peaks", "_first_met", "protective_stop", "last_eval", "_start_dist", "_start_xy")

    def _memo(self) -> dict:
        return {id(x): x for x in self._keep}

    def _keep_list(self) -> list:
        keep = [self.cell, self.env, self.env.model, self.env.data, self.t.r, self.t.arm, self.t.cfg, self.src]
        truth = getattr(self.src, "truth", None)
        if truth is not None:
            keep += [truth.cell]
        env = self.env
        for k in ("_speed", "_safety", "_box", "spec", "task", "_parts", "seats", "_renderers"):
            if hasattr(env, k):
                keep.append(getattr(env, k))
        return keep

    def restore(self) -> None:
        import mujoco
        env = self.env
        mujoco.mj_setState(env.model, env.data, self.state, self.kind)
        mujoco.mj_forward(env.model, env.data)
        for k, v in self.env_attrs.items():
            setattr(env, k, v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v, self._memo())
                    if isinstance(v, (dict, list)) else v)
        for k, v in self.cell_attrs.items():
            setattr(self.cell, k, v)
        self.t.__dict__.clear()
        self.t.__dict__.update(copy.deepcopy(self.t_dict, self._memo()))
        self.src.__dict__.clear()
        self.src.__dict__.update(copy.deepcopy(self.src_dict, self._memo()))


def sample_candidates(rng: np.random.Generator, kit_id: str, nc: float, k: int,
                      err_xy: np.ndarray | None = None) -> np.ndarray:
    """K rows (dx, dy, dz, dyaw, close): row 0 nominal, two near the true correction (err_xy, grasp frame), a
    third snapped to the runtime grid, the rest continuous (local, wide to 9 mm, far to 20 mm)."""
    soft = nc > 0
    nut = kit_id.startswith("nut")
    grid = GM.candidate_grid(kit_id, nc)
    rows = [grid[0]]
    if err_xy is not None:
        for _ in range(2):
            dx, dy = np.clip(np.asarray(err_xy[:2], float) + rng.normal(0, 0.0015, 2), -0.03, 0.03)
            rows.append(np.array([dx, dy, 0.0, 0.0, nc if soft else 0.0], float))
    while len(rows) < k:
        u = rng.random()
        if u < 0.33:
            rows.append(grid[rng.integers(1, len(grid))])
            continue
        wide = u > 0.66
        if u > 0.88:
            dx, dy = rng.uniform(-0.02, 0.02, 2)
        elif wide:
            dx, dy = rng.uniform(-0.009, 0.009, 2)
        else:
            dx, dy = np.clip(rng.normal(0, 0.003, 2), -0.009, 0.009)
        dz = rng.choice([0.0, 0.0, 0.0015, rng.uniform(-0.0005, 0.003)])
        dyaw = math.radians(rng.uniform(-25, 25) if nut else rng.uniform(-40, 40)) if rng.random() < 0.6 else 0.0
        cd = (nc if rng.random() < 0.4 else float(rng.uniform(0.003, 0.012))) if soft else 0.0
        rows.append(np.array([dx, dy, dz, dyaw, cd], float))
    return np.asarray(rows, float)


class GraspCapture:
    def __init__(self, cell, sink: Callable[[dict], None], rng: np.random.Generator, k: int = 20,
                 explore: float = 0.25, max_trial_steps: int = 420, tag: dict | None = None):
        self.cell, self.sink, self.rng, self.k = cell, sink, rng, k
        self.explore = explore
        self.max_trial_steps = max_trial_steps
        self.tag = tag or {}
        self.errors: list[str] = []
        self.n_events = 0
        self.n_trials = 0
        self.n_pos = 0
        self.trial_s = 0.0

    # ------------------------------------------------------------------ truth helpers
    def _truth(self, name: str):
        return self.cell.env.part_pose(name)

    def _pad_mid(self, t) -> np.ndarray:
        d = self.cell.env.data
        v = t.r.view
        return 0.5 * (d.geom_xpos[v.pads[0]] + d.geom_xpos[v.pads[1]])

    def _held_truth(self, t, name: str, z0: float) -> bool:
        pos, _ = self._truth(name)
        return bool(float(pos[2]) - z0 > 0.04 and float(np.linalg.norm(pos - self._pad_mid(t))) < 0.035)

    # ------------------------------------------------------------------ one trial
    def _trial(self, t, name: str, kit_id: str, target, width: float, c: np.ndarray, nc: float, centre_plan,
               z0: float) -> dict:
        from rc.common.types import JointDelta
        out = {k: 0 for k in SUB}
        cfg = t.cfg
        k = t.s.parts[name].kit
        g_open = t.preshape(width)

        def gen():
            ps, Rs = t._lg_apply(target, c)
            t._lg_close = float(c[4]) if nc > 0 else None
            t._set_phase(f"descend:{name}")
            yield from t.move((ps, Rs), cfg.v_near, grip=g_open, tol_p=0.001, tol_r=0.01, settle=0.002, max_steps=120)
            t._set_phase(f"close:{name}")
            t._set_soft_gap(k, width)
            yield from t.gripper(0.0, max_steps=30)
            yield from t.hold(2, 0.0)
            t._centred = False
            n_sq, step_deg = centre_plan
            if n_sq and t.grasped(name):
                yield from t.centre_squeeze(name, g_open, n_sq, step_deg)
            if not t.grasped(name):
                return
            out["grasped"] = 1
            out["gap_mm"] = round(1000 * float(t.r.gap()), 2)
            out["touch_ok"] = int(t.touch_mismatch(name, kit_id) is None)
            if cfg.soft_final_depth > 0 and k.shape == "washer" and t._soft_gap is not None and t._soft_close is not None:
                yield from t.gripper(t.r.grip_for_gap(k.width + cfg.soft_final_open), max_steps=16)
                t._soft_gap = max(0.0, k.width - cfg.soft_final_depth)
                t._soft_close = t.r.grip_for_gap(t._soft_gap)
                yield from t.gripper(0.0, max_steps=20)
                yield from t.hold(2, 0.0)
                if not t.grasped(name):
                    return
            out["regrip_ok"] = 1
            t._set_phase(f"lift:{name}")
            yield from t.lift(0.06)
            if not t.grasped(name) or not self._held_truth(t, name, z0):
                return
            out["lift_held"] = 1
            p, R = t.site_cmd()
            d = -np.asarray(p[:2], float)
            d = d / max(1e-9, float(np.linalg.norm(d)))
            dest = np.array([p[0] + 0.10 * d[0], p[1] + 0.10 * d[1], p[2] + 0.03])
            t._set_phase(f"carry:{name}")
            yield from t.move((dest, R), cfg.v_near, grip=t.grip, tol_p=0.005, tol_r=0.05, max_steps=80)
            yield from t.hold(4)
            if t.grasped(name) and self._held_truth(t, name, z0):
                out["carry_held"] = 1

        n = 0
        cell = self.cell
        try:
            for dq, g in gen():
                res = cell.step(JointDelta(np.asarray(dq, float), float(g)))
                n += 1
                if res.done or n >= self.max_trial_steps:
                    if (res.info.get("limits") or {}).get("protective_stop"):
                        out["stop"] = 1
                    break
        except Exception as exc:  # noqa: BLE001
            out["error"] = f"{type(exc).__name__}: {exc}"
        out["steps"] = n
        out["success"] = int(out["grasped"] and out["touch_ok"] and out["regrip_ok"] and out["lift_held"]
                             and out["carry_held"] and not out.get("stop"))
        return out

    # ------------------------------------------------------------------ one event
    def capture(self, t, name: str, kit_id: str, target, width: float):
        """Run the trials at this hover; returns the candidate the rollout should continue with (None = nominal)."""
        env = self.cell.env
        src = t.src
        base = np.asarray(getattr(getattr(src, "truth", src), "_base", np.zeros(3)), float)
        snap = _Snap(self.cell, t, src)
        from rc_engine.cameras import frame_size
        w, h = frame_size("wrist")
        img = _jpeg_roundtrip(env._grab(env.data, "wrist", (w, h)))
        cam = _camera(env, "wrist", w, h)
        est = np.asarray(t.pose(name)[0], float)
        centre = est + base
        crop = GM.wrist_crop(img, cam, centre, store=True)
        if crop is None:
            return None
        k = t.s.parts[name].kit
        nc = t._nominal_close(k)
        tp, tR = self._truth(name)
        ps, Rs = (np.asarray(x, float) for x in target)
        ex, ey = Rs[:, 0].copy(), Rs[:, 1].copy()
        ex[2] = ey[2] = 0.0
        ex /= np.linalg.norm(ex)
        ey /= np.linalg.norm(ey)
        err = np.asarray(tp, float) - centre
        yaw_err = 0.0
        if k.shape == "nut":
            Re = np.asarray(t.pose(name)[1], float)
            ye, yt = math.atan2(Re[1, 0], Re[0, 0]), math.atan2(tR[1, 0], tR[0, 0])
            yaw_err = (yt - ye + math.pi / 6) % (math.pi / 3) - math.pi / 6
        centre_plan = getattr(t, "_centre_plan", (0, 0.0))
        cands = sample_candidates(self.rng, kit_id, nc, self.k, np.array([err @ ex, err @ ey]))
        z0 = float(tp[2])
        rows = []
        t0 = time.time()
        try:
            for c in cands:
                snap.restore()
                rows.append(self._trial(t, name, kit_id, target, width, c, nc, centre_plan, z0))
        finally:
            snap.restore()
        self.trial_s += time.time() - t0
        self.n_events += 1
        self.n_trials += len(rows)
        lab = np.array([r["success"] for r in rows], np.int8)
        self.n_pos += int(lab.sum())
        flat = not (k.shape == "nut" and abs(float(width) - float(k.across_flats)) > 1e-6)
        rec = {"crop": crop, "ctx": GM.ctx_vec(kit_id, GM.cam_height(cam, centre), flat, nc > 0), "cands": cands,
               "label": lab, "sub": np.array([[r.get(s, 0) for s in SUB] for r in rows], np.int16),
               "err": np.array([err @ ex, err @ ey, err[2], yaw_err], np.float32),
               "meta": {**self.tag, "part": name, "kit": kit_id, "step": int(t.step), "event": self.n_events,
                        "attempt": int(t.trace.attempts.get(name, 0)), "nc": nc, "flat": int(flat),
                        "trial_errors": [r["error"] for r in rows if "error" in r][:3],
                        "stops": int(sum(r.get("stop", 0) for r in rows)),
                        "gap_mm": [r.get("gap_mm") for r in rows]}}
        self.sink(rec)
        if self.rng.random() < self.explore:
            i = int(self.rng.integers(1, len(cands)))
            return cands[i]
        return None


class CaptureTeacher(Teacher):
    """The teacher with the learned_grasp decision point hooked to a GraspCapture."""
    cap: GraspCapture | None = None

    def _lg_pick(self, name, target, width):
        kit_id = self._lg_scope(name, width)
        cap = type(self).cap
        if kit_id is None or cap is None:
            return None
        try:
            c = cap.capture(self, name, kit_id, target, width)
        except Exception as exc:  # noqa: BLE001
            cap.errors.append(f"capture: {type(exc).__name__}: {exc}")
            return None
        if c is None:
            return None
        nc = self._nominal_close(self.s.parts[name].kit)
        self._lg_close = float(c[4]) if nc > 0 else None
        return self._lg_apply(target, c)


def _stale_source(cell, spec, seed: int, p_stale: float, p_far: float = 0.0):
    """NoisyTruthSource whose hover re-look, with probability p_stale, does NOT update the estimate (it keeps the
    far, step-0-sized bias): the stale track that makes the teacher miss at the same spot again; with probability
    p_far the track is mis-bound: the estimate sits 4-15 cm away from the part (nothing, or another part, under
    the gripper)."""
    import math as _m
    from rc.oracle.fastener_noisy import NoisyTruthSource
    from rc.oracle.fastener_state import Hint

    class StaleNoisySource(NoisyTruthSource):
        def hint(self, event, part, step):
            if event == Hint.HOVER and part and part in self.bias:
                u = self.rng.random()
                if u < p_far:
                    self.hints.append((step, event, part))
                    r, a = self.rng.uniform(0.04, 0.15), self.rng.uniform(0, 2 * _m.pi)
                    self.bias[part] = (np.array([r * _m.cos(a), r * _m.sin(a), 0.0]), self.bias[part][1])
                    return
                if u < p_far + p_stale:
                    self.hints.append((step, event, part))
                    return
            super().hint(event, part, step)

    return StaleNoisySource(cell, spec, seed=seed)


def rollout(cell, task_id: str, seed: int, cap: GraspCapture, noise_scale: float = 1.4, profile: str = "public",
            max_steps: int = 1200, cfg=None, p_stale: float = 0.0, p_far: float = 0.0) -> dict:
    """One teacher episode on a noisy-truth source with the capture hooked in."""
    from rc.common.types import JointDelta
    from rc.oracle.fastener_engine import SimRobot
    from rc.oracle.fastener_noisy import NoiseSpec
    t0 = time.time()
    cell._get(task_id).profile = profile
    cell.reset(task_id, seed)
    spec = NoiseSpec().scaled(noise_scale)
    src = _stale_source(cell, spec, seed * 31 + 7, p_stale, p_far)
    CaptureTeacher.cap = cap
    teacher = CaptureTeacher(src, SimRobot(cell.env), cfg, rng=np.random.default_rng(seed + 7919))
    gen = teacher.actions()
    res, error, steps = None, None, 0
    ev0, tr0 = cap.n_events, cap.n_trials
    try:
        for steps in range(1, max_steps + 1):
            dq, g = next(gen)
            res = cell.step(JointDelta(np.asarray(dq, float), float(g)))
            if res.done:
                break
    except StopIteration:
        pass
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
    return {"task": task_id, "seed": seed, "profile": profile, "p_stale": p_stale, "success": bool(res.success) if res else False,
            "score": float(res.info.get("score", 0.0)) if res else 0.0, "steps": steps, "error": error,
            "events": cap.n_events - ev0, "trials": cap.n_trials - tr0, "wall_s": round(time.time() - t0, 2)}


__all__ = ["GraspCapture", "CaptureTeacher", "rollout", "sample_candidates", "SUB"]
