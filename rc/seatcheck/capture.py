"""Sim side of seatcheck_v1: labelled wrist-view crops of a just-placed part, from teacher rollouts.

At every Hint.VERIFY (the teacher's wrist look ~22 cm above the seat after a release) the engine state is saved
(mjSTATE_INTEGRATION), the placed part is perturbed into 6-8 variants, each variant is settled with a short burst of
raw physics (arm commands held, so nothing else moves), labelled with the ENGINE's own goal test
(`TabletopEnv._goal_ok`, the scorer's predicate) and rendered through the engine's own `_grab` (the pixels the policy
gets). Then the state is restored, so the rollout continues exactly as if nothing happened.

Labels (3 classes):
    0 seated      `_goal_ok(goal)` is true
    1 near-miss   the goal part is there but the test fails, its body origin within 25 mm (xy) and 40 mm (z) of
                  the engine's seated pose (tilted in the bore, on the rim, jammed up the shank, off-centre)
    2 empty       no goal part near the seat (removed, fell away) or an adjacent-size part of the same shape in it

Not judge-safe (imports the engine through the cell).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from rc.oracle.fastener_state import Hint, TruthSource

from .model import KINDS, NEAR_MISS_M, crop_box, crop_img, seat_kind, window_half

LABELS = ("seated", "near_miss", "empty")


@dataclass
class Crop:
    img: np.ndarray            # STORE_PX x STORE_PX RGB (1.5x the model window, for crop jitter at train time)
    label: int
    variant: str
    kind: str
    meta: dict = field(default_factory=dict)


def _quat_axis_angle(axis: np.ndarray, ang: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / (np.linalg.norm(a) or 1.0)
    return np.array([math.cos(ang / 2), *(math.sin(ang / 2) * a)])


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


class SeatCapture:
    """Hooks a rollout (as a TruthSource) and writes labelled crops to `sink(Crop)` at every VERIFY hint."""

    def __init__(self, cell, sink: Callable[[Crop], None], rng: np.random.Generator, n_variants: int = 8,
                 settle_s: float = 0.35, store_px: int = 192, tag: dict | None = None):
        self.cell = cell
        self.sink = sink
        self.rng = rng
        self.n_variants = n_variants
        self.settle_s = settle_s
        self.store_px = store_px
        self.tag = tag or {}
        self.n_events = 0
        self.counts = [0, 0, 0]
        self.errors: list[str] = []

    @property
    def env(self):
        return self.cell.env              # the cell swaps engine envs per task: always the live one

    # ------------------------------------------------------------------ engine helpers
    def _goal(self, part: str):
        for g in self.env.task.goals:
            if g.part == part:
                return g
        return None

    def _set_part(self, name: str, pos: np.ndarray, quat: np.ndarray) -> None:
        d = self.env.data
        a = self.env.part_qpos[name]
        d.qpos[a:a + 3] = pos
        d.qpos[a + 3:a + 7] = quat / np.linalg.norm(quat)
        m = self.env.model
        j = int(np.where(m.jnt_qposadr == a)[0][0])
        v = int(m.jnt_dofadr[j])
        d.qvel[v:v + 6] = 0.0

    def _part_quat(self, name: str) -> np.ndarray:
        a = self.env.part_qpos[name]
        return self.env.data.qpos[a + 3:a + 7].copy()

    def _settle(self, seconds: float) -> None:
        import mujoco
        m, d = self.env.model, self.env.data
        mujoco.mj_forward(m, d)
        for _ in range(max(1, int(seconds / m.opt.timestep))):
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)

    def _remove(self, name: str, k: int = 0) -> None:
        # far off the table, outside every camera: the engine parks inactive clutter below the table the same way
        self._set_part(name, np.array([6.0 + 0.4 * k, 6.0, 3.0]), np.array([1.0, 0, 0, 0]))

    def _decoy_for(self, part: str) -> str | None:
        """A part body of the same shape and the nearest OTHER size (task decoy, clutter or parked pool)."""
        env = self.env
        me = env._parts[part].part
        best = None
        for n in env.part_body:
            if n == part or n not in env._parts:
                continue
            p = env._parts[n].part
            if p.shape != me.shape or p.part_id == me.part_id:
                continue
            gap = abs(_size(p) - _size(me))
            if best is None or gap < best[0]:
                best = (gap, n)
        return best[1] if best else None

    # ------------------------------------------------------------------ labels
    def label(self, goal) -> tuple[int, dict]:
        env = self.env
        ok = bool(env._goal_ok(goal))
        pos, _ = env.part_pose(goal.part)
        sp, _ = env.seated_pose(goal)
        dxy = float(np.linalg.norm(pos[:2] - sp[:2]))
        dz = float(pos[2] - sp[2])
        meas = env.goal_measures(goal)
        info = {"dxy_mm": round(1000 * dxy, 1), "dz_mm": round(1000 * dz, 1),
                "measures": None if meas is None else [(m.label, round(m.err, 5), round(m.tol, 5)) for m in meas]}
        if ok:
            return 0, info
        if dxy < NEAR_MISS_M and abs(dz) < 0.04:
            return 1, info
        return 2, info

    # ------------------------------------------------------------------ variants
    def _plan(self, kind: str, has_decoy: bool) -> list[str]:
        v = ["asis", "seated", "xy", "tilt", "rim", "jam", "removed"]
        v.append("decoy" if has_decoy else self.rng.choice(["xy", "tilt", "rim"]))
        extra = self.n_variants - len(v)
        for _ in range(max(0, extra)):
            v.append(self.rng.choice(["xy", "tilt", "rim", "jam", "seated"]))
        return v[:max(self.n_variants, 1)]

    def _apply(self, variant: str, goal, kind: str) -> dict:
        """Put the scene into `variant` (from the saved state). Returns what was done."""
        env, rng = self.env, self.rng
        name = goal.part
        part = env._parts[name].part
        sp, sq = env.seated_pose(goal)
        sp = np.asarray(sp, float)
        sq = np.asarray(sq, float)
        if variant == "asis":
            return {}
        if variant == "removed":
            self._remove(name)
            self._settle(0.05)
            return {}
        if variant == "decoy":
            dn = self._decoy_for(name)
            self._remove(name)
            dp = env._parts[dn].part
            lift = 0.01 + max(0.0, _height(dp) - _height(part))
            yaw = _quat_axis_angle([0, 0, 1], rng.uniform(0, 2 * math.pi))
            self._set_part(dn, sp + np.array([*rng.normal(0, 0.002, 2), lift]), _qmul(yaw, sq))
            self._settle(self.settle_s + 0.25)
            return {"decoy": dn, "decoy_kit": dp.part_id}
        r_seat = _seat_radius(env, goal)
        if variant == "seated":
            jitter = rng.normal(0, 0.0007, 2)
            yaw = _quat_axis_angle([0, 0, 1], rng.uniform(-0.3, 0.3) if part.shape != "washer" else rng.uniform(0, 6.3))
            self._set_part(name, sp + np.array([*jitter, 0.001]), _qmul(yaw, sq) if part.shape != "nut" else sq)
            self._settle(self.settle_s)
            return {}
        if variant == "xy":
            d = math.exp(rng.uniform(math.log(0.002), math.log(0.020)))
            a = rng.uniform(0, 2 * math.pi)
            self._set_part(name, sp + np.array([d * math.cos(a), d * math.sin(a), 0.004 + 0.3 * d]), sq)
            self._settle(self.settle_s)
            return {"offset_mm": round(1000 * d, 1)}
        if variant == "tilt":
            t = math.radians(rng.uniform(5, 30))
            a = rng.uniform(0, 2 * math.pi)
            q = _qmul(_quat_axis_angle([math.cos(a), math.sin(a), 0.0], t), sq)
            lift = 0.5 * _span(part) * math.sin(t) + 0.003
            self._set_part(name, sp + np.array([*rng.normal(0, 0.003, 2), lift]), q)
            self._settle(self.settle_s if rng.random() < 0.6 else 0.02)    # some stay wedged mid-fall
            return {"tilt_deg": round(math.degrees(t), 1)}
        if variant == "rim":
            a = rng.uniform(0, 2 * math.pi)
            d = r_seat * rng.uniform(0.7, 1.3)
            t = math.radians(rng.uniform(0, 25))
            q = _qmul(_quat_axis_angle([-math.sin(a), math.cos(a), 0.0], t), sq)
            up = 0.0 if kind == "tray" else max(0.0, _rim_lift(env, goal, part))
            self._set_part(name, sp + np.array([d * math.cos(a), d * math.sin(a), up + 0.004]), q)
            self._settle(self.settle_s)
            return {"rim_mm": round(1000 * d, 1)}
        if variant == "jam":
            h = rng.uniform(0.006, 0.035)
            t = math.radians(rng.uniform(3, 18))
            a = rng.uniform(0, 2 * math.pi)
            q = _qmul(_quat_axis_angle([math.cos(a), math.sin(a), 0.0], t), sq)
            self._set_part(name, sp + np.array([*rng.normal(0, 0.002, 2), h]), q)
            self._settle(0.02 if rng.random() < 0.5 else 0.12)            # stuck partway (no full settle)
            return {"jam_mm": round(1000 * h, 1), "tilt_deg": round(math.degrees(t), 1)}
        raise ValueError(variant)

    # ------------------------------------------------------------------ capture
    def capture(self, part: str, step: int) -> int:
        import mujoco
        env = self.env
        goal = self._goal(part)
        if goal is None or not goal.seat:
            return 0
        kind = seat_kind(env.seats[goal.seat].kind, env._parts[part].part.shape, bool(goal.seat))
        m, d = env.model, env.data
        size = mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION)
        saved = np.empty(size)
        mujoco.mj_getState(m, d, saved, mujoco.mjtState.mjSTATE_INTEGRATION)
        n = 0
        has_decoy = self._decoy_for(part) is not None
        self.n_events += 1
        try:
            for vi, variant in enumerate(self._plan(kind, has_decoy)):
                mujoco.mj_setState(m, d, saved, mujoco.mjtState.mjSTATE_INTEGRATION)
                mujoco.mj_forward(m, d)
                try:
                    done = self._apply(variant, goal, kind)
                    lab, info = self.label(goal)
                    if variant in ("removed", "decoy"):
                        lab = 2
                    img = env._grab(d, "wrist", _wrist_size())
                    cam = _camera(env, "wrist", img.shape[1], img.shape[0])
                    centre = _crop_centre(env, goal)
                    box = crop_box(cam, centre, window_half(kind) * 1.5)
                    crop = crop_img(img, box, self.store_px)
                except Exception as exc:  # noqa: BLE001  a variant the physics did not like: skip it
                    self.errors.append(f"{variant}: {type(exc).__name__}: {exc}")
                    continue
                if crop is None:
                    continue
                meta = {**self.tag, "part": part, "kit": env._parts[part].part.part_id, "seat": goal.seat,
                        "step": step, "event": self.n_events, "vi": vi, **done, **info,
                        "cam_h_m": round(float(cam["T"][2, 3] - centre[2]), 3)}
                self.sink(Crop(crop, lab, variant, kind, meta))
                self.counts[lab] += 1
                n += 1
        finally:
            mujoco.mj_setState(m, d, saved, mujoco.mjtState.mjSTATE_INTEGRATION)
            mujoco.mj_forward(m, d)
        return n


class CaptureSource(TruthSource):
    """Truth state, but reported as a camera source (inhand_reliable False) so the teacher makes its VERIFY looks;
    every VERIFY hint triggers a SeatCapture."""

    inhand_reliable = False

    def __init__(self, cell, cap: SeatCapture):
        super().__init__(cell)
        self.cap = cap
        self.n_verify = 0              # VERIFY looks so far

    def hint(self, event: str, part: str, step: int) -> None:
        super().hint(event, part, step)
        if event in (Hint.VERIFY, "verify_sc"):
            self.n_verify += 1
            try:
                self.cap.capture(part, step)
            except Exception as exc:  # noqa: BLE001
                self.cap.errors.append(f"capture: {type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------- geometry helpers
def _size(p) -> float:
    return {"bolt": p.diameter, "nut": p.across_flats, "washer": p.outer_diameter}.get(p.shape, 0.0)


def _height(p) -> float:
    return (p.length + p.head_height) if p.shape == "bolt" else p.thickness


def _span(p) -> float:
    return (p.length + p.head_height) if p.shape == "bolt" else (p.outer_diameter or p.across_flats)


def _seat_radius(env, goal) -> float:
    s = env.seats[goal.seat]
    part = env._parts[goal.part].part
    if s.kind == "hex_pocket":
        return 0.5 * s.across_flats
    if s.kind == "tray":
        return float(min(s.half))
    if part.shape == "washer":
        return 0.5 * part.outer_diameter
    return 0.5 * s.diameter + 0.5 * part.diameter


def _rim_lift(env, goal, part) -> float:
    """How far above its seated pose a part on the seat's mouth sits (it rests on the top face)."""
    s = env.seats[goal.seat]
    sp, _ = env.seated_pose(goal)
    if part.shape == "bolt":
        return float(s.top_z - (sp[2] + part.tip_x)) if s.kind == "hole_vertical" else 0.0
    return float(s.top_z + 0.5 * part.thickness - sp[2])


def _wrist_size() -> tuple[int, int]:
    from rc_engine.cameras import frame_size
    return frame_size("wrist")


def _camera(env, name: str, w: int, h: int) -> dict:
    m, d = env.model, env.data
    i = m.camera(name).id
    T = np.eye(4)
    T[:3, :3] = np.asarray(d.cam_xmat[i]).reshape(3, 3)
    T[:3, 3] = d.cam_xpos[i]
    return {"T": T, "fovy": float(m.cam_fovy[i]), "w": w, "h": h}


def _crop_centre(env, goal) -> np.ndarray:
    s = env.seats[goal.seat]
    z = s.floor_z if s.kind == "tray" else s.top_z
    return np.array([s.xy[0], s.xy[1], z], float)


__all__ = ["SeatCapture", "CaptureSource", "Crop", "LABELS", "KINDS"]


def rollout(cell, task_id: str, seed: int, cap: SeatCapture, max_steps: int = 1200, after_done: int = 150,
            cfg=None) -> dict:
    """rc.oracle.fastener_sim.run_episode with a CaptureSource, but the rollout runs on past success until the
    teacher's next VERIFY look has been captured (or `after_done` more steps): the engine ends an episode the step
    its last goal is met, before the look that would show the final placement."""
    from rc.common.types import JointDelta
    from rc.oracle.fastener_engine import SimRobot
    from rc.oracle.fastener_teacher import Teacher

    t0 = time.time()
    cell.reset(task_id, seed)
    src = CaptureSource(cell, cap)
    teacher = Teacher(src, SimRobot(cell.env), cfg, rng=np.random.default_rng(seed + 7919))
    gen = teacher.actions()
    res, error, steps, done_at, v0 = None, None, 0, None, 0
    try:
        for steps in range(1, max_steps + 1):
            dq, g = next(gen)
            res = cell.step(JointDelta(np.asarray(dq, float), float(g)))
            if res.done and done_at is None:
                done_at, v0 = steps, src.n_verify
                success = bool(res.success)
                score = float(res.info.get("score", 0.0))
            if done_at is not None and (src.n_verify > v0 or steps - done_at >= after_done):
                break
    except StopIteration:
        pass
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
    if done_at is None:
        success = bool(res.success) if res else False
        score = float(res.info.get("score", 0.0)) if res else 0.0
    return {"task": task_id, "seed": seed, "success": success, "score": score, "steps": done_at or steps,
            "steps_run": steps, "error": error, "wall_s": round(time.time() - t0, 2)}
