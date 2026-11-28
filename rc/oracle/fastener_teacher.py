"""Privileged-state teacher for the fastener tasks (work item B).

A scripted expert that reads the true part, seat and fixture poses from the in-process engine every step and
drives the arm with joint deltas through the official step boundary. It can never be submitted (the judge sends
no true poses). Uses:

1. demonstration data for learned policies (record with `tools/teacher_fastener.py record`),
2. diagnosis: what the teacher solves, a camera policy's failures are perception; what it can't, are skills,
3. coverage of every part x seat combination of the parts package (hidden tasks).

    from rc.sim.tabletop_env import TabletopCell
    from rc.oracle.fastener_teacher import run_episode
    res = run_episode(TabletopCell(render=False), "bolt_and_nut_to_fixture", seed=3, nudge=True)
    res["success"], res["score"], res["steps"]

Skills (all closed-loop on true state, re-planned from the live state after every attempt):
  bolt lying     -> top-down shank grasp near the head
  bolt standing  -> top-down coaxial grasp of the shank (tray goals) or side grasp (hole goals)
  bolt leaning   -> side grasp from the open side of the fixture face
  nut flat       -> top-down grasp across a pair of flats (high on the nut for pockets)
  nut on edge    -> tip it flat with a push, then as flat
  washer         -> top-down grasp across the outer diameter
  place          -> move the *part* (measured in the hand) to its seated pose: tray (lying along the tray, or
                    standing), hole (head up, released with the pads clear of the block top), pocket (flats
                    aligned mod 60 deg, released on the floor)
Engine specifics live in `fastener_engine.py`.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import numpy as np

from .fastener_arm import exp_rot
from .fastener_engine import TABLE_Z, SimRobot, frame, rot_err, rot_z
from .fastener_state import HOLE, POCKET, TRAY, FastenerState, Hint, StateSource, TruthSource

DOWN = np.array([0.0, 0.0, -1.0])
UP = np.array([0.0, 0.0, 1.0])

Action = tuple[np.ndarray, float]


@dataclass
class TeacherConfig:
    v_fast: float = 0.55        # m/s free-space site speed
    w_fast: float = 2.5         # rad/s free-space rotation
    v_near: float = 0.20        # approach speed within a few cm
    v_fine: float = 0.06        # final descent / insertion
    transit_z: float = 0.30     # site height for carrying parts over the scene
    hover: float = 0.07         # pre-grasp height above the grasp pose
    pad_table_clear: float = 0.003   # pad tips this far above the table when grasping
    preshape_margin: float = 0.022   # pre-grasp pad gap: part width + this
    release_margin: float = 0.012    # release gap: part width + this
    max_attempts: int = 4
    look_steps: int = 0         # hold this many steps at the pre-grasp hover (a perception source re-looks)
    # optional action noise (recording recovery data): std of joint-delta noise in rad, probability per step
    noise_std: float = 0.0
    noise_prob: float = 0.0
    noise_burst: int = 6


@dataclass
class Trace:
    phases: list[tuple[int, str]] = field(default_factory=list)
    attempts: dict[str, int] = field(default_factory=dict)
    events: list[str] = field(default_factory=list)


class Teacher:
    """One episode's controller. `actions()` is a generator of (joint_delta[6], gripper) for every step."""

    def __init__(self, source: StateSource, robot: "SimRobot", cfg: TeacherConfig | None = None,
                 rng: np.random.Generator | None = None):
        self.src = source
        self.r = robot
        self.cfg = cfg or TeacherConfig()
        self.rng = rng or np.random.default_rng(0)
        self.arm = robot.arm
        self.q = robot.q_cmd()
        self.s: FastenerState = source.observe(0)
        self.grip = 1.0
        self.step = 0
        self.trace = Trace()
        self.phase = "start"
        self.held: str | None = None
        self.T_sp: tuple[np.ndarray, np.ndarray] | None = None   # part pose in the site frame (p, R)
        self._noise_left = 0
        self._noise_vec = np.zeros(6)

    # ================================================================ low level
    def _set_phase(self, name: str) -> None:
        self.phase = name
        self.trace.phases.append((self.step, name))

    def _emit(self, dq: np.ndarray, grip: float) -> Iterator[Action]:
        cfg = self.cfg
        self.last_clean = np.asarray(dq, float).copy()
        if cfg.noise_std > 0:
            if self._noise_left <= 0 and self.rng.random() < cfg.noise_prob:
                self._noise_left = cfg.noise_burst
                self._noise_vec = self.rng.normal(0, cfg.noise_std, 6)
            if self._noise_left > 0:
                dq = dq + self._noise_vec
                self._noise_left -= 1
        self.grip = float(grip)
        yield np.asarray(dq, float), float(grip)
        self.q = self.r.q_cmd()      # the commanded target after the (clamped, scaled) step
        self.step += 1
        self.s = self.src.observe(self.step)

    def hold(self, n: int, grip: float | None = None) -> Iterator[Action]:
        g = self.grip if grip is None else grip
        for _ in range(n):
            yield from self._emit(np.zeros(6), g)

    def gripper(self, g: float, max_steps: int = 25, min_steps: int = 3) -> Iterator[Action]:
        """Command the gripper and wait until the fingers stop moving."""
        last = None
        for i in range(max_steps):
            yield from self._emit(np.zeros(6), g)
            gap = self.r.gap()
            if i >= min_steps and last is not None and abs(gap - last) < 3e-4:
                break
            last = gap

    def site_cmd(self) -> tuple[np.ndarray, np.ndarray]:
        return self.arm.fk(self.q)

    def move(self, target: Callable[[], tuple[np.ndarray, np.ndarray]] | tuple[np.ndarray, np.ndarray],
             v: float, w: float | None = None, grip: float | None = None, tol_p: float = 0.002,
             tol_r: float = 0.02, max_steps: int = 200, settle: float | None = None,
             stop: Callable[[], bool] | None = None) -> Iterator[Action]:
        """Drive the commanded site pose to `target` (a pose, or a callable re-evaluated every step).
        `settle`: also wait until the live joints are within this (rad) of the command."""
        w = self.cfg.w_fast if w is None else w
        g = self.grip if grip is None else grip
        for _ in range(max_steps):
            p, R = target() if callable(target) else target
            dq, ep, er = self.arm.step_toward(self.q, p, R, v, w)
            if ep < tol_p and er < tol_r:
                if settle is None:
                    return
                if float(np.max(np.abs(self.r.joint_pos() - self.q))) < settle:
                    return
            if stop is not None and stop():
                return
            yield from self._emit(dq, g)

    def move_path(self, waypoints: list[tuple[np.ndarray, np.ndarray, float]], grip: float | None = None,
                  tol_p: float = 0.01, tol_r: float = 0.08) -> Iterator[Action]:
        for p, R, v in waypoints[:-1]:
            yield from self.move((p, R), v, grip=grip, tol_p=tol_p, tol_r=tol_r)
        p, R, v = waypoints[-1]
        yield from self.move((p, R), v, grip=grip)

    # ---------------------------------------------------------------- held-part frame
    def measure_hold(self, name: str) -> None:
        ps, Rs = self.r.site_live()
        pp, Rp = self.pose(name)
        self.T_sp = (Rs.T @ (pp - ps), Rs.T @ Rp)
        self.held = name

    def site_for_part(self, p_part: np.ndarray, R_part: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Site pose that puts the held part at (p_part, R_part)."""
        tp, tR = self.T_sp
        Rs = R_part @ tR.T
        return p_part - Rs @ tp, Rs

    def part_from_site(self, ps: np.ndarray, Rs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tp, tR = self.T_sp
        return ps + Rs @ tp, Rs @ tR

    # ---------------------------------------------------------------- orientation choice
    def orient_part(self, axis_body: np.ndarray, axis_world_options: list[np.ndarray],
                    site_z_pref: list[np.ndarray] | Callable[[np.ndarray], float], p_part: np.ndarray,
                    check_ik: bool = True, n_roll: int = 24) -> tuple[np.ndarray, np.ndarray] | None:
        """Choose a part rotation whose body axis `axis_body` points along one of `axis_world_options`, the free
        roll about that axis chosen for (a) the site z preference (a list of preferred directions, or a cost
        function of the site z), (b) a reachable, collision-free arm pose near the current one (cheap joint
        motion, elbow away from its limit). Returns (R_part, R_site); the arm pose is kept in `self.plan_q`."""
        _tp, tR = self.T_sp
        Rp_now = self.pose(self.held)[1]
        if callable(site_z_pref):
            zcost = site_z_pref
        else:
            prefs = list(site_z_pref)
            zcost = lambda zs: min((1.0 - float(zs @ pr)) + 0.3 * i for i, pr in enumerate(prefs))  # noqa: E731
        cands = []
        for ai, a_star in enumerate(axis_world_options):
            a_now = Rp_now @ axis_body
            v = np.cross(a_now, a_star)
            s, c = float(np.linalg.norm(v)), float(a_now @ a_star)
            if s > 1e-9:
                R0 = exp_rot(v / s * math.atan2(s, c))
            elif c > 0:
                R0 = np.eye(3)
            else:
                perp = np.cross(a_now, [1.0, 0, 0] if abs(a_now[0]) < 0.9 else [0, 1.0, 0])
                R0 = exp_rot(perp / np.linalg.norm(perp) * math.pi)
            for k in range(n_roll):
                Rp = exp_rot(a_star * (2 * math.pi * k / n_roll)) @ R0 @ Rp_now
                Rs = Rp @ tR.T
                cands.append((zcost(Rs[:, 2]) + 0.05 * ai, Rp, Rs))
        cands.sort(key=lambda t: t[0])
        if not check_ik:
            self.plan_q = None
            return cands[0][1], cands[0][2]
        best, best_cost = None, 1e9
        w = np.array([1.0, 1.0, 1.0, 0.4, 0.4, 0.2])
        q_cur = self.q
        seeds = [q_cur, q_cur + np.array([0, 0, 0, 0, 0, math.pi]), q_cur + np.array([0, 0, 0, 0, 0, -math.pi])]
        for zc, Rp, Rs in cands[:12]:
            if zc > cands[0][0] + 0.35:
                break
            ps, _ = self.site_for_part(p_part, Rp)
            for sd in seeds:
                q, ok = self.arm.solve(sd, ps, Rs, iters=150)
                if not ok:
                    continue
                cost = 3.0 * zc + 0.15 * float(np.sum(w * np.abs(q - q_cur))) + 2.0 * max(0.0, abs(q[2]) - 2.4)
                if cost >= best_cost:
                    continue
                if self.r.collisions(q, self.held):
                    continue
                best, best_cost = (Rp, Rs, q), cost
        if best is None:
            return None
        self.plan_q = best[2]
        return best[0], best[1]

    def move_joint(self, q_goal: np.ndarray, frac: float = 0.6, grip: float | None = None,
                   max_steps: int = 200) -> Iterator[Action]:
        """Straight line in joint space at `frac` of the step limits (all joints arrive together)."""
        from .fastener_engine import STEP_SAFE
        g = self.grip if grip is None else grip
        for _ in range(max_steps):
            dq = q_goal - self.q
            k = float(np.max(np.abs(dq) / (frac * STEP_SAFE)))
            if k < 1e-3:
                return
            if k > 1.0:
                dq = dq / k
            yield from self._emit(dq, g)

    # ================================================================ skills: grasping
    def preshape(self, width: float) -> float:
        return self.r.grip_for_gap(width + self.cfg.preshape_margin)

    def _grasp_at(self, name: str, ps: np.ndarray, Rs: np.ndarray, width: float, approach: np.ndarray,
                  hover: float | None = None, track: Callable[[], tuple[np.ndarray, np.ndarray]] | None = None,
                  ) -> Iterator[Action]:
        """Pre-shape, go to hover (back off along -approach), descend, close, verify."""
        cfg = self.cfg
        hv = cfg.hover if hover is None else hover
        g_open = self.preshape(width)
        self._set_phase(f"approach:{name}")
        tgt = track if track is not None else (lambda: (ps, Rs))

        def hover_pose():
            p, R = tgt()
            return p - hv * approach, R

        yield from self.go_high(g_open, hover_pose()[0], hover_pose()[1])
        yield from self.move(hover_pose, cfg.v_fast, grip=g_open, tol_p=0.004, tol_r=0.03)
        self.src.hint(Hint.HOVER, name, self.step)
        if cfg.look_steps:
            yield from self.hold(cfg.look_steps, g_open)
        self._set_phase(f"descend:{name}")
        yield from self.move(tgt, cfg.v_near, grip=g_open, tol_p=0.001, tol_r=0.01, settle=0.002, max_steps=120)
        self._set_phase(f"close:{name}")
        yield from self.gripper(0.0, max_steps=30)
        yield from self.hold(2, 0.0)

    def go_high(self, grip: float, p_next: np.ndarray | None = None, R_next: np.ndarray | None = None
                ) -> Iterator[Action]:
        """Rise to transit height (if low) and travel above the next pose."""
        cfg = self.cfg
        p, R = self.site_cmd()
        far = p_next is not None and float(np.linalg.norm(p_next[:2] - p[:2])) > 0.08
        if far and p[2] < cfg.transit_z - 0.02:
            yield from self.move((np.array([p[0], p[1], cfg.transit_z]), R), cfg.v_fast, grip=grip,
                                 tol_p=0.02, tol_r=0.2)
        if p_next is not None and far:
            z = max(cfg.transit_z, float(p_next[2]))
            yield from self.move((np.array([p_next[0], p_next[1], z]), R_next), cfg.v_fast, grip=grip,
                                 tol_p=0.02, tol_r=0.15)

    def lift(self, dz: float = 0.10, v: float | None = None, back: np.ndarray | None = None) -> Iterator[Action]:
        p, R = self.site_cmd()
        tgt = p + np.array([0, 0, dz]) + (back if back is not None else 0.0)
        yield from self.move((tgt, R), v or self.cfg.v_near, grip=self.grip, tol_p=0.005, tol_r=0.05)

    def grasped(self, name: str) -> bool:
        """Holding from proprio only: the fingers stopped near the part's width (not closed on nothing)."""
        w = self.s.parts[name].kit.width
        gap = self.r.gap()       # reads ~10 mm under the true width while squeezing (linkage compliance)
        return max(0.002, w - 0.016) < gap < w + 0.008

    def pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        ps = self.s.parts[name]
        return ps.pos, ps.R

    def _topdown_R(self, closing: np.ndarray) -> np.ndarray:
        """Site rotation pointing down with pads closing along the horizontal `closing`; of the two signs, the
        one nearer the current wrist roll."""
        c = np.array([closing[0], closing[1], 0.0])
        c /= np.linalg.norm(c)
        _p, Rn = self.site_cmd()
        best = None
        for s in (1.0, -1.0):
            R = frame(z=DOWN, y=s * c)
            cost = float(np.linalg.norm(rot_err(R, Rn)))
            if best is None or cost < best[0]:
                best = (cost, R)
        return best[1]

    def _site_for_pad_tip(self, contact: np.ndarray, Rs: np.ndarray, width: float, tip_z: float) -> np.ndarray:
        """Site position: pads straddle `contact` (xy), pad tips at height tip_z (site z pointing down)."""
        reach = self.r.reach_for_gap(width) + float(self.r.pad_half[1])
        return np.array([contact[0], contact[1], tip_z + reach])

    def pick_lying_bolt(self, name: str) -> Iterator[Action]:
        g = self.s.parts[name].kit
        cfg = self.cfg

        def pose():
            p, R = self.pose(name)
            a = R[:, 0].copy()
            a[2] = 0
            a /= np.linalg.norm(a)
            # pad centre ~ 40% of the way from the bearing face to the tip (toward the head: COM is there)
            s = g.under_head_x - 0.45 * g.length
            c = p + s * R[:, 0]
            Rs = self._topdown_R(np.array([-a[1], a[0], 0.0]))
            tip_z = max(TABLE_Z + cfg.pad_table_clear, float(c[2]) - 0.5 * g.diameter - 0.004)
            return self._site_for_pad_tip(c, Rs, g.diameter, tip_z), Rs

        yield from self._grasp_at(name, *pose(), width=g.diameter, approach=DOWN, track=pose)

    def pick_flat_nut(self, name: str, tip_above_bottom: float) -> Iterator[Action]:
        g = self.s.parts[name].kit
        cfg = self.cfg

        def pose():
            p, R = self.pose(name)
            yaw = math.atan2(R[1, 0], R[0, 0])
            _p, Rn = self.site_cmd()
            cur = math.atan2(Rn[1, 1], Rn[0, 1])          # current closing (site y) yaw
            k = round((cur - yaw) / (math.pi / 3))
            cy = yaw + k * math.pi / 3
            Rs = self._topdown_R(np.array([math.cos(cy), math.sin(cy), 0.0]))
            bottom = float(p[2]) - 0.5 * g.thickness
            tip_z = max(TABLE_Z + cfg.pad_table_clear, bottom + tip_above_bottom)
            return self._site_for_pad_tip(p, Rs, g.across_flats, tip_z), Rs

        yield from self._grasp_at(name, *pose(), width=g.across_flats, approach=DOWN, track=pose)

    def pick_washer(self, name: str) -> Iterator[Action]:
        g = self.s.parts[name].kit
        cfg = self.cfg

        def pose():
            p, R = self.pose(name)
            _p, Rn = self.site_cmd()
            Rs = self._topdown_R(Rn[:, 1])
            bottom = float(p[2]) - 0.5 * g.thickness
            return self._site_for_pad_tip(p, Rs, g.outer_diameter, max(TABLE_Z + 0.0008, bottom + 0.0008)), Rs

        yield from self._grasp_at(name, *pose(), width=g.outer_diameter, approach=DOWN, track=pose)

    def pick_standing_bolt_coaxial(self, name: str) -> Iterator[Action]:
        """Bolt on its head, shank up: pads around the top of the shank, site pointing down the axis."""
        g = self.s.parts[name].kit

        def pose():
            p, R = self.pose(name)
            tip = p + g.tip_x * R[:, 0]
            axis_down = R[:, 0]               # head direction (down for a bolt on its head)
            _p, Rn = self.site_cmd()
            Rs = frame(z=axis_down, y=Rn[:, 1])
            reach = self.r.reach_for_gap(g.diameter) + float(self.r.pad_half[1])
            grip_len = min(0.045, 0.6 * g.length)
            ps = tip - Rs[:, 2] * (reach - grip_len)
            return ps, Rs

        yield from self._grasp_at(name, *pose(), width=g.diameter, approach=pose()[1][:, 2], track=pose)

    def pick_side_bolt(self, name: str) -> Iterator[Action]:
        """Tilted bolt (leaning on the fixture, or standing): pads straddle the shank from the open side, site z
        across the shank, pads near their tips."""
        g = self.s.parts[name].kit
        fx = self.s.fixture
        p0, R0 = self.pose(name)
        # approach from the side facing away from the fixture block (toward the robot's side for a standing bolt)
        to_fix = np.array([fx.x - p0[0], fx.y - p0[1], 0.0])
        to_fix /= max(1e-9, float(np.linalg.norm(to_fix)))

        def pose():
            p, R = self.pose(name)
            a = R[:, 0]
            z = to_fix - (to_fix @ a) * a
            if np.linalg.norm(z) < 0.2:
                z = DOWN - (DOWN @ a) * a
            z /= np.linalg.norm(z)
            Rs = frame(z=z, x=a)
            reach_tip = self.r.reach_for_gap(g.diameter) + float(self.r.pad_half[1])
            depth = 0.012                      # bolt axis this far in from the pad tips
            best = None
            for s in np.linspace(g.tip_x + 0.012, g.under_head_x - 0.016, 15):
                c = p + s * a
                ps = c - (reach_tip - depth) * z
                low = self.pad_low_z_free(ps, Rs, g.diameter)
                if low < TABLE_Z + 0.004:
                    continue
                cost = abs(s - 0.0)
                if best is None or cost < best[0]:
                    best = (cost, ps)
            if best is None:
                c = p + (g.under_head_x - 0.016) * a
                best = (0, c - (reach_tip - depth) * z)
            return best[1], Rs

        ps, Rs = pose()
        yield from self._grasp_at(name, ps, Rs, width=g.diameter, approach=Rs[:, 2], hover=0.08, track=pose)

    def pad_low_z_free(self, ps: np.ndarray, Rs: np.ndarray, width: float) -> float:
        """Lowest pad corner for a site pose with the pads closed on a part of `width` (from the calibration)."""
        reach = self.r.reach_for_gap(width)
        hx, hz, hy = self.r.pad_half
        low = 1e9
        for side in (-1, 1):
            cy = side * (0.5 * width + hy)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        c = np.array([sx * hx, cy + sy * hy, reach + sz * hz])
                        low = min(low, float((ps + Rs @ c)[2]))
        return low

    def push_over_nut(self, name: str) -> Iterator[Action]:
        """A nut on one of its side flats: push its top edge along its axis so it falls onto a face."""
        g = self.s.parts[name].kit
        p, R = self.pose(name)
        ax = R[:, 2].copy()
        ax[2] = 0
        ax /= np.linalg.norm(ax)
        fx = self.s.fixture
        away = np.array([p[0] - fx.x, p[1] - fx.y, 0])
        d = ax if ax @ away > 0 else -ax           # push away from the fixture
        self._set_phase(f"push:{name}")
        Rs = self._topdown_R(np.array([-d[1], d[0], 0.0]))   # pads side by side across the push line
        reach = self.r.reach_for_gap(0.0) + float(self.r.pad_half[1])
        top = float(p[2]) + 0.5 * g.across_flats
        z_tip = top - 0.010
        start = p - (0.5 * g.thickness + 0.03) * d
        end = p + (0.5 * g.thickness + 0.02) * d
        yield from self.gripper(0.0, max_steps=12)
        yield from self.go_high(0.0, np.array([start[0], start[1], z_tip + reach + 0.06]), Rs)
        yield from self.move((np.array([start[0], start[1], z_tip + reach + 0.05]), Rs), self.cfg.v_fast, grip=0.0)
        yield from self.move((np.array([start[0], start[1], z_tip + reach]), Rs), self.cfg.v_near, grip=0.0)
        yield from self.move((np.array([end[0], end[1], z_tip + reach]), Rs), 0.10, grip=0.0)
        yield from self.lift(0.08)
        yield from self.hold(10)

    # ================================================================ skills: placing
    def release(self, width: float, back: np.ndarray, n_wait: int = 6) -> Iterator[Action]:
        g = self.r.grip_for_gap(width + self.cfg.release_margin)
        self._set_phase(f"release:{self.held}")
        yield from self.gripper(g, max_steps=15)
        yield from self.hold(n_wait, g)
        p, R = self.site_cmd()
        self.src.hint(Hint.RELEASED, self.held or "", self.step)
        self.held, self.T_sp = None, None
        yield from self.move((p + back, R), self.cfg.v_near, grip=g, tol_p=0.005, tol_r=0.05)

    def carry_to(self, p_part: np.ndarray, Rp: np.ndarray, Rs: np.ndarray, approach_up: float) -> Iterator[Action]:
        """Lift, move in joint space to above the part's target (on the planned IK branch), come down to
        `approach_up` above it."""
        cfg = self.cfg
        ps, _ = self.site_for_part(p_part, Rp)
        above = ps + np.array([0, 0, approach_up])
        p, R = self.site_cmd()
        if p[2] < cfg.transit_z - 0.02:
            yield from self.move((np.array([p[0], p[1], cfg.transit_z]), R), cfg.v_near, grip=0.0, tol_p=0.01,
                                 tol_r=0.3)
        mid = np.array([above[0], above[1], max(cfg.transit_z, above[2])])
        seed = self.plan_q if getattr(self, "plan_q", None) is not None else self.q
        q_mid, ok = self.arm.solve(seed, mid, Rs, iters=200)
        if ok:
            yield from self.move_joint(q_mid, frac=0.55, grip=0.0)
        yield from self.move((mid, Rs), cfg.v_fast, w=cfg.w_fast, grip=0.0, tol_p=0.005, tol_r=0.03,
                             max_steps=150)
        yield from self.move((above, Rs), cfg.v_near, grip=0.0, tol_p=0.003, tol_r=0.02)

    def place_tray(self, name: str, seat) -> Iterator[Action]:
        g = self.s.parts[name].kit
        self.measure_hold(name)
        fy = np.array([-math.sin(seat.yaw), math.cos(seat.yaw), 0.0])
        Rp_now = self.pose(name)[1]
        self._set_phase(f"carry:{name}")
        if g.shape == "bolt":
            standing = float(Rp_now[2, 0]) < -0.8
            if standing:
                axis_opts, z = [np.array([0, 0, -1.0])], seat.floor_z + 0.5 * (g.length + g.head_height) + 0.004
            else:
                axis_opts, z = [fy, -fy], seat.floor_z + 0.5 * g.across_flats + 0.006
            body_axis = np.array([1.0, 0, 0])
        else:
            axis_opts, z = [UP, -UP], seat.floor_z + 0.5 * g.thickness + 0.005
            body_axis = np.array([0, 0, 1.0])
        centre = np.array([seat.xy[0], seat.xy[1], z])
        ch = self.orient_part(body_axis, axis_opts, [DOWN], centre)
        if ch is None:
            ch = self.orient_part(body_axis, axis_opts, [DOWN], centre, check_ik=False)
        Rp, Rs = ch
        yield from self.carry_to(centre, Rp, Rs, approach_up=0.06)
        self._set_phase(f"lower:{name}")
        yield from self.move(lambda: self.site_for_part(centre, Rp), self.cfg.v_near, grip=0.0, tol_p=0.002,
                             tol_r=0.02, settle=0.01, max_steps=80)
        yield from self.release(g.width, back=-0.08 * Rs[:, 2])

    def place_hole(self, name: str, seat) -> Iterator[Action]:
        g = self.s.parts[name].kit
        self.measure_hold(name)
        fx = self.s.fixture
        top = seat.top_z
        sink = float(np.clip(seat.radius + seat.chamfer - g.across_flats / math.sqrt(3.0), 0.0, seat.chamfer))
        rest_uh = top - sink
        # headings for the (horizontal) site z: away from the robot along the fixture x first
        hx = np.array([math.cos(fx.yaw), math.sin(fx.yaw), 0.0])
        hy = np.array([-math.sin(fx.yaw), math.cos(fx.yaw), 0.0])
        rad = np.array([seat.xy[0], seat.xy[1], 0.0])
        rad /= np.linalg.norm(rad)
        prefs = [hx, rad, (hx - hy) / math.sqrt(2), (hx + hy) / math.sqrt(2), -hy]
        c_xy = np.array(seat.xy)

        def centre_for(uh_z):
            return np.array([c_xy[0], c_xy[1], uh_z - g.under_head_x])

        pre = centre_for(top + (-g.tip_x + g.under_head_x) + 0.020)   # tip 20 mm above the top face
        self._set_phase(f"carry:{name}")
        horiz = lambda zs: abs(float(zs[2]))  # noqa: E731
        ch = self.orient_part(np.array([1.0, 0, 0]), [UP], horiz, pre, n_roll=36)
        if ch is None:
            self.trace.events.append(f"{self.step}: no IK for hole insert, unchecked")
            ch = self.orient_part(np.array([1.0, 0, 0]), [UP], horiz, pre, check_ik=False)
        Rp, Rs = ch
        yield from self.carry_to(pre, Rp, Rs, approach_up=0.05)
        yield from self.move(lambda: self.site_for_part(pre, Rp), self.cfg.v_near, grip=0.0, tol_p=0.0015,
                             tol_r=0.015, settle=0.01, max_steps=60)
        # fine xy alignment of the measured part over the hole (corrects sag / grasp slip)
        yield from self.align_part_xy(name, c_xy, pre[2], Rp, steps=12)
        self._set_phase(f"insert:{name}")
        # lowest bearing-face height with the pads clear of the top face
        _ps, _ = self.site_for_part(pre, Rp)
        clear = self.pad_low_z_free(_ps, Rs, g.diameter) - top - 0.004
        uh_release = max(rest_uh + 0.001, (pre[2] + g.under_head_x) - clear)
        tgt = centre_for(uh_release)
        yield from self.move(lambda: self.site_for_part(self._corrected(tgt), Rp), self.cfg.v_fine, grip=0.0,
                             tol_p=0.001, tol_r=0.01, settle=0.01, max_steps=120)
        yield from self.align_part_xy(name, c_xy, tgt[2], Rp, steps=8)
        yield from self.release(g.diameter, back=-0.06 * Rs[:, 2], n_wait=8)

    def _corrected(self, p: np.ndarray) -> np.ndarray:
        return p + getattr(self, "_xy_corr", np.zeros(3))

    def align_part_xy(self, name: str, c_xy: np.ndarray, z: float, Rp: np.ndarray, steps: int) -> Iterator[Action]:
        """Servo the held part's measured axis onto c_xy (integrating the residual into a site offset)."""
        corr = getattr(self, "_xy_corr", np.zeros(3))
        for _ in range(steps):
            pp, _R = self.pose(name)
            e = np.array([c_xy[0] - pp[0], c_xy[1] - pp[1], 0.0])
            corr = corr + 0.5 * e
            corr = np.clip(corr, -0.01, 0.01)
            self._xy_corr = corr
            tgt = np.array([c_xy[0], c_xy[1], z]) + corr
            ps, Rs = self.site_for_part(tgt, Rp)
            dq, _ep, _er = self.arm.step_toward(self.q, ps, Rs, 0.05, 0.5)
            yield from self._emit(dq, 0.0)

    def place_pocket(self, name: str, seat) -> Iterator[Action]:
        g = self.s.parts[name].kit
        self.measure_hold(name)
        Rp_now = self.pose(name)[1]
        yaw_now = math.atan2(Rp_now[1, 0], Rp_now[0, 0])
        k = round((seat.flat_normal_yaw - yaw_now) / (math.pi / 3))
        yaw_t = seat.flat_normal_yaw - k * math.pi / 3
        c = np.array([seat.xy[0], seat.xy[1], seat.floor_z + 0.5 * g.thickness + 0.0008])
        pre = c + np.array([0, 0, seat.top_z - seat.floor_z + 0.012])
        # nut axis up or down (as held), yaw onto the pocket flats
        flip = float(Rp_now[2, 2]) < 0
        Rp = rot_z(yaw_t) @ (np.diag([1.0, -1.0, -1.0]) if flip else np.eye(3))
        Rs = Rp @ self.T_sp[1].T
        self._set_phase(f"carry:{name}")
        yield from self.carry_to(pre, Rp, Rs, approach_up=0.04)
        yield from self.move(lambda: self.site_for_part(pre, Rp), self.cfg.v_near, grip=0.0, tol_p=0.0015,
                             tol_r=0.01, settle=0.01, max_steps=60)
        self._xy_corr = np.zeros(3)
        yield from self.align_part_xy(name, c[:2], pre[2], Rp, steps=10)
        self._set_phase(f"insert:{name}")
        yield from self.move(lambda: self.site_for_part(self._corrected(c), Rp), self.cfg.v_fine, grip=0.0,
                             tol_p=0.001, tol_r=0.01, settle=0.01, max_steps=100)
        yield from self.align_part_xy(name, c[:2], c[2], Rp, steps=6)
        yield from self.release(g.across_flats, back=np.array([0, 0, 0.07]), n_wait=6)

    # ================================================================ goal logic
    def state_of(self, name: str) -> str:
        return self.s.parts[name].cls()

    def seat_ok(self, goal) -> bool:
        """The teacher's own seat test on the state (mirrors the engine's tolerances)."""
        if not goal.seat or goal.part not in self.s.parts:
            return False
        ps, seat = self.s.parts[goal.part], self.s.seats[goal.seat]
        k = ps.kit
        if seat.kind == TRAY:
            pts = [ps.pos] if k.shape != "bolt" else [ps.pos, ps.point(k.head_x), ps.point(k.tip_x)]
            inside = all(abs(u) <= seat.half[0] and abs(v_) <= seat.half[1]
                         for u, v_ in (seat.local(p_[:2]) for p_ in pts))
            return inside and float(ps.pos[2]) - k.lying_radius < seat.top_z + 0.03
        if seat.kind == HOLE and k.shape == "bolt":
            tilt = math.acos(min(1.0, float(ps.R[2, 0])))
            off = max(np.linalg.norm(ps.point(k.tip_x)[:2] - seat.xy), np.linalg.norm(ps.point(k.under_head_x)[:2] - seat.xy))
            sink = float(np.clip(seat.radius + seat.chamfer - k.across_flats / math.sqrt(3.0), 0.0, seat.chamfer))
            tol = max(0.003, 0.5 * (seat.diameter - k.diameter) + 0.0005)
            return tilt < math.radians(10) and off < tol and abs(ps.point(k.under_head_x)[2] - (seat.top_z - sink)) < 0.003
        if seat.kind == POCKET and k.shape == "nut":
            tilt = math.acos(min(1.0, abs(float(ps.R[2, 2]))))
            off = float(np.linalg.norm(ps.pos[:2] - seat.xy))
            err = (ps.yaw - seat.flat_normal_yaw) % (math.pi / 3)
            err = min(err, math.pi / 3 - err)
            corner, apo = k.across_flats / math.sqrt(3.0), 0.5 * seat.across_flats
            fit = max(0.0, math.radians(30) - math.acos(min(1.0, apo / corner)))
            return (tilt < math.radians(10) and off < 0.5 * (seat.across_flats - k.across_flats) + 0.001
                    and abs(float(ps.pos[2]) - (seat.floor_z + 0.5 * k.thickness)) < 0.002 and err < fit + math.radians(1))
        return False

    def do_goal(self, goal) -> Iterator[Action]:
        name, seat = goal.part, self.s.seats[goal.seat] if goal.seat else None
        g = self.s.parts[name].kit
        for attempt in range(self.cfg.max_attempts):
            self.trace.attempts[name] = attempt + 1
            if self.seat_ok(goal):
                return
            self._xy_corr = np.zeros(3)
            st = self.state_of(name)
            self.trace.events.append(f"{self.step}: {name} attempt {attempt + 1} state {st}")
            if g.shape == "nut" and st == "on_edge":
                yield from self.push_over_nut(name)
                continue
            # -------- grasp
            if g.shape == "bolt":
                if st == "lying":
                    yield from self.pick_lying_bolt(name)
                elif st == "standing" and seat is not None and seat.kind == TRAY:
                    yield from self.pick_standing_bolt_coaxial(name)
                else:
                    yield from self.pick_side_bolt(name)
            elif g.shape == "nut":
                tip = (seat.top_z - seat.floor_z + 0.003) if seat is not None and seat.kind == POCKET else 0.004
                yield from self.pick_flat_nut(name, tip)
            else:
                yield from self.pick_washer(name)
            if not self.grasped(name):
                self.trace.events.append(f"{self.step}: {name} grasp missed")
                yield from self.gripper(self.preshape(g.width), max_steps=10)
                yield from self.lift(0.08)
                continue
            self._set_phase(f"lift:{name}")
            yield from self.lift(0.06 if st != "tilted" else 0.05)
            self.src.hint(Hint.GRASPED, name, self.step)
            if not self.grasped(name):
                self.trace.events.append(f"{self.step}: {name} dropped on lift")
                yield from self.hold(8)
                continue
            # -------- place
            if seat is None:
                raise NotImplementedError("washer-on-bolt goals")
            if seat.kind == TRAY:
                yield from self.place_tray(name, seat)
            elif seat.kind == HOLE and g.shape == "bolt":
                if st == "tilted" or st == "standing":
                    # turn it head-up in the air directly (place_hole picks the orientation)
                    pass
                yield from self.place_hole(name, seat)
            elif seat.kind == POCKET:
                yield from self.place_pocket(name, seat)
            else:
                raise NotImplementedError(f"{g.shape} to {seat.kind}")
            yield from self.hold(6)
            yield from self.lift(0.05)
            if self.seat_ok(goal):
                return

    def order_goals(self) -> list:
        goals = list(self.s.goals)
        if self.s.ordered:
            return goals
        # unordered: holes before pockets (a nut in place never blocks a bolt), then tray
        rank = {HOLE: 0, POCKET: 1, TRAY: 2}
        return sorted(goals, key=lambda g: rank.get(self.s.seats[g.seat].kind if g.seat else TRAY, 3))

    def actions(self) -> Iterator[Action]:
        for goal in self.order_goals():
            yield from self.do_goal(goal)
        # park clear of the parts and wait for the hold
        self._set_phase("done")
        p, R = self.site_cmd()
        yield from self.move((np.array([p[0], p[1], max(p[2], 0.25)]), R), self.cfg.v_near, tol_p=0.01, tol_r=0.1)
        while True:
            yield from self.hold(1)


# ==================================================================== episode runner
def run_episode(cell, task_id: str, seed: int, nudge: bool = True, cfg: TeacherConfig | None = None,
                max_steps: int = 1200, recorder: Any = None, stop_on_success: bool = True,
                verbose: bool = False, source: str | Callable[[Any], StateSource] = "truth") -> dict:
    """Run the teacher on `cell` (a TabletopCell) for one seed. Returns success, official score, steps, trace."""
    from rc.common.types import JointDelta

    t0 = time.time()
    obs = cell.reset(task_id, seed, nudge=nudge)
    truth = TruthSource(cell)
    src = truth if source == "truth" else source(cell)
    teacher = Teacher(src, SimRobot(cell.env), cfg, rng=np.random.default_rng(seed + 7919))
    gen = teacher.actions()
    res = None
    error = None
    s0 = truth.observe(0)
    start = {g.part: s0.parts[g.part].cls() for g in s0.goals}
    if recorder is not None:
        recorder.begin(cell, obs, task_id, seed)
    steps = 0
    try:
        for steps in range(1, max_steps + 1):
            dq, g = next(gen)
            res = cell.step(JointDelta(np.asarray(dq, float), float(g)))
            if recorder is not None:
                recorder.add(dq, g, res, teacher.phase, dq_clean=teacher.last_clean)
            if res.done and (stop_on_success or steps >= max_steps):
                break
    except Exception as exc:  # noqa: BLE001  a skill bug ends the episode, recorded as a failure
        import traceback
        error = f"{type(exc).__name__}: {exc}"
        if verbose:
            traceback.print_exc()
    ev = cell.env.evaluate()
    info = res.info if res is not None else {}
    out = {"task": task_id, "seed": seed, "nudge": nudge, "success": bool(res.success) if res else False,
           "score": float(info.get("score", 0.0)), "quality": float(info.get("quality", 0.0)),
           "quality_limit": info.get("quality_limit"), "steps": steps,
           "goals_met": [bool(gs.met) for gs in ev.goals], "goal_parts": [gs.goal.part for gs in ev.goals],
           "start_state": start, "materials": {k: v for k, v in cell.env.materials.items() if k in start},
           "clutter": list(cell.env.active_clutter), "nudged": getattr(cell.env, "nudged", None),
           "violations": list(ev.violations), "attempts": dict(teacher.trace.attempts),
           "events": teacher.trace.events[-12:], "error": error, "wall_s": round(time.time() - t0, 2),
           "noise": {"std": teacher.cfg.noise_std, "prob": teacher.cfg.noise_prob, "burst": teacher.cfg.noise_burst}}
    if recorder is not None:
        recorder.end(out)
    return out
