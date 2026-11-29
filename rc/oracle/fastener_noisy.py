"""Noisy truth: the true FastenerState degraded to what cameras can honestly give (Ian's board post 01:52 UTC),
so the skills are tested against perception-like errors before the perception adapter lands.

Model per part (all knobs in `NoiseSpec`):
  * position: a persistent bias drawn per part (sigma `pos_far`, clipped at 2.5 sigma), re-drawn smaller
    (`pos_near`) after a wrist re-look (`hover` hint), plus per-observation jitter `pos_jitter`;
  * bolt axis: a persistent tilt/yaw error (`axis_far` deg, `axis_near` after a re-look); roll is meaningless;
  * nut: yaw error (`yaw_err` deg) applied mod 60 (perception reports yaw mod 60 deg); flat/on-edge right;
  * washer: position only;
  * fixture/seats: one bias per episode (`fix_pos` m, `fix_yaw` deg), stable;
  * a part the robot holds is reported where the hand would put it if the grasp went as planned (truth +
    `held_err`), i.e. the teacher's held-part frame has to come from grasp geometry, not from a perfect look;
  * the state refreshes every `period` steps (perception rate), otherwise the last estimate is repeated.

    python tools/teacher_fastener.py eval --state noisy            # default spec
    python tools/teacher_fastener.py eval --state noisy:2.0        # every sigma x2
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .fastener_geom import exp_rot, rot_z
from .fastener_state import BOLT, NUT, FastenerState, FixtureState, Hint, PartState, SeatState, TruthSource


@dataclass
class NoiseSpec:
    pos_far: float = 0.010        # m, sigma of the step-0 position bias (side cameras)
    pos_near: float = 0.0025      # m, after a wrist re-look at the hover pose
    pos_jitter: float = 0.0008    # m, per observation
    axis_far: float = 3.0         # deg, bolt axis error before a re-look
    axis_near: float = 1.5        # deg, after
    yaw_err: float = 4.0          # deg, nut flat yaw (mod 60)
    fix_pos: float = 0.0008       # m per axis (~1.1 mm total; Ian measured 1.4 mm for the classical fixture fit)
    fix_yaw: float = 0.2          # deg
    held_err: float = 0.0015      # m, in-hand pose error of a held part (grasp geometry)
    period: int = 1               # steps between perception refreshes
    swap: str = ""                # "a/b": a size misread; part a is reported where part b is (and b where a is),
                                  # each keeping its own size label (tests the teacher's size check by touch)

    def scaled(self, k: float) -> "NoiseSpec":
        return replace(self, **{f: getattr(self, f) * k for f in ("pos_far", "pos_near", "pos_jitter", "axis_far",
                                                                   "axis_near", "yaw_err", "fix_pos", "fix_yaw",
                                                                   "held_err")})


def _clip_normal(rng, sigma, size=None, k=2.5):
    return np.clip(rng.normal(0.0, sigma, size), -k * sigma, k * sigma)


class NoisyTruthSource:
    def __init__(self, cell, spec: NoiseSpec | None = None, seed: int | None = None):
        self.truth = TruthSource(cell)
        self.spec = spec or NoiseSpec()
        self.rng = np.random.default_rng(seed if seed is not None else (int(getattr(cell, "seed", 0)) * 7 + 13))
        self.hints: list[tuple[int, str, str]] = []
        self.near: set[str] = set()
        self.bias: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.yaw: dict[str, float] = {}
        self.held: str | None = None
        self.last: FastenerState | None = None
        sp = self.spec
        self.fix_d = np.array([*_clip_normal(self.rng, sp.fix_pos, 2), 0.0])
        self.fix_dyaw = math.radians(float(_clip_normal(self.rng, sp.fix_yaw)))
        s0 = self.truth.observe(0)
        f = s0.fixture
        c, sn = math.cos(self.fix_dyaw), math.sin(self.fix_dyaw)
        self.fixture = FixtureState(f.x + self.fix_d[0], f.y + self.fix_d[1], f.yaw + self.fix_dyaw, f.block_top_z,
                                    f.block_x, f.half_footprint)
        self.seats = {}
        for sid, st in s0.seats.items():
            rel = st.xy - np.array([f.x, f.y])
            xy = np.array([f.x, f.y]) + self.fix_d[:2] + np.array([c * rel[0] - sn * rel[1], sn * rel[0] + c * rel[1]])
            self.seats[sid] = replace(st, xy=xy, yaw=st.yaw + self.fix_dyaw,
                                      flat_normal_yaw=st.flat_normal_yaw + self.fix_dyaw)

    def _draw(self, name: str, near: bool) -> None:
        sp = self.spec
        sig = sp.pos_near if near else sp.pos_far
        d = _clip_normal(self.rng, sig, 3)
        d[2] *= 0.3                                   # height is easier (parts rest on known surfaces)
        ang = math.radians(sp.axis_near if near else sp.axis_far)
        self.bias[name] = (d, _clip_normal(self.rng, ang, 3))
        self.yaw[name] = math.radians(float(_clip_normal(self.rng, sp.yaw_err)))

    def hint(self, event: str, part: str, step: int) -> None:
        self.hints.append((step, event, part))
        if event in (Hint.HOVER, Hint.GRASP_HOVER) and part:
            self.near.add(part)
            self._draw(part, near=True)
        elif event == Hint.GRASPED:
            self.held = part
        elif event == Hint.RELEASED:
            self.held = None
            if part:                                   # it moved: the old bias no longer applies
                self.near.discard(part)
                self._draw(part, near=False)

    def observe(self, step: int) -> FastenerState:
        sp = self.spec
        if self.last is not None and sp.period > 1 and step % sp.period:
            self.last.step = step
            return self.last
        s = self.truth.observe(step)
        if sp.swap:
            a, b = sp.swap.split("/")
            if a in s.parts and b in s.parts:
                pa, pb = s.parts[a], s.parts[b]
                s.parts[a] = replace(pb, name=a, kit_id=pa.kit_id, pose_class="")
                s.parts[b] = replace(pa, name=b, kit_id=pb.kit_id, pose_class="")
        parts = {}
        for n, p in s.parts.items():
            if n not in self.bias:
                self._draw(n, near=False)
            d, rv = self.bias[n]
            if n == self.held:
                d = self.bias.setdefault(f"held:{n}", (_clip_normal(self.rng, sp.held_err, 3), np.zeros(3)))[0]
                rv = np.zeros(3)
            pos = p.pos + d + _clip_normal(self.rng, sp.pos_jitter, 3)
            R = p.R
            if p.shape == BOLT:
                R = exp_rot(rv) @ R
            elif p.shape == NUT:
                R = rot_z(0.0 if n == self.held else self.yaw[n]) @ R
            parts[n] = PartState(n, p.kit_id, pos, R, p.pose_class, 0.9 if n in self.near else 0.6, step, p.material)
        if self.held is None:
            for k in [k for k in self.bias if k.startswith("held:")]:
                del self.bias[k]
        out = FastenerState(step, s.task_id, parts, self.seats, self.fixture, s.goals, s.ordered, s.table_z)
        self.last = out
        return out


def factory(scale: float = 1.0, **over):
    """`--state noisy[:scale[:k=v,...]]` for tools/teacher_fastener.py (e.g. noisy:1:swap=bolt/decoy_l)."""
    def make(cell):
        return NoisyTruthSource(cell, replace(NoiseSpec().scaled(scale), **over))
    return make
