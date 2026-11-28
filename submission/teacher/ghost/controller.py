"""Glue between the policy wrapper and the vendored teacher: `make_controller(view, state)` -> object with
`step(state, view) -> (dq, grip)`, one call per /act.

The teacher is a generator that reads `source.observe(step)` and `robot.q_cmd()` after every yielded action; here
the source returns the latest perception state handed to `step`, and the robot reads the wrapper's `RuntimeView`
(whose tracked command the wrapper advances with exactly the delta it sends). A finished generator holds still.
"""
from __future__ import annotations

import numpy as np

from .fastener_teacher import Teacher, TeacherConfig
from .robot import JudgeRobot


class _LatestState:
    """StateSource for the teacher: the latest perception state; hints go on to perception (wrist re-looks)."""

    def __init__(self, state, hint_fn=None) -> None:
        self.state = state
        self.hints: list = []
        self.hint_fn = hint_fn

    def observe(self, step: int):
        return self.state

    def hint(self, event: str, part: str, step: int) -> None:
        self.hints.append((step, event, part))
        if self.hint_fn is not None:
            try:
                self.hint_fn(event, part, step)
            except Exception:  # noqa: BLE001  a perception hiccup must not stop the skills
                pass


class TeacherController:
    def __init__(self, view, state, cfg: TeacherConfig | None = None, seed: int = 0, hint_fn=None) -> None:
        self.src = _LatestState(state, hint_fn)
        self.robot = JudgeRobot(view, lambda: self.src.state)
        self.teacher = Teacher(self.src, self.robot, cfg, rng=np.random.default_rng(seed + 7919))
        self.gen = self.teacher.actions()
        self.done = False
        self._grip = 1.0

    def step(self, state, view):
        if state is not None:
            self.src.state = state
        if self.done:
            return np.zeros(6), self._grip
        try:
            dq, g = next(self.gen)
        except StopIteration:
            self.done = True
            return np.zeros(6), self._grip
        self._grip = float(g)
        return np.asarray(dq, float), float(g)

    @property
    def hints(self):
        return self.src.hints


def make_controller(view, state, cfg: TeacherConfig | None = None, hint_fn=None) -> TeacherController:
    return TeacherController(view, state, cfg, hint_fn=hint_fn)
