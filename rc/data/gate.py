"""Quality gate for oracle episodes before they enter a dataset.

Rejects: early stop (episode cut before done, or no success), regrasp loops (> 2 regrasps), and stalls
(> 1 s = 20 steps before success with no stage progress, no arm motion and no gripper change).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rc.common.types import CONTROL_HZ

MAX_REGRASPS = 2
STALL_STEPS = CONTROL_HZ           # 1 s
STILL_RAD = 2e-3                   # max |joint delta| that counts as "not moving"


@dataclass
class EpisodeRecord:
    success: bool
    done: bool
    stages: list[int]                          # stage index per recorded step
    actions: np.ndarray                        # (T, 7) executed/label deltas: 6 joint + gripper
    regrasps: int = 0
    success_step: int | None = None            # first step at which success latched (None = never)
    info: dict = field(default_factory=dict)


def stalls(rec: EpisodeRecord) -> list[tuple[int, int]]:
    """(start, length) of no-progress windows longer than STALL_STEPS before success."""
    a = np.asarray(rec.actions, dtype=float)
    T = len(a)
    end = rec.success_step if rec.success_step is not None else T
    out = []
    run_start, best = None, -1
    prev_grip = None
    for t in range(min(end, T)):
        moving = np.max(np.abs(a[t, :6])) > STILL_RAD
        grip_change = prev_grip is not None and abs(a[t, 6] - prev_grip) > 1e-3
        prev_grip = a[t, 6]
        progress = rec.stages[t] > best
        best = max(best, rec.stages[t])
        if moving or grip_change or progress:
            if run_start is not None and t - run_start > STALL_STEPS:
                out.append((run_start, t - run_start))
            run_start = None
        elif run_start is None:
            run_start = t
    if run_start is not None and min(end, T) - run_start > STALL_STEPS:
        out.append((run_start, min(end, T) - run_start))
    return out


def check(rec: EpisodeRecord) -> tuple[bool, list[str]]:
    reasons = []
    if not rec.done or not rec.success:
        reasons.append("early_stop" if not rec.done else "no_success")
    if rec.regrasps > MAX_REGRASPS:
        reasons.append(f"regrasp_loop:{rec.regrasps}")
    st = stalls(rec)
    if st:
        reasons.append(f"stall:{st[0][1]}@{st[0][0]}")
    return (not reasons), reasons
