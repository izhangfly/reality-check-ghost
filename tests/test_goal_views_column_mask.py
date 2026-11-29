"""RC_GV_COLUMN_MASK: change inside the projected column above a goal-filled seat is left out of a part's share."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission/teacher"))
from ghost import goal_views as G  # noqa: E402


class Cam:
    """Orthographic stand-in: x -> u, z -> v (up is smaller v), 1 px per mm, depth 1 m."""
    f = 1000.0

    def project(self, pts):
        pts = np.asarray(pts, float)
        return 200 + 1000 * pts[:, 0], 300 - 1000 * pts[:, 2], np.ones(len(pts))


def test_column_mask_covers_column_only():
    seat = SimpleNamespace(kind="hole_vertical", xy=(0.0, 0.0), top_z=0.1, diameter=0.02)
    m = G._column_mask((400, 400), Cam(), seat)
    assert m is not None and m[300 - 150, 200] and not m[300 - 150, 300]


def test_excluded_change_not_counted():
    diff = np.zeros((400, 400), np.float32)
    diff[100:250, 190:211] = 100.0                         # the column above the seat changed
    seat = SimpleNamespace(kind="hole_vertical", xy=(0.0, 0.0), top_z=0.1, diameter=0.02)
    cm = G._column_mask(diff.shape, Cam(), seat)
    centre = np.array([0.0, 0.3, 0.17])                    # a part whose disc projects inside that column
    raw = G._disc_change(diff, Cam(), centre, 0.008)
    masked = G._disc_change(diff, Cam(), centre, 0.008, cm)
    assert raw is not None and raw["frac"] > G.MOVED_FRAC
    assert masked is None or masked["frac"] < G.MOVED_FRAC


def test_flag_default_off():
    assert G.GV_COLUMN_MASK is False
