"""rc/robust/fastener_perturb.py without the engine: spec parsing, action latency, gripper slew, image corruption."""
from __future__ import annotations

import numpy as np
import pytest

from rc.common.types import JointDelta
from rc.robust.fastener_perturb import AXES, Perturber, parse_spec


def test_parse_spec():
    assert parse_spec("blur:0.5,act_latency") == {"blur": 0.5, "act_latency": 1.0}
    assert parse_spec("") == {}
    with pytest.raises(ValueError):
        parse_spec("nope:1")
    assert len(AXES) == 17


def test_action_latency_delays_by_two_steps():
    p = Perturber({"act_latency": 1.0}, seed=0)
    sent = [JointDelta(tuple([0.01 * (i + 1)] * 6), 1.0) for i in range(5)]
    got = [p.action(a) for a in sent]
    assert np.allclose(got[0].values, 0) and np.allclose(got[1].values, 0)
    assert np.allclose(got[2].values, sent[0].values) and np.allclose(got[4].values, sent[2].values)


def test_gripper_slew_limits_the_command():
    p = Perturber({"gripper_slow": 1.0}, seed=0)
    g = [p.action(JointDelta((0.0,) * 6, c)).gripper for c in (1.0, 0.0, 0.0, 0.0)]
    assert g[0] == 1.0 and abs(g[1] - (1.0 - 0.035)) < 1e-3 and g[3] < g[2] < g[1]


def test_image_corruption_keeps_shape_and_type():
    img = np.full((36, 64, 3), 128, np.uint8)
    p = Perturber({"blur": 1.0, "noise": 1.0, "exposure": 1.0, "color": 1.0}, seed=3)
    out = p._corrupt(img)
    assert out.shape == img.shape and out.dtype == np.uint8 and not np.array_equal(out, img)
    assert Perturber({"jpeg": 1.0}, seed=0).jpeg_quality(90) == 40
