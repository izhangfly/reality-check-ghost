"""SAM 3 backend smoke test (slow: loads ~3.4 GB of weights). Deselect with -m "not slow"."""
import os

import numpy as np
import pytest

pytestmark = pytest.mark.slow


def _load_backend():
    from rc.common.paths import setup_env
    setup_env()
    from rc.perception.config import default_cfg
    try:
        from rc.perception.sam3_backend import Sam3Backend
        return Sam3Backend(default_cfg())
    except (OSError, ImportError, ValueError) as e:     # weights not on this machine
        pytest.skip(f"SAM 3 weights unavailable: {e}")


def _red_cup_scene():
    """A sim sample with a red cup if the sim agent has written them, else a synthetic scene."""
    from rc.perception.samples import list_samples, load_sample, samples_ready
    if samples_ready():
        for d in list_samples():
            s = load_sample(d)
            m = s.first.privileged.masks.get("overhead", {})
            names = [n for n in m if "red" in n.lower() and "cup" in n.lower() and m[n].sum() >= 250]
            if names and s.spec.target == names[0]:
                return s, names[0]
    from rc.perception.synthetic import make_scene
    s = make_scene("cup_place_v0", 0, cams=("overhead", "left", "right"))
    return s, "red_cup"


@pytest.mark.skipif(os.environ.get("RC_SKIP_SAM3") == "1", reason="RC_SKIP_SAM3=1")
def test_sam3_red_cup_mask_matches_gt():
    from rc.perception.masks import iou
    be = _load_backend()
    s, name = _red_cup_scene()
    img = s.first.images["overhead"]
    out = be.segment({"overhead": img}, ["red cup"])
    insts = out["overhead"]["red cup"]
    assert insts, "SAM 3 found no red cup"
    gt = s.first.privileged.masks["overhead"][name]
    best = max(iou(i.mask, gt) for i in insts)
    assert best > 0.5, best
    assert insts[0].mask.shape == img.shape[:2] and insts[0].mask.dtype == bool


@pytest.mark.skipif(os.environ.get("RC_SKIP_SAM3") == "1", reason="RC_SKIP_SAM3=1")
def test_sam3_full_grounding_identifies_target():
    from rc.perception.api import GhostPerception, default_cfg, paint
    from rc.perception.masks import iou
    _load_backend()
    s, name = _red_cup_scene()
    cfg = default_cfg()
    cfg["backend"] = "sam3"
    p = GhostPerception(cfg)
    p.reset("sam3-test")
    f = s.first
    g = p.ground(f.images, s.instruction, s.goal_images.get("overhead"), f.proprio, 0, privileged=None)
    tgt = s.spec.target or name
    assert iou(g.target["overhead"], f.privileged.masks["overhead"][tgt]) > 0.5, g.source
    views = paint(f.images, g, cfg)
    assert all(views[c].shape == f.images[c].shape for c in f.images)
    assert g.source.startswith("sam3")
    assert np.isfinite(g.confidence)
