import numpy as np
import pytest

from rc.common.types import Grounding
from rc.perception.api import default_cfg, paint
from rc.perception.augment import aug_params, augment_grounding


def _scene():
    rng = np.random.default_rng(0)
    H, W = 120, 160
    imgs = {c: rng.integers(60, 200, (H, W, 3), dtype=np.uint8) for c in ("overhead", "left", "right", "wrist")}
    yy, xx = np.mgrid[0:H, 0:W]

    def disk(cx, cy, r):
        return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r

    g = Grounding()
    for c in ("overhead", "left", "right"):
        g.target[c] = disk(40, 60, 10)
        g.destination[c] = disk(110, 60, 18)
        g.robot[c] = (xx > 140) & (yy < 40)
        g.ghost_mask[c] = disk(110, 60, 9)
        g.ghost_rgb[c] = np.zeros((H, W, 3), np.uint8)
        g.ghost_rgb[c][g.ghost_mask[c]] = (250, 20, 20)
    g.source = "test"
    return imgs, g


def test_paint_shapes_deterministic_and_new_arrays():
    imgs, g = _scene()
    cfg = default_cfg()
    a = paint(imgs, g, cfg)
    b = paint(imgs, g, cfg)
    assert set(a) == set(imgs)
    for c in imgs:
        assert a[c].shape == imgs[c].shape and a[c].dtype == np.uint8
        assert np.array_equal(a[c], b[c])
        assert a[c] is not imgs[c]


def test_wrist_passthrough_raw():
    imgs, g = _scene()
    out = paint(imgs, g, default_cfg())
    assert np.array_equal(out["wrist"], imgs["wrist"])
    assert out["wrist"] is not imgs["wrist"]


def test_layers_and_outlines():
    imgs, g = _scene()
    cfg = default_cfg()
    out = paint(imgs, g, cfg)["overhead"]
    raw = imgs["overhead"]
    t, d, r, gh = g.target["overhead"], g.destination["overhead"], g.robot["overhead"], g.ghost_mask["overhead"]
    from rc.perception.masks import erode, outline
    # target, robot: original pixels
    assert np.array_equal(out[t], raw[t])
    assert np.array_equal(out[r], raw[r])
    # destination outside the ghost: original
    dm = d & ~gh & ~outline(gh, cfg["outline_px"])
    assert np.array_equal(out[dm], raw[dm])
    # background: dark (x0.15)
    bg = ~(t | d | r | outline(t, 3) | outline(d, 3) | outline(gh, 3))
    assert out[bg].mean() < 0.2 * raw[bg].mean() + 2
    # outlines in their colours
    for m, col in ((t, cfg["target_color"]), (d, cfg["destination_color"])):
        ring = outline(m, cfg["outline_px"]) & ~r
        assert ring.any()
        assert (out[ring] == np.array(col, np.uint8)).all(-1).mean() > 0.9
    # ghost: blended (alpha 0.5 of the red ghost rgb over the original destination), magenta ring
    inner = erode(gh, 2)
    expect = 0.5 * raw[inner].astype(float) + 0.5 * np.array([250, 20, 20])
    assert np.abs(out[inner].astype(float) - expect).max() <= 1.0
    ring = outline(gh, 2) & d       # ghost ring sits inside the destination
    assert ((out[ring] == np.array(cfg["ghost_color"], np.uint8)).all(-1)).mean() > 0.9


def test_paint_empty_grounding_dims_everything():
    imgs, _ = _scene()
    out = paint(imgs, Grounding(), default_cfg())
    assert out["overhead"].mean() < 0.2 * imgs["overhead"].mean() + 2
    assert np.array_equal(out["wrist"], imgs["wrist"])


def test_paint_cfg_none_uses_defaults():
    imgs, g = _scene()
    assert np.array_equal(paint(imgs, g, None)["left"], paint(imgs, g, default_cfg())["left"])


def test_augment_deterministic_and_bounded():
    _, g = _scene()
    a = augment_grounding(g, 7, calib={})
    b = augment_grounding(g, 7, calib={})
    c = augment_grounding(g, 8, calib={})
    for cam in g.target:
        assert np.array_equal(a.target[cam], b.target[cam])
        assert a.target[cam].shape == g.target[cam].shape
    assert any(not np.array_equal(a.target[k], c.target[k]) or not np.array_equal(a.robot[k], c.robot[k])
               for k in g.target)
    # original untouched
    _, g2 = _scene()
    assert all(np.array_equal(g.target[k], g2.target[k]) for k in g.target)
    # bounded: augmented target area within the +-3 px morph envelope (unless dropped)
    from rc.perception.masks import dilate
    for seed in range(20):
        aa = augment_grounding(g, seed, calib={})
        for cam in g.target:
            if aa.target[cam].any():
                assert (aa.target[cam] & ~dilate(g.target[cam], 3 + 6)).sum() == 0
    assert "aug" in a.source


def test_augment_drop_and_calibration_override():
    _, g = _scene()
    a = augment_grounding(g, 1, calib={"augment": {"drop_p": 1.0}})
    assert all(not m.any() for m in a.target.values())
    assert all(not m.any() for m in a.ghost_mask.values())
    assert aug_params({"augment": {"morph_px": 1, "shift_px": 2, "drop_p": 0.1}}) ["shift_px"] == 2
    z = augment_grounding(g, 1, calib={"augment": {"drop_p": 0.0, "morph_px": 0, "shift_px": 0}})
    assert all(np.array_equal(z.target[k], g.target[k]) for k in g.target)


@pytest.mark.parametrize("cam", ["overhead", "left"])
def test_paint_handles_mask_resolution_mismatch(cam):
    imgs, g = _scene()
    big = {c: np.repeat(np.repeat(v, 2, 0), 2, 1) for c, v in imgs.items()}
    out = paint(big, g, default_cfg())
    assert out[cam].shape == big[cam].shape
