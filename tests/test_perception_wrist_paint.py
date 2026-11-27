"""Painted wrist view (cfg["paint_wrist"]): off by default, exact sim masks with the GT backend, and the
training views, dataset schema and weights package all switch together."""
import json

import numpy as np
import pytest

from rc.perception.api import GhostPerception, default_cfg, paint

pytest.importorskip("mujoco")


@pytest.fixture(scope="module")
def cell():
    from rc.sim.mockcell import MockCell
    env = MockCell()
    obs = env.reset("cup_place_v0", 62)
    return env, obs


def _ground(env, obs, wrist: bool):
    cfg = default_cfg()
    cfg["backend"] = "gt"
    cfg["paint_wrist"] = wrist
    p = GhostPerception(cfg)
    p.reset("t")
    g = p.ground(obs.images, obs.instruction, obs.goal_images.get("overhead"), obs.proprio, 0,
                 privileged=env.privileged())
    return p, g, cfg


def test_default_leaves_wrist_raw(cell):
    env, obs = cell
    _, g, cfg = _ground(env, obs, wrist=False)
    assert "wrist" not in g.target
    v = paint(obs.images, g, cfg)
    assert np.array_equal(v["wrist"], obs.images["wrist"])


def test_wrist_masks_match_sim(cell):
    env, obs = cell
    p, g, cfg = _ground(env, obs, wrist=True)
    sim = env.privileged().masks["wrist"]
    spec = env.privileged().spec
    tgt = sim.get(spec.target)
    exp = np.zeros_like(g.target["wrist"]) if tgt is None else np.asarray(tgt, bool)
    assert np.array_equal(g.target["wrist"], exp)
    assert np.array_equal(g.destination["wrist"], np.asarray(sim[spec.destination], bool))
    assert g.robot["wrist"].sum() > 0
    assert "wrist" not in g.ghost_mask                  # no ghost from a moving camera
    assert "wrist" not in p.episode.grounding.target   # tracking state stays third-person only
    v = paint(obs.images, g, cfg)
    assert v["wrist"].mean() < 0.5 * obs.images["wrist"].mean()   # background dimmed


def test_view_maker_and_sink_schema(cell):
    env, obs = cell
    from rc.flywheel.sink import features
    from rc.flywheel.views import GhostViewMaker
    vm = GhostViewMaker(backend="gt", noise=False, paint_wrist=True)
    vm.reset("e")
    out = vm(obs, env)
    assert set(out) == {"overhead_ghost", "left_ghost", "right_ghost", "wrist_ghost"}
    assert "observation.images.wrist_ghost" in features(True, wrist_ghost=True)
    assert "observation.images.wrist_ghost" not in features(True)
    vm0 = GhostViewMaker(backend="gt", noise=False)
    vm0.reset("e")
    assert "wrist_ghost" not in vm0(obs, env)


def test_package_turns_paint_wrist_on(tmp_path):
    from rc.train.package import make_weights_dir
    for with_wrist in (True, False):
        ck = tmp_path / f"ck{with_wrist}"
        ck.mkdir()
        feats = {"observation.images.overhead_ghost": {}}
        if with_wrist:
            feats["observation.images.wrist_ghost"] = {}
        (ck / "config.json").write_text(json.dumps({"input_features": feats}))
        out = make_weights_dir(str(ck), str(tmp_path / f"w{with_wrist}"))
        cfg = json.loads((tmp_path / f"w{with_wrist}" / "config.json").read_text())
        assert bool(cfg["perception"].get("paint_wrist")) is with_wrist
        assert cfg["model"]["camera_map"]["observation.images.wrist_ghost"] == "wrist_ghost"
        assert out
