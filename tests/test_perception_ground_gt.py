"""GHOST grounding with the GT backend on synthetic scenes (and on sim samples once they exist)."""
import numpy as np
import pytest

from rc.perception.api import GhostPerception, default_cfg, paint
from rc.perception.masks import centroid, iou
from rc.perception.samples import list_samples, load_sample, samples_ready
from rc.perception.synthetic import make_scene

CAMS3 = ("overhead", "left", "right")


def _perc(**kw):
    cfg = default_cfg()
    cfg["backend"] = "gt"
    cfg.update(kw)
    return GhostPerception(cfg), cfg


def _ground_first(scene, goal=True, **kw):
    p, cfg = _perc(**kw)
    p.reset(f"{scene.task_id}-{scene.seed}")
    f = scene.first
    g = p.ground(f.images, scene.instruction, scene.goal_images.get("overhead") if goal else None, f.proprio, 0,
                 privileged=f.privileged)
    return p, g, f


@pytest.mark.parametrize("task", ["cup_place_v0", "cup_stack_v0", "cube_bin_v0", "cup_tip_v0", "cup_lift_v0",
                                  "cup_pick_red_v0", "bench_lift_milk_v0"])
def test_identity_destination_and_ghost(task):
    s = make_scene(task, 0, cams=CAMS3)
    p, g, f = _ground_first(s)
    spec = s.spec
    for c in CAMS3:
        assert iou(g.target[c], f.privileged.masks[c][spec.target]) > 0.9, (task, c)
        if spec.destination:
            assert iou(g.destination[c], f.privileged.masks[c][spec.destination]) > 0.8, (task, c)
        assert g.robot[c].shape == f.images[c].shape[:2]
    gm = f.privileged.masks["goal_overhead"][spec.target]
    if gm.any():
        assert iou(g.ghost_mask["overhead"], gm) > 0.9, task
        assert "goal_diff" in g.source
    assert g.confidence >= 0.7
    assert g.target_name


@pytest.mark.parametrize("task", ["cup_place_v0", "cup_stack_v0", "cube_bin_v0"])
def test_synthesised_ghost_without_goal(task):
    s = make_scene(task, 1, cams=CAMS3)
    p, g, f = _ground_first(s, goal=False)
    assert "synth_ghost" in g.source and "goal_diff" not in g.source
    for c in CAMS3:
        assert g.ghost_mask[c].any(), c
        assert g.ghost_rgb[c].shape == f.images[c].shape
    # overhead: ghost sits on the destination
    d = f.privileged.masks["overhead"][s.spec.destination]
    assert np.linalg.norm(centroid(g.ghost_mask["overhead"]) - centroid(d)) < 6


def test_tip_and_lift_ghost_shapes_without_goal():
    s = make_scene("cup_tip_v0", 2, cams=CAMS3)
    _, g, f = _ground_first(s, goal=False)
    t = g.target["left"]
    ys, xs = np.nonzero(t)
    gy, gx = np.nonzero(g.ghost_mask["left"])
    # upright cup is taller than wide; the tipped ghost is wider than tall
    assert (np.ptp(ys) > np.ptp(xs)) and (np.ptp(gx) > np.ptp(gy))
    s = make_scene("cup_lift_v0", 2, cams=CAMS3)
    _, g, f = _ground_first(s, goal=False)
    assert centroid(g.ghost_mask["left"])[1] < centroid(g.target["left"])[1] - 10   # raised


def test_goal_route_alone_finds_target_and_destination():
    s = make_scene("cup_place_v0", 3, cams=CAMS3)
    _, g, f = _ground_first(s, use_text_route=False)
    assert g.source.startswith("gt+goal_diff")
    m = f.privileged.masks
    assert iou(g.target["overhead"], m["overhead"][s.spec.target]) > 0.9
    assert iou(g.destination["overhead"], m["overhead"][s.spec.destination]) > 0.8
    # cross-view association by colour
    for c in ("left", "right"):
        assert iou(g.target[c], m[c][s.spec.target]) > 0.8, c


def test_goal_route_decides_among_same_noun_but_never_overrides_named_colour():
    s = make_scene("cup_place_v0", 4, cams=CAMS3)
    f = s.first
    m = f.privileged.masks["overhead"]
    # no colour in the phrase: two cups match the text, the goal image says the red one moves
    p, _ = _perc()
    p.reset("x")
    g = p.ground(f.images, "put the cup on the blue plate", s.goal_images["overhead"], f.proprio, 0,
                 privileged=f.privileged)
    assert iou(g.target["overhead"], m[s.spec.target]) > 0.9
    # the instruction names the green cup while the goal shows the red cup moving: the named colour wins,
    # with low confidence (never steer to an object whose colour contradicts the instruction)
    p.reset("y")
    g = p.ground(f.images, "put the green cup on the blue plate", s.goal_images["overhead"], f.proprio, 0,
                 privileged=f.privileged)
    assert iou(g.target["overhead"], m["green_cup"]) > 0.9
    assert g.confidence <= 0.5


def test_color_backend_identity():
    s = make_scene("cup_place_v0", 0, cams=CAMS3)
    p, g, f = _ground_first(s, backend="color")
    assert iou(g.target["overhead"], f.privileged.masks["overhead"][s.spec.target]) > 0.6
    assert iou(g.destination["overhead"], f.privileged.masks["overhead"][s.spec.destination]) > 0.6


@pytest.fixture(scope="module")
def place_episode():
    return make_scene("cup_place_v0", 1, episode=True, cams=CAMS3)


def test_episode_timing_events_and_propagation(place_episode):
    s = place_episode
    p, cfg = _perc(gt_full_every_step=False)      # exercise the SAM 3 timing policy with GT masks
    p.reset("ep")
    reasons = {}
    grasp_step = None
    for f in s.frames:
        g = p.ground(f.images, s.instruction, s.goal_images["overhead"], f.proprio, f.step, privileged=f.privileged)
        reasons[f.step] = p.last_info["reason"]
        if p.last_info["reason"] == "gripper_close":
            grasp_step = f.step
            assert p.last_info["grasped"]
        if grasp_step is not None and f.step == grasp_step + 6:
            m = f.privileged.masks
            for c in ("left", "right"):          # target followed the gripper
                assert iou(g.target[c], m[c][s.spec.target]) > 0.5, c
                assert "+prop" in g.source
        # robot is never lost entirely in the side views
        for c in ("left", "right"):
            gt_r = f.privileged.masks[c]["robot"]
            if gt_r.sum() > 2000:
                assert iou(g.robot[c], gt_r) > 0.4, (f.step, c)
        # ghost and destination are fixed through the episode
        if f.step > 0:
            assert np.array_equal(g.ghost_mask["overhead"], first_ghost)
        else:
            first_ghost = g.ghost_mask["overhead"].copy()
    full = [k for k, v in reasons.items() if v != "prop"]
    assert reasons[0] == "init"
    assert "gripper_close" in reasons.values() and "gripper_open" in reasons.values()
    assert "periodic" in reasons.values()
    gaps = np.diff(full)
    assert gaps.max() <= cfg["reground_every"]
    assert len(full) <= 2 + len(s.frames) // cfg["reground_every"] + 2


def test_gt_backend_grounds_every_step_with_exact_masks(place_episode):
    s = place_episode
    p, cfg = _perc()
    p.reset("gt-every-step")
    for f in s.frames[::5]:
        g = p.ground(f.images, s.instruction, s.goal_images["overhead"], f.proprio, f.step, privileged=f.privileged)
        assert p.last_info["reason"] in ("init", "gt_step", "periodic") or p.last_info["reason"].startswith("gripper")
        for c in CAMS3:
            assert np.array_equal(g.robot[c], f.privileged.masks[c]["robot"])
            t = f.privileged.masks[c][s.spec.target]
            if t.sum() > 50:
                assert iou(g.target[c], t) > 0.9, (f.step, c)


def test_episode_with_chunk_gaps_and_memo(place_episode):
    s = place_episode
    p, cfg = _perc(gt_full_every_step=False)
    p.reset("gaps")
    out = None
    for f in s.frames[::8]:
        out = p.ground(f.images, s.instruction, s.goal_images["overhead"], f.proprio, f.step,
                       privileged=f.privileged)
        again = p.ground(f.images, s.instruction, s.goal_images["overhead"], f.proprio, f.step,
                         privileged=f.privileged)
        assert again is out and p.last_info["reason"] == "memo"
    assert out is not None
    painted = paint(s.frames[-1].images, out, cfg)
    assert set(painted) == set(s.frames[-1].images)


def test_new_episode_without_reset_is_detected():
    a = make_scene("cup_place_v0", 5, cams=CAMS3)
    b = make_scene("cup_stack_v0", 6, cams=CAMS3)
    p, _ = _perc()
    g1 = p.ground(a.first.images, a.instruction, a.goal_images["overhead"], a.first.proprio, 0,
                  privileged=a.first.privileged)
    g2 = p.ground(b.first.images, b.instruction, b.goal_images["overhead"], b.first.proprio, 0,
                  privileged=b.first.privileged)
    assert g2 is not g1
    assert iou(g2.target["overhead"], b.first.privileged.masks["overhead"][b.spec.target]) > 0.9


@pytest.mark.skipif(not samples_ready(), reason="no sim samples yet ($RC_STORE/cache/samples/READY)")
def test_gt_grounding_on_sim_samples():
    dirs = list_samples()
    assert dirs
    ok = 0
    for d in dirs:
        s = load_sample(d)
        f = s.first
        if not s.spec.target or s.spec.target not in f.privileged.masks.get("overhead", {}):
            continue
        p, g, _ = _ground_first(s)
        ok += iou(g.target["overhead"], f.privileged.masks["overhead"][s.spec.target]) > 0.8
    assert ok >= 1


HIDDEN_OVERHEAD = ("cup_stack_v0_1", "cup_place_v0_4")


@pytest.mark.parametrize("name", HIDDEN_OVERHEAD)
def test_target_hidden_overhead_found_in_side_views(name):
    from rc.perception.samples import samples_root
    d = samples_root() / name
    if not d.is_dir():
        pytest.skip(f"sample {name} not present")
    s = load_sample(d)
    f = s.first
    m = f.privileged.masks
    p, g, _ = _ground_first(s)
    for c in ("left", "right"):
        if m[c][s.spec.target].sum() >= 50:
            assert iou(g.target[c], m[c][s.spec.target]) >= 0.9, (name, c, g.source)
    # nothing else is highlighted as the target overhead
    if m["overhead"][s.spec.target].sum() < 20:
        assert g.target["overhead"].sum() < 50, name
    assert "text" in g.source


def test_search_mode_regrounds_until_found():
    s = make_scene("cup_place_v0", 7, cams=CAMS3)
    f = s.first
    p, cfg = _perc(gt_full_every_step=False, search_every=4)
    p.reset("search")
    # the named object is absent: target empty everywhere -> re-ground every search_every steps
    reasons = []
    for step in range(61):
        p.ground(f.images, "lift the purple bottle", None, f.proprio, step, privileged=f.privileged)
        reasons.append(p.last_info["reason"])
    assert reasons[0] == "init"
    # gaps 4, 8, 16, 32: bounded cost if the target never appears
    assert [i for i, r in enumerate(reasons) if r == "search"] == [4, 12, 28, 60]
    assert p.episode.searching
