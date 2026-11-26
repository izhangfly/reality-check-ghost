"""MockCell: shapes, judged envelope, snapshot determinism, success detection, privileged truth."""
from __future__ import annotations

import numpy as np
import pytest

from rc.common.types import (CAMERAS, HOME_Q, STAGES, THIRD_PERSON, TASK_IDS, DRConfig, EnvAdapter, JointDelta,
                             envelope_images, obs_to_envelope, validate_action)


@pytest.fixture(scope="module")
def env():
    from rc.sim.mockcell import MockCell
    e = MockCell(width=320, height=240)
    yield e
    e.close()


def test_protocol_and_reset_shapes(env):
    assert isinstance(env, EnvAdapter)
    assert env.episode_length == 300 and env.cameras == CAMERAS
    for task in TASK_IDS:
        obs = env.reset(task, 0)
        assert obs.step == 0 and obs.task_id == task and obs.instruction
        for c in CAMERAS:
            assert obs.images[c].shape == (240, 320, 3) and obs.images[c].dtype == np.uint8
        assert set(obs.goal_images) == set(THIRD_PERSON)
        v = obs.proprio.vector()
        assert v.shape == (20,) and v.dtype == np.float32
        np.testing.assert_allclose(obs.proprio.joint_pos, HOME_Q, atol=2e-3)
        assert obs.proprio.gripper > 0.95
        assert abs(np.linalg.norm(obs.proprio.ee_quat) - 1) < 1e-6


def test_step_and_envelope(env):
    obs = env.reset("cup_place_v0", 3)
    r = env.step(JointDelta((0.02, -0.02, 0.01, 0.0, 0.0, 0.3), 0.5))      # last value gets clipped
    assert r.obs.step == 1 and not r.done
    np.testing.assert_allclose(env.joint_command(), np.array(HOME_Q) + [0.02, -0.02, 0.01, 0, 0, 0.05], atol=1e-9)
    e = obs_to_envelope(r.obs, "ep-1")
    assert e["schema_version"] == 2 and e["task_id"] == "cup_place_v0" and "goal" in e
    imgs = envelope_images(e)
    assert set(imgs) == set(CAMERAS) and imgs["overhead"].shape == (480, 640, 3)
    assert len(e["proprio"]["joint_pos"]) == 6 and len(e["proprio"]["ee_quat"]) == 4
    validate_action(JointDelta((0.05,) * 6, 1.0).to_json())


def test_render_640x480():
    from rc.sim.mockcell import MockCell
    e = MockCell(width=640, height=480)
    obs = e.reset("cup_lift_v0", 1)
    assert obs.images["wrist"].shape == (480, 640, 3)
    e.close()


def test_palm_ee_matches_engine_frame(env):
    """ee_pos is the organisers' palm frame: 0.107 m from the flange along the tool axis."""
    import mujoco
    obs = env.reset("cup_lift_v0", 0)
    d, m = env.data, env.model
    flange = d.site_xpos[m.site("attachment_site").id]
    z = d.site_xmat[env.palm_site].reshape(3, 3)[:, 2]
    np.testing.assert_allclose(obs.proprio.ee_pos, flange + 0.107 * z, atol=1e-6)
    np.testing.assert_allclose(obs.proprio.ee_pos, [0.8951, -0.0087, 0.2514], atol=1e-3)   # engine HOME value
    assert z[2] < -0.99                                                                       # tool points down
    _ = mujoco  # keep import for clarity


def test_snapshot_restore_determinism(env):
    dr = DRConfig(light=1, texture=1, camera_pose=1, image_noise=1, action_latency_steps=2, gripper_speed=0.6)
    obs0 = env.reset("cup_stack_v0", 2, dr)
    rng = np.random.default_rng(0)
    for _ in range(15):
        env.step(JointDelta(tuple(rng.uniform(-0.03, 0.03, 6)), float(rng.random())))
    before = env.observe()
    blob = env.snapshot()
    acts = [JointDelta(tuple(rng.uniform(-0.05, 0.05, 6)), float(rng.random())) for _ in range(25)]
    run_a = [env.step(a) for a in acts]
    env.restore(blob)
    again = env.observe()
    for c in CAMERAS:
        assert np.array_equal(before.images[c], again.images[c])
    np.testing.assert_array_equal(before.proprio.vector(), again.proprio.vector())
    run_b = [env.step(a) for a in acts]
    for a, b in zip(run_a, run_b):
        np.testing.assert_array_equal(a.obs.proprio.vector(), b.obs.proprio.vector())
        for c in CAMERAS:
            assert np.array_equal(a.obs.images[c], b.obs.images[c])
        assert a.success == b.success and a.done == b.done
    assert obs0.goal_images.keys() == again.goal_images.keys()


def test_privileged_truth(env):
    env.reset("cup_place_v0", 0)
    p = env.privileged()
    assert p.stage == "start" and p.stage_index == STAGES.index("start")
    assert p.spec.target in p.objects and p.spec.destination in p.objects
    assert p.spec.target in p.goal_poses
    for c in CAMERAS:
        assert "robot" in p.masks[c] and p.masks[c]["robot"].any()
        assert set(p.objects) <= set(p.masks[c])
        cam = p.cameras[c]
        assert cam["K"].shape == (3, 3) and cam["T_world_cam"].shape == (4, 4)
    # the target projects onto its own mask in a third-person view
    for c in ("overhead", "left", "right"):
        cam = p.cameras[c]
        pc = np.linalg.inv(cam["T_world_cam"]) @ np.r_[p.objects[p.spec.target].pos, 1.0]
        u, v = (cam["K"] @ pc[:3])[:2] / pc[2]
        m = p.masks[c][p.spec.target]
        if m.sum() > 200:                     # visible (not occluded by the arm)
            ys, xs = np.nonzero(m)
            assert abs(xs.mean() - u) < 12 and abs(ys.mean() - v) < 12
    assert p.extra["table_z"] < 0 and "robot" in p.extra


def test_success_detection_and_done():
    from rc.oracle.oracle import ScriptedOracle, rollout
    from rc.sim.mockcell import MockCell
    e = MockCell(render=False)
    r = rollout(e, "cup_lift_v0", 0, oracle=ScriptedOracle())
    assert r["success"] and r["steps"] < 300
    assert e.privileged(masks=False).stage == "done"
    # doing nothing never succeeds and ends at the step limit
    e.reset("cup_lift_v0", 0)
    res = None
    for _ in range(300):
        res = e.step(JointDelta((0.0,) * 6, 1.0))
    assert res.done and not res.success and res.obs.step == 300


def test_success_predicates_unit():
    from rc.oracle.progress import Body, Truth, stage, success
    cup = Body("red_cup", np.array([0.8, 0.0, -0.08 + 0.10]), np.array([1.0, 0, 0, 0]), np.array([0.035, 0.035, 0.045]))
    t = Truth("lift", tcp=cup.pos, gripper=0.6, gripper_cmd=0.0, target=cup, target_rest_z=-0.08,
              left_contact=True, right_contact=True, table_z=-0.125)
    assert success(t) and stage(t)[0] == "done"
    t.left_contact = False
    assert not success(t)
    plate = Body("blue_plate", np.array([0.9, 0.1, -0.119]), np.array([1.0, 0, 0, 0]), np.array([0.065, 0.065, 0.006]))
    placed = Body("red_cup", np.array([0.9, 0.1, -0.113 + 0.045]), np.array([1.0, 0, 0, 0]), cup.size)
    t2 = Truth("place", tcp=placed.pos + [0, 0, 0.12], gripper=1.0, gripper_cmd=1.0, target=placed,
               target_rest_z=-0.08, left_contact=False, right_contact=False, dest=plate, table_z=-0.125)
    assert success(t2)
    tipped = Body("red_cup", cup.pos, np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0]), cup.size)
    t3 = Truth("tip", tcp=cup.pos, gripper=0.0, gripper_cmd=0.0, target=tipped, target_rest_z=-0.08,
               left_contact=False, right_contact=False, table_z=-0.125)
    assert success(t3)


def test_slip_injection_drops_object():
    from rc.oracle.oracle import ScriptedOracle, rollout
    from rc.sim.mockcell import MockCell
    e = MockCell(render=False, slip_prob=1.0)
    o = ScriptedOracle()
    r = rollout(e, "cup_lift_v0", 0, oracle=o)
    assert e.slip_state["fired"] and o.regrasps >= 1 and r["success"]


def test_layout_reachable_and_separated(env):
    from rc.sim import scene
    (x0, x1), (y0, y1) = scene.WORKSPACE
    for task in TASK_IDS:
        for seed in range(5):
            env.reset(task, seed, DRConfig(distractors=3))
            p = env.privileged(masks=False)
            pts = {n: o.pos for n, o in p.objects.items()}
            for n, q in pts.items():
                assert x0 - 0.01 <= q[0] <= x1 + 0.01 and y0 - 0.01 <= q[1] <= y1 + 0.01, (task, seed, n)
            names = list(pts)
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    a, b = scene.OBJ_BY_NAME[names[i]], scene.OBJ_BY_NAME[names[j]]
                    dist = np.linalg.norm(pts[names[i]][:2] - pts[names[j]][:2])
                    assert dist > a.footprint + b.footprint, (task, seed, names[i], names[j])
