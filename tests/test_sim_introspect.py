"""Generic MuJoCo truth (rc.sim.mj_introspect, used by the rc_engine adapter) matches MockCell's own truth."""
import numpy as np
import pytest

from rc.oracle.oracle import ScriptedOracle


@pytest.fixture(scope="module")
def env_mi():
    from rc.sim.mj_introspect import MjIntrospect
    from rc.sim.mockcell import MockCell
    env = MockCell()
    return env, MjIntrospect(env.model, env.data)


def test_structure_matches_mockcell(env_mi):
    from rc.perception.masks import color_name_pixels
    env, mi = env_mi
    assert set(mi.robot_geoms) == set(env.robot_geoms)
    assert mi.left_bodies and mi.right_bodies and not (mi.left_bodies & mi.right_bodies)
    assert set(env.obj_names) <= set(mi.objects)
    for n in ("red_cup", "green_cup", "blue_cup", "red_plate"):
        rgba = (np.clip(mi.objects[n].rgba[:3], 0, 1) * 255).astype(np.uint8).reshape(1, 3)
        assert color_name_pixels(rgba) == n.split("_")[0]


@pytest.mark.parametrize("task", ["cup_place_v0", "cube_bin_v0"])
def test_masks_identical(env_mi, task):
    env, mi = env_mi
    env.reset(task, 0)
    ref = env.privileged(masks=True).masks
    got = mi.masks(env.cam_ids, env.height, env.width, names=list(env.ep.active))
    for cam, cm in ref.items():
        for name, m in cm.items():
            assert np.array_equal(got[cam][name], m), (cam, name)


@pytest.mark.parametrize("task", ["cup_place_v0", "cup_tip_v0"])
def test_stage_and_contacts_agree(env_mi, task):
    env, mi = env_mi
    env.reset(task, 1)
    spec = env.privileged(masks=False).spec
    o = ScriptedOracle()
    o.reset(env, spec)
    agree = contacts = n = 0
    latched = False
    for _ in range(env.episode_length):
        tr = mi.truth(spec.family, spec.target, spec.destination, env._gripper_opening(), env.grip_cmd, env.rest_z,
                      env.ep.table_z, tcp_site="gripper/tcp",
                      tip_dir=np.asarray(env.ep.tip_dir) if env.ep.tip_dir else None)
        mt = env.truth()
        agree += mi.stage(tr, success_latched=latched)[1] == env.privileged(masks=False).stage_index
        contacts += (tr.left_contact, tr.right_contact) == (mt.left_contact, mt.right_contact)
        n += 1
        res = env.step(o.act(env))
        latched = latched or res.success
        if res.done:
            break
    assert agree / n >= 0.95 and contacts / n >= 0.95, (agree / n, contacts / n)


def test_goal_scene_restores_state(env_mi):
    env, mi = env_mi
    env.reset("cup_place_v0", 0)
    q0 = env.data.qpos.copy()
    goal = {n: (np.asarray(p), np.asarray(q)) for n, (p, q) in env.ep.goal.items()}
    rgb, masks = mi.goal_scene(goal, {"overhead": env.cam_ids["overhead"]}, env.height, env.width)
    assert np.array_equal(q0, env.data.qpos)
    ref = env.goal_masks(("overhead",))["goal_overhead"]
    tgt = env.ep.spec.target
    assert np.array_equal(masks["goal_overhead"][tgt], ref[tgt])
    assert rgb["overhead"].shape == (env.height, env.width, 3)
