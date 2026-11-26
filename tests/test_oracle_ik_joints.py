"""Kinematics finds the arm joints by name, so an engine model with free-joint objects BEFORE the arm works."""
import mujoco
import numpy as np

XML = """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body name="box" pos="0.5 0 0.1"><freejoint/><geom type="box" size="0.02 0.02 0.02"/></body>
    <body name="base">
      <body name="l1" pos="0 0 0.18"><joint name="shoulder_pan_joint" axis="0 0 1" range="-6.28 6.28"/>
        <geom type="capsule" size="0.04" fromto="0 0 0 0 0 0.05"/>
        <body name="l2" pos="0 0.17 0"><joint name="shoulder_lift_joint" axis="0 1 0" range="-6.28 6.28"/>
          <geom type="capsule" size="0.04" fromto="0 0 0 0 0 0.6"/>
          <body name="l3" pos="0 -0.13 0.61"><joint name="elbow_joint" axis="0 1 0" range="-3.14 3.14"/>
            <geom type="capsule" size="0.03" fromto="0 0 0 0 0 0.57"/>
            <body name="l4" pos="0 0 0.57"><joint name="wrist_1_joint" axis="0 1 0" range="-6.28 6.28"/>
              <geom type="sphere" size="0.03"/>
              <body name="l5" pos="0 0.12 0"><joint name="wrist_2_joint" axis="0 0 1" range="-6.28 6.28"/>
                <geom type="sphere" size="0.03"/>
                <body name="l6" pos="0 0 0.12"><joint name="wrist_3_joint" axis="0 1 0" range="-6.28 6.28"/>
                  <geom type="sphere" size="0.03"/><site name="tcp" pos="0 0.2 0"/>
                </body></body></body></body></body></body>
    </body>
  </worldbody>
</mujoco>"""


def test_arm_joints_found_after_free_body():
    from rc.oracle.ik import Kinematics
    m = mujoco.MjModel.from_xml_string(XML)
    k = Kinematics(m, site="tcp")
    assert list(k.qadr) == list(range(7, 13)) and list(k.dadr) == list(range(6, 12))
    q = np.array([0.3, -1.0, 1.2, -0.5, 0.4, 0.2])
    target, R = k.fk(q)
    q_sol = k.solve(q + 0.15, target, R, iters=100)
    assert np.abs(k.fk(q_sol)[0] - target).max() < 1e-3


def test_mockcell_full_model_matches_arm_model():
    from rc.oracle.ik import Kinematics
    from rc.sim.mockcell import MockCell
    env = MockCell(render=False)
    k0, kf = Kinematics(), Kinematics(env.model, site="gripper/tcp")
    assert np.array_equal(kf.qadr, env.arm_qadr)
    q = np.random.default_rng(0).uniform(k0.lo, k0.hi)
    assert np.allclose(k0.fk(q)[0], kf.fk(q)[0], atol=1e-9)
