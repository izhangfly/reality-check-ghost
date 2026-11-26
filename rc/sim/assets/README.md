# MockCell assets

Adapted from google-deepmind/mujoco_menagerie (`universal_robots_ur10e`, `robotiq_2f85`; each folder keeps its LICENSE). Preview PNGs removed.

The XML files are unmodified. `rc/sim/scene.py` applies these changes in MjSpec at build time:
- UR10e body offsets set to UR12e DH values, and base yaw set to match the organisers' `kin/ur12e_kin.xml`, so FK equals the engine's.
- The gripper is mounted in the engine's flange frame. That frame is perpendicular to the wrist_3 axis, like an angle bracket, so the tool points down at HOME_Q. An 8 cm spacer makes flange→fingertip 0.236 m, about the length of a 2F-140.
- Gravity compensation is on and the joint gains are stiffer.
- Render meshes are decimated to 3 mm (`rc/sim/decimate.py`). Collision meshes are unchanged.
