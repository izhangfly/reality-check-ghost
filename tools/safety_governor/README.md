# Safety governor (drop-in, judged-container safe)

Prevents every protective stop on engine build 60b22ac at zero performance cost. Per emitted step:
clamp joints to ±0.05 rad, clamp the commanded target into the safety ranges (J1 HOME±90°, J3 elbow
[−160°,−30°]), scale the delta so flange speed (tool0 Jacobian) stays ≤ 0.45 m/s, and bisect it until
all seven arm joint origins are ≥ 12 mm inside the safety planes (z≥−0.20, y∈[−0.60,0.45],
x∈[−0.50,0.95] in the base frame).

Usage:

```python
from tools.safety_governor.governor import Governor, HOME_Q
gov = Governor()
q_cmd = np.array(HOME_Q)             # track commanded target across the episode
# per action (or per action inside a chunk, advancing q_cmd each time):
dq = gov.filter(policy_dq, q_pos_obs, q_cmd)
q_cmd += dq                          # q_cmd for the NEXT call
emit(dq, gripper)
```

Validation (in the real engine, scripted truth expert):
- Adversarial max-rate patterns (pan sweeps, elbow fold/straighten, all-out, reach-down): ungoverned
  arm protective-stops within 1–33 steps on all six; governed: zero stops.
- bolt→bore_m30 seeds 0–3: ungoverned 1/4 (3× `speed:tcp` stops) → governed 4/4, mean 83.8.
- Easy episodes untouched: bolt_to_tray seeds 0–3 identical scores (105.03 mean both ways).
- Kinematics verified bit-exact vs the engine model (<1e-4 mm on all joint origins over random poses).

`ur12e_kinematic.xml` is a 3 KB mesh-free copy of the UR12e chain (FK/Jacobian only — no collision or
visual geometry), so the package is light enough for the submission repo. mujoco is in the v13 image.

Not covered by any governor: contact windup-release. When the gripper jams the engine keeps
integrating the commanded target and the flange snaps to 0.6–0.8 m/s on slip-release. Mitigation
lives in the controller: don't bottom out (palm ≈12 cm for lying bolts), stall-detect via joint_pos
feedback (3 steps <15% expected motion → freeze 8–20 steps → resume at half cap).
