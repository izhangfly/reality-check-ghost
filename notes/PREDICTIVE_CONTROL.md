# Predictive arm control: servo model, fit, and what it buys

Branch `hc-predictive-control` (base `build-sub11` 3f96344). Code: `rc/oracle/fastener_servo.py` (the model, pure
NumPy, vendored to `submission/teacher/ghost/`), teacher flags in `TeacherConfig` (`pc_*`, all default off),
system-ID tool `tools/sysid_servo.py`, A/B report `tools/pc_ab_report.py`, tests `tests/test_teacher_predictive.py`.

## 1. The model (system identification)

The engine applies one 50 ms action as follows (rc_engine `tabletop._drive`, `embodiment._apply_cabinet`):

- the target moves by the step, clamped to 0.05 rad per joint (then the 1.5 m/s TCP / elbow scaling);
- **setpoint filter**: every 5 ms physics substep the servo setpoint `q_c` moves 5 % of the way to the target
  (SERVOJ_LOOKAHEAD 0.1 s), 10 substeps per step, so `q_c` keeps 0.95^10 = **0.599** of its error per step;
- **PD with velocity feed-forward**: `tau = kp (q_c - q) + kv (dq / 0.05 - qd)`, clamped to the actuator range;
- **inertia** `M(q)`, gravity compensated on every arm and gripper body, MuJoCo implicitfast at 5 ms.

| joint | kp | kv | force limit (N m) | J fitted (decoupled, kg m^2) | M(HOME) diagonal | open-loop fit RMS / max (mrad) |
|---|---|---|---|---|---|---|
| J1 | 2000 | 237 | 330 | 2.50 | 2.457 | 0.041 / 0.23 |
| J2 | 2000 | 232 | 330 | 5.35 | 5.323 | 0.304 / 1.46 |
| J3 | 2000 | 105 | 150 | 3.42 | 3.462 | 0.390 / 2.10 |
| J4 | 500 | 13 | 54 | 0.200 | 0.209 | 0.159 / 0.84 |
| J5 | 500 | 11 | 54 | 0.160 | 0.155 | 0.017 / 0.09 |
| J6 | 500 | 10 | 54 | 0.102 | 0.102 | 0.001 / 0.005 |

- **Fit data**: open-loop joint steps, ramps (0.03 and 0.05 rad/step), fine moves and trapezoids from HOME, one joint
  at a time, 15-24 steps each, both signs (`tools/sysid_servo.py steps`). The fitted inertias equal the MuJoCo
  mass-matrix diagonal within 2 %, so the model is the physics, not a curve fit.
- **There is no pure delay**: the measured joints are the state at the end of the step. The lag is the filter
  (about 2 steps at constant speed) plus the overdamped J2 / J3 PD poles (about 0.56 per step).
- **Coupled inertia.** The decoupled model misses the J2-J3-J4 coupling in fast multi-joint moves, so the teacher
  uses the full `M(q)`: composite rigid body over the safety chain's link frames, with link constants extracted from
  the engine (`tools/sysid_servo.py inertia`, wrist 3 lumping the flange, camera and gripper). It matches
  `mj_fullM` to 2e-6 relative at 20 random poses. One-step prediction error over 1,611 teacher steps (true state,
  public tasks), max over joints:

  | model | median | p90 | p99 |
  |---|---|---|---|
  | decoupled | 0.22 mrad | 2.35 mrad | 5.7 mrad |
  | coupled `M(q)` | **0.06 mrad** | **0.38 mrad** | 4.3 mrad |

  The coupled p99 tail is contact steps (probe walls, rim stalls). That tail is the signal the contact checks use.
- **Payload / steady-state offset: none worth correcting.** The parts weigh 0.5-30 g. As a free part held by
  friction (the gripper bodies themselves are compensated), the heaviest kit sags the hand at most 0.1 mm vertically
  and 0.04 mm laterally, at HOME and at low and far reach (`tools/sysid_servo.py sag`). A free arm at rest sits on its
  command to under 0.05 mrad. So plan item (c), offset correction under payload, has nothing to correct.
- **Tracking error at release** (29 releases, true state, public tasks plus 10 stand-in forms): the live gripper site
  is **0.63 mm (median; p90 0.86, max 1.44)** off the command laterally when the pads start to open. For holes and
  pockets the arm is at rest (|qd| <= 0.01 rad/s), so this is a contact-held offset, not lag. The nut side is what
  #139 `live_servo_pocket` fixes (on since sub8). For bolts in bores, the final position is set by the pads flicking
  the bolt as they open. Two runs whose pre-release bolt positions agreed to 0.1 mm ended 0.28 mm and 2.49 mm from
  the bore centre (M30, s9c_15 seed 3). So the bore Q loss (#6 in the loss audit) is release mechanics, not tracking.

## 2. Where the steps went (true state, 8 public reps, 3,139 steps; camera b&n similar)

- **Bore / pocket probe centring: 15.5 % of steps** (camera b&n: 18 %), about 61 steps per centring. That is 4
  slides of about 12 steps each, every slide starting with a hold-still `_settle`.
- **Grasp descents: 7-9 steps after the command arrives** on every one of 28 descents. The descent stops dead at
  0.3 m/s, J2 is about 12 mrad behind, and the settle test needs every joint within 2 mrad.
- **Camera path: a grasp descent blocked by contact waits out `max_steps` (120 steps).** The settle test accepts a
  contact stop only under 10 mrad. Above that, or when the governor keeps backing the command off a contact so it
  never "arrives", the move waits until max_steps and then closes the gripper anyway: 1 of 11 descents on fresh b&n
  seeds, about 108 wasted steps each.

## 3. Predictive control (flags, default off)

- `pc_stop`: grasp descents. Once the command reaches the grasp pose, a receding-horizon least-squares plan of
  target offsets (8 steps, last 2 on the goal, |offset| <= 12 mrad per joint, planned live site <= 1 mm past the goal
  along the approach) settles the arm. Each step's target is re-planned from the measured state. The move finishes
  when the model says a command put back on the goal keeps the arm within tolerance. On the engine (open loop) this
  reaches 2 mrad in 7-8 steps instead of 9-10: **worth about 1-2 steps per grasp**.
- `pc_contact`: in moves that wait for the arm to settle, a live arm that misses the model's one-step free-motion
  prediction by more than 1.5 mrad for 2 steps in a row (3 before the command arrives) is held off by a contact, and
  the wait ends. B&n 9850001 (camera): 729 -> 638 steps.
- `pc_probe` (+ `pc_probe_tol`, `pc_probe_onset`, `pc_probe_settle`): probe slides detect the wall as the live
  wrist trailing the model's free-motion prediction, with no hold-still before each slide. True state: probe steps
  486 -> 363 (8 probes). But placement Q fell on true-state probe forms (24 reps: mean Q 0.989 -> 0.92 after fixing
  soft-contact misses), so it needs the camera A/B before anyone uses it.
- **Trajectory shaping in free space (plan item b) was not built.** The flange cruises at the governor cap already
  (0.5 m/s commanded, 0.49 peak, Pony's audit). Braking earlier without overshooting the target bought 1 step in the
  model study, and the governor never clips a planned stop offset (they are small).

## 4. A/B (camera path, Modal tng4480, paired arms in one app, --deterministic)

(results below)
