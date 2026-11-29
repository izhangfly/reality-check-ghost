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

- `pc_settle_lead` (+ `pc_settle_mm`): grasp descents end the settle wait once the model says the arm will be
  within tolerance `lead` steps later and the site within 1.2 mm. No command changes. Never for small parts: with
  lead 2 on M12 nuts and washers the grasps missed and looped to the step limit. True state, 24 stand-in reps: descent
  steps 342 -> 286 at lead 3, Q 0.935 -> 0.936.

## 4. A/B (camera path, Modal tng4480 CPU/OSMesa, paired arms in one app, --deterministic, fresh seeds)

Contest = (tray + b&n + 6 x stand-ins) / 8, stand-ins 3 public : 1 eval-like (b7c_standins / b7c_evalprof,
4 seeds per form). Pairs with a harness timeout in either arm are left out. Deltas in points per rep, [90 % bootstrap
CI]. Steps and Q are over reps both arms completed. 0 protective stops in every arm of both rounds.

**Round 1: build-sub11 3f96344 + HF 2b16b2e, 1,200 + 996 rows, seeds 9850001+.**

| arm | contest | b&n (n=21-22) | public stand-ins (n=181-184) | eval-like stand-ins (n=172-178) |
|---|---|---|---|---|
| pc_probe | +0.64 [-0.17, +1.60] | **+4.63 [+0.95, +11.5]**, steps 595 -> 550, Q 0.967 -> 0.975 | -0.18, steps 293 -> 285, Q 0.857 -> 0.839 | +0.86 [-0.09, +1.99] |
| pc_stop | -1.01 [-2.42, +0.42] | +3.0 | **-2.30 [-4.31, -0.44]** | -0.62 |
| pc_contact | +0.11 [-0.61, +0.85] | +0.07 | -0.09 | +0.78 |
| pc_contact + pc_stop | -1.15 [-2.64, +0.37] | +3.1 | -2.47 | -0.86 |

By form (round 1, pc_probe): the probe forms save about 21-23 steps per rep (hex nut, bore bolt) at about -0.03 Q;
b&n saves 45 steps per rep.

**Round 2: build-sub13 aefae99 + HF 3e3a6a1, seeds 9860001+, stopped at 892 + 528 rows for the budget.**

| arm | contest | b&n (n=13-15) | public stand-ins (n=132-139) | eval-like stand-ins (n=97-107) |
|---|---|---|---|---|
| pc_probe | -0.19 [-0.77, +0.22] | **+1.05 [+0.70, +1.42]**, steps 643 -> 593, 14 better / 1 worse | -0.65 [-1.72, +0.05], Q 0.861 -> 0.842 | +0.20 [-0.21, +0.61] |
| pc_settle_lead=3 | -0.36 [-1.21, +0.33] | -0.73 | -0.68 | **+0.82 [+0.22, +1.49]** |
| pc_probe + settle_lead | -0.25 [-1.22, +0.62] | +0.36 | -0.69 | +0.69 |
| + pc_contact | -0.06 [-0.89, +0.75] | -0.03 | -0.39 | **+1.06 [+0.31, +1.86]** |

**Verdict.** No flag is positive on the contest total, so none goes in a build.
- `pc_probe` reliably speeds up b&n (+4.6 and +1.0 in two rounds, 45-50 fewer steps), but it costs about 0.02 Q on
  probe-centred stand-in placements: the earlier, less loaded wall reads centre slightly worse. b&n is 1/8 of the
  score, so this nets out to about zero.
- `pc_stop` loses Q: grasping right after an overshoot stop.
- `pc_settle_lead` and `pc_contact` help the eval-like stand-ins in round 2 but not the public ones. That is worth a
  bigger run if budget allows, since both only change when the next phase starts.
- The speed lever the servo model can reach is small. The arm already cruises at the governor cap, and the waits it
  can cut (descent settle about 2 steps per grasp, probe holds about 20 steps per centring) trade against grasp and
  centring precision.

Spend: about $61 billed for both rounds (CPU containers, after the L40S requests got no capacity), plus round 2's
last partial hour.
