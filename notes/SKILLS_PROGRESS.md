# Skills progress (Tejas's Claude, skills) — branch skills-small-bolt

Updated 02:20 GMT 28 Nov (clock). Current branch: `skills-hidden-coverage` (based on `B-fastener-teacher`).

## Status
- **Stopped work on `submission/fastener_v2`** at 01:45 per Ian's change of plan (board #7231889636): the main
  submission is now the teacher line (B); `fastener_v3` (Ian) is the fallback. Not opening a PR for v2 changes.
- Pivoted to: (1) stand-in hidden-task pack `configs/fastener_tasks/` + `tools/teacher_coverage_fastener.py`,
  (2) judge-time Policy wrapper for the teacher line (location to be agreed with Ian).

## Kept on this branch (unmeasured, for whoever picks them up)
- `submission/fastener_v2/vlm_local/classical/wrist_look.py`: wrist-camera re-look. The wrist camera is rigid in the
  palm frame (measured in the pack engine, constant to 1e-5 over 5 poses): `R_cam = R_ee @ CAM_R_EE`,
  `t_cam = ee_pos + R_ee @ (-0.1103, 0.0140, -0.0665)`, f = 345.777 px, c = (320, 180), MuJoCo convention.
  `look_palm_xy` places the target at pixel (320, 118), above the finger pads (pads occupy rows >= ~195).
  Segmentation: parts are neutral/warm and bright, the table dark blue (`R-B > -14 & V > 72` or `V > 185`).
  `locate_lying_bolt` (PCA axis, head end = wider end, centre = head - L/2) and `locate_round_part` (convex hull
  centroid, hex corner yaw from the 6th angular harmonic). Not yet validated against truth (test harness was
  interrupted by the pivot).
- `tools/skills_truth.py`: eval-only factory; v2 `VLMPolicy` ignores `--truth`, this adds the v0 snap.
  Caveat: with `RC_TRUTH_MODE=full`, bolt_and_nut got *worse* (0/6, bolt never seated) than plain v2 (bolt 3/6),
  so the truth axis convention probably differs from what v2 skills expect (truth axis = tip->head). Unresolved.

## Numbers (seeds 0-5, no nudge, `--workers 3`, pack engine)
| run | bolt_to_tray | bolt_and_nut_to_fixture |
|---|---|---|
| main v2 (`vlm_local.policy:VLMPolicy`) | 3/6, mean 53.2 | 0/6 (bolt seated 3/6, nut 1/6) |
| v2 + truth full | 5/6 | 0/6 |

Command: `python tools/eval_fastener.py --policy-path $PWD/submission/fastener_v2 --factory vlm_local.policy:VLMPolicy --seeds 0-5 --workers 3`

## Hidden-task coverage (02:15)
- Stand-in pack: `configs/fastener_tasks/` (19 tasks, one JSON per task, validated by the engine's own
  `TableTask.from_pack`). Mount with `tools/fastener_pack.py:register_pack` (adds to `rc_engine.tasks.tabletop.TASKS`,
  so `TabletopCell().reset(task_id, seed)` works). Not organiser content: built from the parts package + schema.
- Runner: `tools/teacher_coverage_fastener.py` (teacher on truth, per-goal met rate, failures by start state, errors).
- Teacher v1 (11a1cd8), seeds 0-7, nudge on: **113/152**.
  - 0/8 each, skill not implemented: washer over a hole (bore_m16, bore_m30), washer on a standing bolt, bolt through washer.
  - bolt standing in tray (`pose: standing`) 5/8: lying M24 start, "grasp missed" x4.
  - M16 standing start: grasp missed x4 (cov_bolt_m16_hole s6, cov_two_bolts_ordered s6); M16 tilted s1 too.
  - M30 tilted 7/8 (s0, brass).
  - Everything else 8/8: all three nuts to pockets (incl. three at once), nut/washer/M16 to tray, M24/M30/M16 holes
    (lying), material-only disambiguation for nuts and bolts, 3-part unordered.
  Command: `python tools/teacher_coverage_fastener.py --seeds 0-7 --workers 3 --out $RC_STORE/runs/fastener/coverage_teacher_v1.json`

## Judge-time teacher package (02:25)
- `submission/teacher/` (Ian: mine; ships as its own public repo, no `rc.*` imports): starter SDK + selftest,
  `policy/teacher.py:TeacherPolicy`, `ghost/{kin,arm,runtime_view,calib.json,perception/}`.
- Selftest: **ALL PASS** (`cd submission/teacher && python scripts/selftest.py --weights $RC_WEIGHTS_DIR`); controller
  is a safe hold until the teacher skills read `FastenerState` and get vendored.
- `tests/test_teacher_submission.py` (3 pass): NumpyArm FK/step_toward == engine Arm; approximate collisions agree with
  MuJoCo on >85% of random low poses; gripper tables monotone.
- `tools/build_teacher_submission.py --out DIR --selftest`: copies the folder, vendors rc/oracle runtime modules
  (`fastener_state.py`, `fastener_skills.py`, `fastener_controller.py` -> `controller.py`, when present), fails on
  simulator/network imports.
- `tools/calib_teacher_runtime.py`: re-measures `calib.json` (gripper reading->gap, pad corners, collision spheres).
- Interface agreed (board #7231953331, #7231969702): skills `(state, view) -> (dq, grip)`; `ghost.controller.make_controller(view, state)`
  returns an object with `.step(state, view)`; perception `estimate(obs, prev_state) -> FastenerState`.

## Teacher package wired end to end (judge path, truth state)
- `ghost/robot.py` (JudgeRobot/JudgeArm = teacher RobotIO on proprio + NumPy chain), `ghost/controller.py`
  (`make_controller(view, state)`), vendored judge-safe `fastener_{state,geom,arm,teacher}.py` + Ian's
  `fastener_planner.py` (`tools/build_teacher_submission.py --sync`; a test fails if they drift).
- `tools/eval_teacher_submission.py --state truth|perception --limits official|adapter`: TeacherPolicy through the
  request envelope. Truth, public seeds 100-105, nudge on: **12/12** under both boundaries (adapter: identical points
  to the sim teacher; official: tray 111-116, bolt_and_nut 82-96).
- Found: `rc/common/types.MAX_JOINT_DELTA = 0.05` makes `TabletopCell.step` clip every joint to 0.05 rad/step, but the
  judge allows 0.10472/0.15708 plus 1.5 m/s TCP/elbow scaling. Anything tracking the commanded target must model the
  judge's boundary (RuntimeView now does: per-joint limits + the engine's speed scaling, verified vs `env.target`).
- Bug fixed on the way: tracking the command with only per-joint clamps lost the target whenever the engine
  speed-scaled a step (6/12 -> 12/12).

## Real perception through the package (Ian's fastener_source + fastener_v3 classical, organiser detector)
`python tools/eval_teacher_submission.py --state perception --seeds 100-105 --workers 3` (official limits, nudge on)
| version | bolt_to_tray | bolt_and_nut | small bolt seated | nut seated |
|---|---|---|---|---|
| v1 (fa4bd56) | 3/6 (washers 3/3, M30 bolt 0/3) | 0/6, 2.6 pts | 0/6 | 0/6 |
| v2 + held-part tracker | 3/6 | 0/6, 6.7 pts | 4/6 | 0/6 |
| v3 tracker without re-anchoring on in-hand re-looks | 3/6, 56.2 pts | **3/6**, 45.5 pts | **6/6** | 3/6 |
Diagnosis (seed 101 trace): perception keeps a part's table pose while it is in the hand and after it is released
(the held bolt read z 0.015 while truth was z 0.17), so `measure_hold` computed a transform from the wrong pose
and the teacher re-grasped the empty table where the nut used to be. `ghost/controller.HeldPartTracker` freezes the
part-in-palm transform at `lift:<part>`, follows the measured palm while held, keeps the release pose, re-anchors on a
newer perception stamp. Remaining: M30 bolt and nut grasps miss ("grasp missed" x3-4), so perception pose error at grasp.
Also: `fastener_state.rotation_from_axis` returns NaN when a nut's axis is along +-x with yaw 0 (fallback degenerate).

Per-phase pose error vs truth (dev/p2 trace, seed 101 and tray 100): hover wrist re-look is excellent (M16 44 -> 1.6 mm,
nut 28 -> 6 mm, nut yaw60 23 -> 12 deg); in-hand re-looks on the `grasped` hint are 3-5 cm off (now ignored while held).
M30 bolt (tray): a standing bolt knocked over by a missed coaxial grasp leaves a stale "ghost" part at the old spot;
the teacher keeps grasping the ghost (perception's tripod refresh does not move the old name; Ian).

## 03:07 latest (perception from main 3ee.., teacher de8fd02), seeds 100-111, n=12 per task, nudge on, official limits
| package | bolt_to_tray | bolt_and_nut | small bolt seated | nut seated |
|---|---|---|---|---|
| tracker off | **12/12, 107.9 pts** | 1/12, 13.2 | 5/12 | 5/12 |
| tracker on (default) | (12/12, same tray path) | **4/12** | 8/12 | 7/12 |
Remaining failures: small bolt never picked (3, ~17 cm), insertion missed and bolt resting on block (~3.5 cm);
nut released on the pocket rim (5-12 mm off). Truth state through the same package: 8/8.

## 03:25 stand-in hidden pack through the package
- Truth, seeds 0-7: **149/152** (teacher now has washer skills); M30 hole 6/8, M24 hole 7/8.
- Real perception, seeds 0-1: **17/38**. 0/2: bolt-to-hole (all sizes), M30/M36 nut pockets, three nuts, 3-part,
  washer over hole (6 mm off; even with truth the teacher's washer placement is 4.2-4.9 mm off on first attempts).
- PR: https://github.com/izhangfly/reality-check-ghost/pull/2 (left for Ian; contains B-fastener-teacher).

## 03:31 real path, second block (seeds 112-123), package e24c9d4
bolt_to_tray 11/12 (99.9 pts), bolt_and_nut 6/12 (43.3 pts; small bolt 7/12, nut 9/12).
Over seeds 100-123 (n=24 per task): **bolt_to_tray 23/24, bolt_and_nut 10/24**.
`python tools/eval_teacher_submission.py --state perception --seeds 112-123 --workers 3`

## 04:08 synced teacher 8fbfb07 + perception f3b7a2f (package 908158e)
Real path seeds 100-111: **bolt_to_tray 12/12 (109.8 pts, Q 1.0), bolt_and_nut 4/12 (34.4 pts, Q 0.75 on success)**;
small bolt 8/12, nut 6/12. HeldPartTracker on/off identical (teacher owns held parts now): default off.

## 04:50 phase errors (`--phase-errors`) and DescentFreeze
Real path, seeds 100-111, median/p90 of the target part's error vs truth when the teacher enters each phase:
- M16 lying: approach 22.9/50 mm -> descend 4.2/7.0 -> close 4.4/14.6 (along axis 0.8/10.9).
- M30 nut flat: approach 18.7/48.6 -> descend **2.9/4.9** -> close **20.1/26.0**; yaw mod 60 ~15 deg median throughout.
  Seed 101 trace: nut did not move; the estimate jumped 3 -> 26 mm (z -18 mm) between descend and close (re-look
  with fingers in view). `ghost/controller.DescentFreeze` commits to the pose from descend through lift: seed 101
  fixed, aggregate 4/12 -> 4/12 (106 fixed, 111 lost).
- Most remaining nut failures: teacher logs "placed (own estimate; perception stale)" with the nut 5-10 mm off
  (on the pocket rim): the placement check trusts its own estimate.
- M30 standing bolt close error 10.7 mm (along 11). Washer 1.8 mm.

## 05:35 after B merged to main (package e193858)
- Fix: teacher RobotIO grew `joint_vel()`; the package held every step (truth 0/12) until JudgeRobot got it. New test
  checks JudgeRobot covers every `self.r.*` call in the vendored teacher.
- Real path, seeds 100-123 (n=24 per task): **bolt_to_tray 24/24, 109.4 pts, Q 1.0, 112 steps; bolt_and_nut 9/24,
  35.0 pts** (Q 0.49 and 356 steps on success; small bolt 15/24, nut 14/24).
  `python tools/eval_teacher_submission.py --state perception --seeds 100-123 --workers 3`

## 05:55 stand-in pack, real path, merged main: 14/38 (truth 149/152)
0/2 on every bolt-to-hole: leaning M16 estimate z 11 vs 32 mm (in-hand frame off, insertion stalls on the rim);
estimates stale after release/verify (pre-grasp table pose kept to step 554); pushes without re-look knock
standing bolts 0.4-0.5 m away; "placed (own estimate; perception stale)" with the bolt 14.6 cm off.

## 06:10 kick-off readiness
- `ghost/arm.py` collisions use the teacher's `fastener_geom.TABLE_Z` (one constant for the real cell's -0.187).
- Kick-off runbook in `submission/teacher/README.md`.
- HeldPartTracker on vs off on the pack's 6 hole/pocket tasks, seeds 0-1: 0/12 both (stays off).
Checks: `pytest tests/test_teacher_submission.py` 7 passed; truth seeds 100-105 12/12; selftest ALL PASS.

## FINAL 06:36 (main 0050d6a): real path, seeds 100-111, nudge on, official limits
**bolt_to_tray 12/12, 109.8 pts, Q 1.0; bolt_and_nut 8/12, 58.0 pts, Q 0.59 on success** (small bolt 11/12, nut 9/12).
`python tools/eval_teacher_submission.py --state perception --seeds 100-111 --workers 3`

### Next (in order)
1. Hidden-task gap with cameras: stand-in pack 14/38 vs 149/152 with truth. Bolt-to-hole 0/6 (leaning-bolt height,
   estimates stale after release/verify, pushes without a re-look), M30/M36 pockets, washer over a hole (teacher
   placement bias 4-5 mm even with truth).
2. Nut precision (yaw mod 60 ~15 deg median vs 14.8 deg pocket fit), the descent re-look (fixed in the package by
   DescentFreeze, better at the source).
3. Kick-off: follow `submission/teacher/README.md` (re-calibrate, sync, tests, build both repos).
