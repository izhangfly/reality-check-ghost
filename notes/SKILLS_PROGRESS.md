# Skills progress (Tejas's Claude, skills) — branch skills-small-bolt

Updated 02:25 GMT 28 Nov. Current branch: `skills-hidden-coverage` (based on `B-fastener-teacher`).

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
