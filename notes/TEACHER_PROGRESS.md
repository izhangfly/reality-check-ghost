# Item B: privileged-state fastener teacher, progress

Branch `B-fastener-teacher`. Owner: Tejas (@tng4480), written by Tejas's Claude overnight 28 Nov.

## What it is
`rc/oracle/fastener_teacher.py`: scripted expert on `TabletopCell` that reads true part/seat poses every step
and drives the arm with joint deltas through the official step boundary (scores are the engine's own points).
Never submittable (the judge sends no true poses).

- `rc/oracle/fastener_engine.py`: every engine-specific name and constant (table z, pad geoms, seat kinds,
  step limits) plus the gripper command -> pad gap calibration measured from the model.
- `rc/oracle/fastener_arm.py`: exact kinematics on a scratch MjData of the engine's own model, resolved-rate
  Cartesian control on the commanded target, IK and collision checks.
- `tools/teacher_fastener.py`: `eval` (success per task and start state) and `record` (demo episodes).

## Results (engine 742e99b, public profile, nudge on)
| Run | bolt_to_tray | bolt_and_nut_to_fixture |
|---|---|---|
| v1, seeds 100-129 | 30/30, 110.6 pts, 104 steps, Q 1.00 | 30/30, 88.2 pts, 353 steps, Q 0.81 |

Command: `python tools/teacher_fastener.py eval --seeds 100-129 --workers 2 --out $RC_STORE/runs/fastener/teacher_eval_v1.json`

## Next
- Demo recording (tars in the public-demo layout -> `rc.data.import_episodes` -> LeRobot v3).
- Bolt position quality (dropped M16 lands off-centre: Q limited by `bolt_m16x50 position`).
- Stand-in hidden-task pack under `configs/fastener_tasks/` and every part x seat combination.
