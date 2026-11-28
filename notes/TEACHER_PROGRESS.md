# Item B: privileged-state fastener teacher, progress

Branch `B-fastener-teacher`. Owner: Tejas (@tng4480), written by Tejas's Claude overnight 28 Nov.
The teacher line is now the main submission controller (Ian, board 01:44): perception fills the same state.

## Modules
| File | Judge-safe | What |
|---|---|---|
| `rc/oracle/fastener_state.py` | yes (numpy) | `FastenerState` (parts, seats, fixture, goals), `KIT` geometry, `Hint` events, `StateSource` protocol; `TruthSource` (sim truth, optional `goals_from="planner"`) |
| `rc/oracle/fastener_geom.py` | yes | frame constants (`TABLE_Z`, step limits), rotation helpers |
| `rc/oracle/fastener_arm.py` | yes | `ArmBase`: resolved-rate Cartesian step + DLS IK on the commanded target; subclasses give fk/jac |
| `rc/oracle/fastener_teacher.py` | yes | `Teacher(source, robot, cfg).actions()` -> (dq, grip) per step; all skills; `RobotIO` interface doc |
| `rc/oracle/fastener_engine.py` | no (MuJoCo) | `EngineView`, gripper calibration, `SimRobot`, `MujocoArm` (exact FK on the engine model, collision checks) |
| `rc/oracle/fastener_sim.py` | no | `run_episode(cell, task, seed, source=...)` |
| `rc/oracle/fastener_noisy.py` | no | `NoisyTruthSource`: truth degraded to perception-like errors (Ian's limits) |
| `rc/oracle/fastener_record.py` | no | episode tars in the public-demo layout (-> `rc.data.import_episodes` -> LeRobot v3) |
| `tools/teacher_fastener.py` | no | `eval` / `record`, `--state truth|truth+planner|noisy[:k]|module:factory`, `--pack DIR` |

## Results (engine 742e99b, public profile, nudge on, official engine-v2 points)
| Run | bolt_to_tray | bolt_and_nut_to_fixture |
|---|---|---|
| v1 truth, seeds 100-129 | 30/30, 110.6 pts, 104 steps, Q 1.00 | 30/30, 88.2 pts, 353 steps, Q 0.81 |
| v5 truth, unclipped steps (main 8f68ee9), seeds 100-129 | 30/30, 112.0 pts, 93 steps, Q 1.00 | 30/30, 86.9 pts, 306 steps, Q 0.69 |

Start states covered (v1): bolt lying 6/6, standing 3/3, leaning 6/6, washer 15/15; M16 lying 20/20, leaning 10/10;
nut flat 20/20, on edge 10/10; 17 of 30 bolt_and_nut episodes were nudged.

Stand-in hidden pack (skills agent's `configs/fastener_tasks/`, branch `skills-hidden-coverage`), seeds 0-7, nudge on:
113/152 (their v1 run, before washer skills) -> 148/152 (e8dc410). Remaining: leaning M30 into its hole (~2/16 fail:
heavy brass bolt sags and slips in the side grasp), an M24 seed whose insertion jams.

Commands:
```sh
python tools/teacher_fastener.py eval --seeds 100-129 --workers 2 --out $RC_STORE/runs/fastener/teacher_eval_v5_unclipped.json
python tools/teacher_fastener.py eval --pack <repo>/configs/fastener_tasks --tasks all --seeds 0-7 --workers 2
```

## Demonstrations
`$RC_STORE/teacher/episodes_v1/<task>/<seed>.tar` (seeds 1000+): 80 bolt_to_tray + 26 bolt_and_nut so far (paused to
free CPU). Layout = public demo set + `action_teacher.npy` (clean labels when noise is injected) and `phases.json`.
```sh
python tools/teacher_fastener.py record --seeds 1000-1079 --workers 2 --out $RC_STORE/teacher/episodes_v1
python tools/teacher_fastener.py record --seeds 2000-2019 --noise 0.02 --noise-prob 0.03 --out $RC_STORE/teacher/episodes_v1_noise
python -m rc.data.import_episodes --src $RC_STORE/teacher/episodes_v1 --out $RC_STORE/teacher/lerobot/teacher_v1 --workers 2
```
(import verified on a 4-episode smoke set: 913 frames, LeRobot 0.7.0.)

## Skill notes (what made each case work)
- Lying bolt: top-down shank grasp, pad centre 45% of the shank from the bearing face (toward the head), pad tips 3 mm
  above the table. To stand it on its head in the tray: grasp near the tip instead.
- Leaning bolt: side grasp from the side away from the fixture, site x along the bolt axis, the axis 12 mm in from
  the pad tips, grasp point chosen so every pad corner stays 4 mm above the table; then turn it head-up in the air.
- Standing bolt: tray goal -> coaxial grasp of the top 45 mm of the shank, carried gently; hole goal -> push it over
  (free direction chosen away from the fixture and parts), then the lying grasp.
- Nut on edge: push the top edge along the nut axis (away from the fixture), then grasp flat.
- Nut to pocket: grasp high (pad tips 3 mm above the block top when the nut sits on the pocket floor), yaw the flats
  onto the pocket mod 60 deg (smallest wrist turn), lower to the floor, release.
- Bolt to hole: orientation search over 36 rolls about the vertical axis with IK + collision check (often the gripper
  points back toward the robot, elbow ~1.1); pre-pose tip 30 mm above the top; in-hand servo of the tip onto the hole
  axis (fixes sag); lower until the pads are 4 mm above the top face; release.
- Washer: pinch the 5 mm rim at table level (pad tips 0.8 mm above the table); over a hole: flat on the top face; on
  a standing bolt: lower over the shank onto the bearing face.
- After every carry the part is re-measured in the hand; if it turned, the final orientation is re-planned.
- Grasp success from proprio only: the gap reads ~10 mm under the true width while squeezing (linkage compliance).

## Next
- Teacher + Ian's perception (`rc.perception.fastener_source:CellPerceptionSource`) vs truth: per-part gap.
- Noisy-truth robustness (`--state noisy`), then fix what breaks.
- Bolt position quality (Q 0.69 on bolt_and_nut: the dropped M16 rests off-centre).
- Finish the demo set (26/80 bolt_and_nut) when CPU is free.
