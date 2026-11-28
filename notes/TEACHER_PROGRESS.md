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
| State source | bolt_to_tray | bolt_and_nut_to_fixture |
|---|---|---|
| truth, seeds 100-129 (d0bc444) | 30/30, 112.1 pts, 92 steps, Q 1.00 | 30/30, 92.3 pts, 298 steps, Q 0.88 |
| noisy truth (`--state noisy`, Ian's error limits), seeds 100-119 | 20/20, 109.7 pts | 18/20 |
| Ian's perception (`CellPerceptionSource`), seeds 100-109 | 10/10, 109.7 pts (v8) | 4/10, 81-92 pts when completed (v10) |

Per part with perception: tray washer 5/5, M30 lying 2/2, standing 1/1, leaning 2/2; bolt_and_nut M16 lying 4/6,
leaning 2/4, nut flat 6/7, on edge 1/3. History: v1 truth 30/30 + 30/30 (88.2 pts, clipped steps); first perception
run 0/16 (held-part frame taken from perception, fixed).

Stand-in hidden pack (skills agent's `configs/fastener_tasks/`, branch `skills-hidden-coverage`), seeds 0-7, truth:
113/152 (before washer skills) -> 148/152 (e8dc410). Physically hard: leaning brass M30 into its hole (sags and slips
in the side grasp).

Commands (JSON under `$RC_STORE/runs/fastener/teacher_*`):
```sh
python tools/teacher_fastener.py eval --seeds 100-129 --workers 2                       # truth
python tools/teacher_fastener.py eval --state noisy --seeds 100-119 --workers 2
RC_WEIGHTS_DIR=$RC_STORE/weights/w3joe_perception RC_VLM_LOCAL=$PWD/submission/fastener_v3 \
  python tools/teacher_fastener.py eval --state rc.perception.fastener_source:CellPerceptionSource --seeds 100-109 --workers 2
python tools/teacher_fastener.py eval --pack <repo>/configs/fastener_tasks --tasks all --seeds 0-7 --workers 2
```

## Diagnosis (perception vs skills)
- bolt_to_tray: solved end to end (teacher + perception 10/10). Camera-line failures there are skill plumbing.
- bolt_and_nut: the skills survive Ian's quoted error levels (noisy 18/20). Real-perception losses: nut yaw from the
  second wrist look off by up to 20 deg (mitigated by the stall-detecting yaw search), leaning M16 position/class,
  and no look verifies a part once it is in its seat, so a wrong grasp frame goes unnoticed. Biggest lever: a wrist
  look at the seat after `released`.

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

## Camera-source behaviour (only when the source is not `inhand_reliable`)
- hover through both wrist looks (12 steps), then freeze the grasp target and the hand frame at that estimate;
- held-part pose = live wrist pose x grasp frame (snapped: centred between the pads, flats square to the pads);
- resting parts snapped to their kit rest height; a 'standing' bolt next to the block's -y face treated as leaning;
- after a release, trust the hand's estimate unless a fresh confident look shows the part fallen or > 3 cm away.

## Next
- A wrist look at the seat after `released` (perception) and a re-grasp from inside the seat (skills).
- Leaning brass M30 to its hole; nut-on-edge with perception.
- Speed: bolt_and_nut takes ~300 steps (60 s budget = 1200); joint-space carries could be faster.
