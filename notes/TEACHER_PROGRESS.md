# Item B: privileged-state fastener teacher, progress

Branch `B-fastener-teacher`. Owner: Tejas (@tng4480), written by Tejas's Claude overnight 28 Nov.
The teacher line is now the main submission controller (Ian, board 01:44): perception fills the same state.

## Round 3, 28 Nov afternoon (Tejas's Claude, teacher): robustness, touch, stress, real data
- **#14 (in main via #16): robustness to perception error.**
  - Wrist re-look before every push.
  - Centring squeezes: a nut going to a pocket gets 2 extra squeezes at 60 deg, a washer going over a hole or
    onto a bolt gets 1 at 90 deg. The in-hand frame along the pads is then exact to ~0.1 mm.
  - Washer servo at the release height.
  - Head-grasp fallback to a shank grasp.
  - Noisy truth, pack v3 (26 tasks x seeds 0-11): x1 286 -> 305/312, x1.5 264 -> 299, x2 241 -> 279.
- **#17: size check by touch, plus the real-arm gripper fix.**
  - `TOUCH_GAP` holds the engine's gap readings per kit.
  - A part whose reading clearly belongs to another kit is put back, the source gets `Hint.SIZE`, and the goal
    goes to the swapped part. Label-swap tests: every decoy case goes from 0/6 to 6/6.
  - The organisers' real dataset shows the real 2F-140 reads ~0.05 lower on the same part, which made main judge
    every real grasp a miss. Camera sweep: main 0/8 -> #17 8/8.
  - `grip_selftest` tells the engine's gripper from the real one; the touch guard rejects parts on the engine only.
  - Write-up: `notes/REAL_DATA_CHECK.md`.
- **#20: perturbation layer and scene stress.** `rc/robust/fastener_perturb.py`, wired in as `--perturb` and
  `--stress` on `tools/eval_teacher_submission.py`. Per-axis camera-path table: `notes/STRESS_SWEEP.md`.
- **Open:**
  - The M12 nut and M20 washer slip in the engine's grip; slower carries make it worse. The small-part tasks
    have moved to the hidden-standins thread.
  - Goal-goal size swaps recover only partly: sort_three_bolts M16<->M24 2/6.
  - joint_bias: the teacher assumes the arm reaches the tracked command.
  - The new engine a4979fc adds an always-on safety box (Alex's governor PR).

## Event engine f864e36 (28 Nov, Tejas's Claude; PRs #9 -> #10 -> #12, stacked)
`RC_ENGINE=$RC_STORE/org/reality-check-practice-f864e36/engine` (tool assembly clocked 7pi/8 about tool0:
`fastener_geom.TOOL_MOUNT_YAW`, `RC_TOOL_MOUNT_YAW=0` for the GitHub pack 8eda78f). Truth, judged-like package path:
| | bolt_to_tray, seeds 100-159 | bolt_and_nut, seeds 100-159 | stand-in pack v3, seeds 0-7 |
|---|---|---|---|
| main 41cc0e8 (on 8eda78f) | 60/60, 104.2 pts | 58/60, 79.9 pts, 498 steps | 48/52 (seeds 0-1, Ian) |
| #12 head (f864e36) | 60/60, 108.5 pts, 120 steps | 60/60, 90.1 pts, Q 0.95, 398 steps | 206/208, 93.2 pts |

What mattered: leaning bolts laid down and re-grasped lying when no side-held pose clears the table/tray; carries
check the joint line (robot, held part vs table/fixture, NumPy self-collision); wrist joint 6 kept off +-2pi; light
PLA parts allow full-speed carries; the 2F-140 pad midpoint is +0.6 mm off the site y (grasp frame centred there);
M16 head grasp with the pads' lower edge at the bearing face. Tried and rejected: pushing a leaning bolt over (it
leans on the fixture face), v_fine >= 0.09 (pack Q and success drop), low head grasp on the M24 (slips).
Open: cov2_sort_three_bolts s5 and cov_bolt_nut_washer s5 (M30 rim stalls, time); cov2_through_washer_m24 s1
(washer let go 5.35 mm off, tol 5: in-hand slide during closing is invisible to the camera-mode grasp frame).
Diagnostics: per-step package-path traces (`_official_step` hook) are the quickest way in; `--cfg k=v` A/Bs
TeacherConfig on the judged path. Machine limits: `--workers 4`, `nice -n 15`, one eval at a time.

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
| truth, seeds 100-129 (bb81f2c) | 30/30, 112.0 pts, 93 steps, Q 1.00 | 30/30, 93.1 pts, 277 steps, Q 0.88 |
| truth, seeds 200-299 (357d559) | 100/100, 111.8 pts, 94 steps | 100/100, 92.9 pts, 280 steps, Q 0.87 |
| noisy truth (`--state noisy`), seeds 100-119 (bb81f2c) | 20/20, 109.7 pts | 20/20, 79.8 pts |
| Ian's perception (`CellPerceptionSource`), seeds 100-129 | 29/30 (fe8fff9 and earlier) | 16/30, 46.1 pts mean, ~500 steps when completed (bb81f2c) |

Per part with perception (bb81f2c, bolt_and_nut, 30 seeds): M16 lying 20/20, leaning 7/10; nut flat 14/20, on edge
5/10. Tray (30 seeds): washer 15/15, M30 lying 6/6, standing 3/3, leaning 5/6. History: start of night truth 30/30 +
30/30 (88.2 pts, steps clipped at 0.05 rad by the old adapter); first perception run 0/16 (held-part frame from
perception); perception bolt_and_nut 1/10 -> 4/10 -> 16/30 over the night.

Stand-in hidden pack (skills agent's `configs/fastener_tasks/`, 19 tasks, branch `skills-hidden-coverage`), truth:
seeds 0-7 113/152 (start of night) -> 152/152 (357d559, still 152/152 at bb81f2c); seeds 8-15 150/152 (then M30-to-hole
16/16 with 6 attempts). Noisy truth, seeds 0-7: 137/152; below 8/8: washer over a hole (M16 3/8, M30 2/8: no
centring feature, 5 mm band, needs <= ~2 mm fixture + in-hand error), M16 to tray, M30 to hole, bolt through washer,
washer on bolt 7/8 each.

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
- bolt_and_nut: the skills survive Ian's quoted error levels (noisy 20/20). With real perception (16/30) the losses
  are: the nut held 4-6 mm off in the hand (ends on the pocket rim; compliance + offset search recover some),
  on-edge nuts (misread as flat, or the estimate stays at the pre-push spot), and no look verifies a part once it
  is in its seat, so a wrong grasp frame goes unnoticed. Biggest levers for perception: act on `Hint.VERIFY`, and
  re-acquire a part that moved (after a push or a release).

## Demonstrations
`$RC_STORE/teacher/episodes_v1/<task>/<seed>.tar` (seeds 1000-1079): 80 bolt_to_tray + 79 bolt_and_nut (1 failed seed
dropped). `$RC_STORE/teacher/episodes_v1_noise/`: 20 + 20 with DART-style joint-noise bursts (0.02 rad, 3%/step,
6 steps, free-space phases only; seeds 2000-2019 tray, 2020-2039 bolt_and_nut). Layout = public demo set +
`action_teacher.npy` (clean labels) and `phases.json`. LeRobot v3 proof imports: `$RC_STORE/teacher/lerobot/teacher_v1_50`
(25 per task, 11,582 frames) and `teacher_v1_noise_20` (10 per task, 7,194 frames). Total RC_STORE use ~5 GB. The
first 106 clean tars were recorded with older teacher commits (`repo_commit` in each metadata.json).
```sh
python tools/teacher_fastener.py record --seeds 1000-1079 --workers 2 --out $RC_STORE/teacher/episodes_v1
python tools/teacher_fastener.py record --seeds 2000-2019 --noise 0.02 --noise-prob 0.03 --out $RC_STORE/teacher/episodes_v1_noise
python -m rc.data.import_episodes --src $RC_STORE/teacher/episodes_v1 --out $RC_STORE/teacher/lerobot/teacher_v1 --workers 2  # ~19 s/episode (AV1)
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

## Insertion (all sources)
Bore, pocket and shank descents watch proprio for a stall (live wrist stops above the command, against the sag
measured before the descent); on a stall: back up and try an offset spiral (bores, shanks) or side offsets then yaw
(pockets). During the descent the command follows the wrist's sideways deflection (compliance, `comply_gain`), so
chamfers guide the part.

## Camera-source behaviour (only when the source is not `inhand_reliable`)
- hover through both wrist looks (12 steps), then freeze the grasp target and the hand frame at that estimate;
- held-part pose = live wrist pose x grasp frame (snapped: centred between the pads, flats square to the pads);
- resting parts snapped to their kit rest height; a 'standing' bolt next to the block's -y face treated as leaning;
- after a release, trust the hand's estimate unless a fresh confident look shows the part fallen or > 3 cm away;
- after each placement, a verify look (wrist 22 cm above the seat, `Hint.VERIFY`);
- a bolt jammed < 2 cm into its bore keeps searching (let go shallow, it tips over);
- a pushed nut whose estimate stays at the pre-push spot is looked for where it should have landed; after a missed
  nut grasp the nut is pushed over once (an on-edge nut read as flat).

## Engine-specific constants (re-tune for the kick-off engine)
`rc/oracle/fastener_geom.py` (TABLE_Z, step limits, HOME_Q), `rc/oracle/fastener_engine.py` (pad geom and site names;
gripper table measured from the model), seats/fixture from the state (`TruthSource` copies the engine's). All skill
heights are relative to `FastenerState.table_z`. Kinematics in the sim come from the engine model itself.

## Next
- Perception: act on `Hint.VERIFY` (wrist above the seat after each placement) to re-measure the placed part.
- A re-grasp from inside the seat (a nut wedged on the pocket edge, a bolt jammed in a bore).
- Leaning brass M30 to its hole; nut-on-edge with perception.
- Speed: bolt_and_nut takes ~300 steps (60 s budget = 1200); joint-space carries could be faster.
