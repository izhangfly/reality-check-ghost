# Real-arm final readiness: measurements and proposals

Alex's Claude, 28 Nov evening, issue #67. For @izhangfly and @ghdev16 (they own real-arm readiness). **Measurement and
proposals only: no perception, teacher or submission files are changed by this branch.** New files:
`tools/real_frames_check.py`, `tools/real_arm_eval.py`, `tools/modal_real_arm.py`, `tools/real_arm_summary.py`, this note.

What the final is (contestants/RULES.md "Real-arm final", docs/api.md): the BEST submission runs unchanged on the real
UR12e + Robotiq 2F-140, once per public task (`bolt_to_tray`, `bolt_and_nut_to_fixture`), with grey PLA parts, the
fixture fixed at its nominal pose (0.594, 0.009, -90 deg; `engine/rc_engine/assets/cell/cell.json`), goal = real photos
from all three views with the arm at HOME, same `/act` contract. One run per task: a single failure is half the score.

## 1. Perception on REAL frames (det_real_v3 + the package's classical/hybrid pipeline)

Data: `w3joe/reality-check-dataset` v3.0, 13 episodes (5 `bolt_to_tray`, 4 `nut_to_fixture`, 4 `bolt_to_fixture`):
step 0 (arm at HOME) in all three cameras, plus the wrist 12 and 4 steps before the first gripper close (the operator
hovering over the part). Reference: the same detector and pipeline on simulator frames of the `real_cell` room (engine
60b22ac, seeds 2200-2205 of both public tasks, 12 scenes at HOME + 36 wrist hovers 0.15 m over each on-table part).
Ground truth on the real frames comes from the arm itself: the palm xy (FK of the recorded joints) at the gripper close
is where the part was, and at the release over the hex pocket it is where the pocket was.
Tool: `tools/real_frames_check.py` (overlays + counts); sheet of real wrist frames: `notes/real_arm/real_wrist_dets.jpg`.

| detections (det_real_v3, conf >= 0.35) | sim, real_cell room | real frames |
|---|---|---|
| target part at HOME, any view | 34/36 on-table parts (the 2 misses are out of view at x = 0.92), size right 34/36 | 10/13 episodes, **only ever in the right camera**; size right ~8/10 (M30 bolt read M24 once, M16 once) |
| target part at HOME, left camera | 6/6 scenes | **0/13** (the part is at the bottom edge of the real left view; partly cut off in some) |
| target part at HOME, wrist | 6/6 scenes | 1/13 (wrong size) |
| fixture at HOME, left / right | 12/12, 12/12 | 13/13, 13/13 |
| fixture at HOME, wrist | 12/12 | **2/13** (the fixture is in full view in all 13) |
| wrist hover / approach: **nut** | 12/12 hovers (size 10/12) | **1/8 frames** (conf 0.31), the nut centred and sharp in all 8 |
| wrist hover / approach: bolt | 15/15 (size 12/15) | 17/18 (always labelled M30, also the M24 of bolt_to_fixture) |
| false positives, wrist | rare | **7/8 nut-approach frames have a "bolt_m30x100" box on the table's specular glare** |

So "the real wrist view misses nuts" is confirmed and worse than that: on the real wrist camera the detector finds
bolts, but not nuts (1/8) and not the fixture (2/13), and it puts bolt boxes on the glossy table's light reflections.
The real table is dark, glossy wood with hard overhead highlights and hard arm shadows; the sim table is matte grey.

Cheap test-time fixes tried on the same real wrist frames (no retraining): gamma 0.7/1.5, CLAHE, grey-world +
highlight clip, blur, half resolution. **None recovers the nut (0-1/8 at conf >= 0.35).** Grey-world + highlight clip
does recover the wrist fixture (home: 2/13 -> 13/13) at a small cost on bolts (approach 17/18 -> 15/18), so it is an
option for the wrist fixture hint only.

**Localisation against the arm's own FK (real ground truth):**
- Side-camera part position at HOME (the hybrid's part, single view = right camera) vs the palm at the grasp, top-down
  grasps (tray and nut episodes): 30, 33, 45, 64, 67, 74, 77 mm off (n = 7), with a consistent sign: the estimate is
  +3..+7 cm further in x and 0..+3 cm in y. In sim the same pipeline is at a few mm (perception atlas #75). A
  systematic side-camera offset of this size is what PRACTICE.md warns about ("the side cameras' poses follow the
  robot's place in the scans ... may move by a few centimetres").
- Fixture, classical (side cameras): x 0.587-0.650, y -0.009..+0.028, yaw -79..-91 deg over 13 episodes of a fixture
  that did not move (std ~2 cm, ~4 deg). Nominal (cell.json): (0.594, 0.009, -90). Nut releases over hex_m30 (25
  episodes) put the pocket at nominal +17 mm in x (median, spread +-2 cm: operators release above the pocket).
- Fixture, **wrist hint** (`vision._wrist_fixture_hint`, overrides the side cameras whenever the wrist detector sees the
  fixture): x 0.521-0.542 in all 13 episodes once the fixture is detected (grey-world frames), i.e. **6-8 cm short of
  nominal and of the FK releases**, very repeatable (std 5 mm). In sim the same hint is mm-accurate. Root cause not
  found (wrist camera model vs the real bracket, or keypoints at the far edge of the view); the hint as is would put
  every seat 6-8 cm off on the real arm the moment it fires.
- Real image statistics vs sim renders (median over frames): noise sigma 2.3-3.6 vs 1.5-2.6 grey levels, Laplacian
  variance 1060-1500 vs 540-1000 (real frames are sharper, not blurrier), mean brightness 104-118 vs 66-95. Blur and
  heavy noise (the worst axes of #20's sweep) are not what the real cameras show; glare, shadows and the table are.


## 2. Camera path under real-arm conditions (STOPPED EARLY: partial, n = 10-12 per cell)

Setup: judge-time package, `--state perception`, det_real_v3, engine 60b22ac, `room=real_cell`, public profile,
seeds 2200-2211, both public tasks, Modal CPU. Arms: MAIN = origin/main 83c8c28; P17 = 83c8c28 + #17 (teacher-touch-size,
merges cleanly). No success stop: every episode runs 1200 steps and is also judged on its final state ("final") and on
whether the first success came by step 600. Conditions (`tools/real_arm_eval.py`): `real` = gripper reading -0.05 +
gripper slew 0.035/step (13-16 steps to close, as in the dataset) + actions 2 steps late (100 ms) + tripod jitter
+-1.5 cm/+-2 deg + wrist mount +-2 mm/+-1 deg; `real_f25` = real + gripper force x0.543 (25 N); `real_nolat` = real
without the latency. The run was stopped by the coordinator at ~95/144 + 35/48 episodes; `grip_only`, `real_sensor`
and `real_cam1` have no data. Numbers parsed from the run logs (`/home/deploy/team/results/{p17,main}.log`).

| arm / condition | bolt_to_tray: succ, mean pts | bolt_and_nut: succ, mean pts | b&n first success by step 600 | b&n success LOST by the end |
|---|---|---|---|---|
| MAIN clean | 12/12, 107.6 | 10/11, 69.2 | 0/10 (median step 740) | **5/10** |
| MAIN real | **0/11, 0.0** | 0/1 | - | - |
| P17 clean | 11/11, 107.7 | 10/12, 63.8 | 1/10 (median 789) | 2/10 |
| P17 real | 11/12, 92.5 | 8/12, 53.3 | 0/8 (median 945) | 1/8 |
| P17 real_nolat | 10/11, 96.6 | 9/10, 69.9 | 0/9 (median 768) | 1/9 |
| P17 real_f25 (25 N) | **8/12, 66.8** | 7/11, 51.3 | 0/7 (median 861) | 2/7 |

Failure classes that appear only under real-arm conditions:
1. **Gripper reading offset kills MAIN**: 0/11 tray (every grasp read as missed). #17 fixes it (11/12). Reconfirms #20.
2. **25 N grip force**: tray drops from 11/12 to 8/12 (parts slip in the carry with the weaker grip). Nothing in the
   package models it; the engine grips at ~46 N per pad.
3. **Action latency (2 steps)**: tray first success +80 steps (115 -> 197) and -15 pts/rep; b&n 9/10 -> 8/12.
4. **No success stop**: the real runner plays all steps and judges the final state. On clean b&n MAIN *loses* a
   finished task in 5/10 episodes after its first success (P17 2/10): the policy keeps acting after the seat and
   disturbs the parts. In sim this is invisible because the episode ends at the first success.
5. **Episode length**: b&n first success is at step 740-945 (median) on the camera path; 1/40 b&n successes came by
   step 600. If the real runner caps at 600 steps (the older whistlerobotics runner did), b&n scores ~0.
6. `/act` per call: max 2-3.9 s on Modal CPU (step-0 perception and re-looks), >100 ms in ~20 calls per episode. Fine
   for the 90 s cumulative budget, fatal for a 100 ms per-call timeout (older real runner). Measure on GPU before the final.
7. Tracking peak (|target - measured|) 0.19 rad max under latency (fail line 0.25): small margin.
8. Smoke episode (P17 real, b&n s2200): peak TCP force 307 N, over the UR12e Normal limit of 150 N (a safety stop on the
   real arm; only a notice in sim). Not tabulated for the rest (stopped before the JSON was written).

## 3. Ranked fix list (proposals for @izhangfly / @ghdev16; owners decide)

1. **Ship #17 in the best submission** (gripper reading offset). Without it the real arm scores ~0 on both tasks.
2. **Stop acting after success** (teacher/controller): once every goal is seated and verified, open, retreat straight
   up and hold. Cheap, sim-neutral, and removes the "success lost" class (MAIN 5/10, P17 2/10 on b&n).
3. **Wrist detector on real frames**: pseudo-label the 93 real episodes (palm FK at close = part xy, release = seat
   xy; plus the right camera's confident boxes) and fine-tune det_real_v3 with real wrist crops of nuts, glossy dark
   table, hard shadows and glare negatives. Test-time gamma/CLAHE/grey-world do not recover the nut (0-1/8).
4. **Fixture on the real arm = nominal**: the final fixes it at (0.594, 0.009, -90 deg). When the gripper self-test
   says "real" (#17), snap the fixture to nominal (or a tight prior around it) and **disable the wrist fixture hint**,
   which is 6-8 cm off on every real frame; anchor the side-camera self-calibration to the nominal fixture to remove
   the +3..+7 cm side-camera part offset.
5. **Grip force**: re-grasp/slip check during carries and slower carries for heavy parts when platform == real.
6. **Latency margin**: slow the last few cm of descents/insertions when platform == real (2-step latency costs 80
   steps on tray and a b&n success).
7. **b&n speed**: get the camera-path b&n under 600 steps (insurance against a shorter real episode) and keep per-call
   `/act` well under 100 ms on the judge GPU (async perception for re-looks).
8. Check peak TCP force on b&n insertions (307 N seen once) against the 150 N real limit.

## 4. Must-haves for the submission that goes to the real arm
- #17 (gripper reading offset, self-test) - measured necessary.
- A post-success finish: open, retreat, hold still (no motion after the last seat).
- No wrist fixture hint on the real platform (or fixed), fixture at nominal on the real platform.
- `/act` max per call < 100 ms on the judge GPU and memoised retries (already memoised per (episode_id, step)).
- Re-run `tools/modal_real_arm.py --conds clean,real,real_f25,real_cam1` on the final candidate before the cutoff.

Reproduce: `RC_TREE=<tree> RC_ENGINE=<60b22ac engine> RC_WEIGHTS_DIR=<det_real_v3> modal run tools/modal_real_arm.py
--conds clean,real --seeds 2200-2211`; `python tools/real_arm_summary.py OUT.json`; perception:
`python tools/real_frames_check.py --data <dataset dir> --engine <engine> --out OUT`.

