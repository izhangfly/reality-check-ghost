# Camera-path failures: bolt_and_nut_to_fixture (f864e36, det_real_v2)

Owner: Tejas (@tng4480), written by Tejas's Claude (camera-path thread), 28 Nov. Branch `camera-path-fixes`.
Path: judged-like package path (`tools/eval_teacher_submission.py --state perception`), engine f864e36, Ian's
det_real_v2 weights, PR #13 perception. Baseline (Ian, 13:14): tray 12/12, bolt_and_nut 8/12 (54.6 pts); fails 102,
103, 105, 107 (all timeouts); with #14, 103 fixed and 100 lost.

Diagnosis tool (scratch, not committed): one episode with the teacher's event log, perception estimate vs nearest
true part of the same kit at every teacher phase change and every 25 steps, live wrist pose and gap, plus a
left/right/wrist/goal MP4. Outputs: `$RC_STORE/videos/camera_path/{base,fix1}_s<seed>.{json,mp4,log}`.

## Root causes

| Seed | What happened (base = #13) | Cause | Side |
|---|---|---|---|
| 100, 102, 105, 107 | M16 spawns leaning ~33 deg on the block's local **+x** face (head on the table, tip on the face, centre ~23 mm out, local x 0.148). Perception reads it **standing** (xy within 1-2 mm). The teacher's "standing next to a face = leaning" rule only knew the old engine's -y face, so it pushed it over: 5 pushes do nothing (it leans on the face), s102 abandons the goal. | class misread + stale teacher heuristic | perception (class) / teacher (heuristic) |
| 105, 107 | After a push the M16 estimate flickers lying <-> standing (s105: 75 lying, 109 standing; s107: 180 lying, 241 standing) while truth stays tilted. A lying grasp was aimed with a vertical axis (horizontal projection ~0), the hand frame came out wrong, "no IK for hole insert, unchecked", then 12 bore-rim offsets (~600 steps) with the bolt ~20 cm above the block. The nut never got a turn. | flicker + no guard | perception (flicker) / teacher (guard, time cap) |
| 102 | The M30 nut seated (0.1 mm) but the descent logged 4 stalls; then the teacher grasped empty table 5x at [0.823,-0.208]. That "phantom" is the nut's **stale pre-grasp estimate**: its stamp froze at 338 (grasp) through RELEASED (504) and VERIFY (519) to step 1200. Then it parked as done with the bolt unplaced (355 idle steps). | stale estimate of a placed part; teacher abandoned the bolt goal | perception (re-estimate after release) / teacher (trust the release, revisit goals) |
| 103 | M16 placed fine; nut on edge, pushed flat, then 4 grasp misses with the estimate ~5 mm off and the goal abandoned. Fixed by #14 (re-look before the push, centring squeezes) plus revisiting goals. | | teacher |
| 107 (after the fixes above) | M16 placed; the nut pushed flat is then read as **nut_m36** (size misread, same xy). The grasp is sized and checked for a 55 mm nut, so every real grasp of the 46 mm nut reads as "missed" (7x). | size misread | perception / teacher (lock kit) |
| 105, 107 | A new `nut_m36` (on_edge/flat) appears right after the M16 drops into its bore. Probably the seated bolt head. | size/phantom | perception |

Placed parts freeze in perception too: s103 M16 stamp 33 to the end, s107 M16 stamp 241 to the end.

## Teacher fixes (`rc/oracle/fastener_teacher.py`, vendored to `submission/teacher/ghost/`)

From `teacher-goal-retry` (the Teacher round 2 handoff, includes #14):
- revisit unmet goals after the first pass while steps remain (never park early);
- trust a release at the seat (+ the verify look) over an estimate of the same part that is far away (bolt > 15 cm,
  nut > 6 cm) or a look that sees a part of that size in the seat;
- two grasp misses at the same estimated spot: re-look; if it still says that spot, move on and come back later;
- two pushes that leave the reported state unchanged: grasp it as it is;
- #14: re-look before pushes, nut/washer centring squeezes, washer servo, head-grasp fallback.

This branch:
- a 'standing' bolt estimate just outside the block's +x, -y or +y face is leaning on it (`_lean_face`): side grasp,
  with the lean axis (33 deg, head out and down) synthesised in `pose()`;
- a lying grasp keeps the last horizontal axis when the estimate flips upright, and the hand frame is built from it;
- camera sources: no IK for the hole insert, or 5 bore-rim offsets, lay the bolt down and re-grasp from a fresh look;
- a part keeps the kit size of its first confident reading (`lock_kit`);
- suspect-spot goals are retried from the second pass on (the handoff skipped them for two passes, which could park
  the arm with that goal unmet).

## Results

See the table at the end (filled in as runs land).

| Camera path, det_real_v2, f864e36 | bolt_and_nut | bolt_to_tray |
|---|---|---|
| base #13, seeds 100-111 (Ian, 13:14) | 8/12, 54.60 pts | 12/12, 107.59 |
| #13 + #14, seeds 100-111 (Ian, 13:24) | 8/12 (103 fixed, 100 lost) | 12/12 |
| this branch 0d9c9c4, failing seeds 100,102,103,105,107 | 4/5 (107: nut re-read as M36) | |
| this branch b15d714, seeds 100-111 | **12/12, 77.76 pts** | **12/12, 107.59** |
| this branch 374c309 (+ main b480d9d), fresh seeds 112-123 | 11/12, 71.98 pts (120: see below) | **12/12, 108.75** |
| + flat-nut fix (ca9b9ba), fresh seeds 112-123 | **12/12, 77.63 pts** (120 fixed, the other 11 identical) | not re-run (nut-only change) |

Seed 100 on #13 + #14 (`pr14_s100`): the same leaning-M16 cause (re-look, then 6 pushes of a leaning bolt, goal
abandoned); the nut seated.

Seed 120 (fresh): the first push laid the M30 nut flat, perception kept reading it on edge (9 mm high, conf 0.99),
and the "grasp as is" fallback still aimed with the on-edge pose: 7 misses. Fixed in this PR (cherry-pick of
ca9b9ba): pose() aims at a flat nut. Seeds 112-123 bolt_and_nut 12/12; seeds 100-111 not re-run with it here
(Tejas's session ran 100-111 on 374c309).

Command: `nice -n 15 python tools/eval_teacher_submission.py --state perception --tasks bolt_and_nut_to_fixture,bolt_to_tray --seeds 100-111 --workers 3`
(RC_ENGINE = f864e36 engine, RC_WEIGHTS_DIR = det_real_v2). JSON: `$RC_STORE/runs/fastener/cam_fix2_{100-111,112-123}.json`.
