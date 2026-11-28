# G1: skill coverage on hidden-like goal types (truth + camera, a4979fc)

Owner: Tejas (@tng4480), written by Tejas's Claude (generalise), 28 Nov. Branch `teacher-generalise` (stacked on #53
precision, #43 small parts, #61 stand-ins v4).

## Method

`tools/gen_coverage.py` writes `configs/fastener_coverage_v1`: one engine task per cell of goal type x start pose x
part size, built with the v4 stand-in machinery (public kit + public task schema only; every task engine-checked).
Ids are `c_<goal>_<pose>_<size>[_decoy]`: goals tray, stand (bolt on its head in the tray), bore, hex, over (washer
over a hole), thru (bolt through a washer), onb (washer on a standing bolt), sort (three bolts / three nuts), ord3
(ordered bolt + nut + washer); poses ly/st/le/oe (lying, standing, leaning, on edge). Nut-on-bolt is not in the
public schema. Three leaning bolts for sort are infeasible (dropped). 82 cells.

    python tools/eval_teacher_submission.py --state truth --pack configs/fastener_coverage_v1 --tasks all --seeds 0-7 --profile wide
    modal run tools/modal_eval.py --state perception --pack configs/fastener_coverage_v1 --tasks all --seeds 0-2 --profile wide
    python tools/coverage_matrix.py RUN.json --before OLD.json

Truth: 8 seeds per cell (656 episodes). Camera (det_real_v3 + #36): 3 seeds per cell (246), to keep Modal spend down.
`--profile wide` is our wider scene profile (fixture +-6 cm / +-20 deg, clutter).

## Truth, 656 episodes

| build | success | mean pts | steps/success | stops |
|---|---|---|---|---|
| precision base before the governor (01e0751 + #43 + v4) | 509 (77.6%) | 74.3 | 288 | 24 |
| + governor (#42) | 542 (82.6%) | 79.5 | 279 | 3 |
| #53 rebuilt (its own M30 release fix, raised here first) + #43 + v4 | 617 (94.1%) | 88.7 | 276 | 1 |
| **teacher-generalise** | **621 (94.7%)** | **89.6** | **272** | **1** |

Cell matrix, first build -> teacher-generalise (`S` = protective stops, `!` = under 90%):

| goal | size | lying | standing | leaning | on_edge | mixed |
|---|---|---|---|---|---|---|
| bore | b16 | 6/8 → 8/8 | 8/8 → 8/8 | 8/8 → 8/8 | - | - |
| bore | b24 | 8/8 → 8/8 | 8/8 → 8/8 | 8/8 → 8/8 | - | - |
| bore | b30 | 0/8 → 8/8 | 0/8 S1 → 6/8 S1 ! | 0/8 S1 → 8/8 | - | - |
| bore+decoy | b16 | 6/8 → 8/8 | - | - | - | - |
| bore+decoy | b24 | 8/8 → 8/8 | - | - | - | - |
| bore+decoy | b30 | 0/8 → 8/8 | - | - | - | - |
| hex | n24 | 8/8 → 8/8 | - | - | 8/8 → 8/8 | - |
| hex | n30 | 8/8 → 8/8 | - | - | 8/8 → 8/8 | - |
| hex | n36 | 8/8 → 8/8 | - | - | 8/8 → 8/8 | - |
| hex+decoy | n24 | - | - | - | 8/8 → 8/8 | - |
| hex+decoy | n30 | - | - | - | 8/8 → 8/8 | - |
| hex+decoy | n36 | - | - | - | 8/8 → 8/8 | - |
| on_bolt | w16b16 | - | 1/8 → 3/8 ! | - | - | - |
| on_bolt | w20b16 | - | 7/8 → 7/8 ! | - | - | - |
| on_bolt | w33b30 | - | 8/8 → 8/8 | - | - | - |
| on_bolt+decoy | w16b16 | - | 3/8 S1 → 5/8 ! | - | - | - |
| on_bolt+decoy | w20b16 | - | 8/8 → 8/8 | - | - | - |
| on_bolt+decoy | w33b30 | - | 8/8 → 8/8 | - | - | - |
| ordered3 | set0 | - | - | - | - | 8/8 → 8/8 |
| ordered3 | set1 | - | - | - | - | 2/8 → 4/8 ! |
| ordered3 | set2 | - | - | - | - | 0/8 → 7/8 ! |
| ordered3 | set3 | - | - | - | - | 6/8 → 7/8 ! |
| sort | bolts | 0/8 → 8/8 | 0/8 → 7/8 ! | - | - | - |
| sort | nuts | 8/8 → 8/8 | - | - | 7/8 → 8/8 | - |
| through | b16w20 | 8/8 → 7/8 ! | 8/8 → 6/8 ! | 4/8 S1 → 6/8 ! | - | - |
| through | b24w33 | 7/8 S1 → 7/8 ! | 8/8 → 8/8 | 6/8 → 8/8 | - | - |
| through | b30w33 | 0/8 → 8/8 | 0/8 S2 → 7/8 ! | 0/8 S1 → 7/8 ! | - | - |
| tray | b16 | 8/8 → 8/8 | 8/8 → 8/8 | 2/8 S6 → 8/8 | - | - |
| tray | b24 | 8/8 → 8/8 | 8/8 → 8/8 | 7/8 → 8/8 | - | - |
| tray | b30 | 8/8 → 8/8 | 8/8 → 8/8 | 7/8 → 8/8 | - | - |
| tray | n12 | 8/8 → 8/8 | - | - | 7/8 → 7/8 ! | - |
| tray | n16 | 8/8 → 8/8 | - | - | 7/8 → 7/8 ! | - |
| tray | n20 | 8/8 → 8/8 | - | - | 8/8 → 8/8 | - |
| tray | n24 | 8/8 → 8/8 | - | - | 8/8 → 8/8 | - |
| tray | n30 | 8/8 → 8/8 | - | - | 8/8 → 8/8 | - |
| tray | n36 | 8/8 → 8/8 | - | - | 8/8 → 8/8 | - |
| tray | w12 | 8/8 → 8/8 | - | - | - | - |
| tray | w16 | 8/8 → 8/8 | - | - | - | - |
| tray | w20 | 6/8 → 6/8 ! | - | - | - | - |
| tray | w33 | 8/8 → 8/8 | - | - | - | - |
| tray_standing | b16 | 3/8 S3 → 8/8 | 8/8 → 8/8 | 2/8 S6 → 8/8 | - | - |
| tray_standing | b24 | 7/8 S1 → 8/8 | 8/8 → 8/8 | 7/8 → 7/8 ! | - | - |
| tray_standing | b30 | 6/8 → 8/8 | 8/8 → 8/8 | 7/8 → 8/8 | - | - |
| washer_over | w20h16 | 2/8 → 4/8 ! | - | - | - | - |
| washer_over | w33h16 | 8/8 → 8/8 | - | - | - | - |
| washer_over | w33h24 | 8/8 → 8/8 | - | - | - | - |
| washer_over | w33h30 | 8/8 → 8/8 | - | - | - | - |

Total 621/656 (94.7%), protective stops 1; cells under 90%: 19/82
Before: 509/656 (77.6%)

- weak bore standing b30: 6/8, failing seeds [1, 5]
- weak on_bolt standing w16b16: 3/8, failing seeds [3, 7, 1, 4, 6]
- weak on_bolt standing w20b16: 7/8, failing seeds [5]
- weak on_bolt+decoy standing w16b16: 5/8, failing seeds [1, 6, 5]
- weak ordered3 mixed set1: 4/8, failing seeds [1, 6, 2, 5]
- weak ordered3 mixed set2: 7/8, failing seeds [3]
- weak ordered3 mixed set3: 7/8, failing seeds [6]
- weak sort standing bolts: 7/8, failing seeds [6]
- weak through lying b16w20: 7/8, failing seeds [0]
- weak through standing b16w20: 6/8, failing seeds [7, 1]
- weak through leaning b16w20: 6/8, failing seeds [4, 6]
- weak through lying b24w33: 7/8, failing seeds [4]
- weak through standing b30w33: 7/8, failing seeds [1]
- weak through leaning b30w33: 7/8, failing seeds [6]
- weak tray on_edge n12: 7/8, failing seeds [0]
- weak tray on_edge n16: 7/8, failing seeds [7]
- weak tray lying w20: 6/8, failing seeds [1, 3]
- weak tray_standing leaning b24: 7/8, failing seeds [6]
- weak washer_over lying w20h16: 4/8, failing seeds [3, 4, 0, 6]

## Camera path (det_real_v3 + #36, 3 seeds per cell)

Base (precision + governor + #36, before these teacher changes): **134/245 (54.7%)**, 1 stop. Same code on truth:
82.6%. Weakest on camera: bolt through a washer 1/27, ordered 3-goal 0/12, sort bolts 0/6, on-edge nuts to the tray
0/9, standing M16 into its bore 0/3, M30 into its bore 0/9.

teacher-generalise (+#36): **148/244 (60.7%), 0 stops**. On the 243 paired (task, seed) episodes: 133 -> 148
successes, 53.2 -> 57.3 mean points, 1 -> 0 stops. By family: bolt through a washer 1 -> 11/27, washer over a hole
6 -> 9/12, bore 17 -> 21/35, standing in the tray 22 -> 23/27, tray 57 -> 57/73, ordered-3 0 -> 1/12, sort 2 -> 2/12,
washer on a bolt 9 -> 8/18, **hex pocket 19 -> 16/27** (not touched by these changes beyond the z cap; 3 seeds per
cell, so possibly noise; to re-check).

Cell matrix, camera base -> teacher-generalise (`!` = under 67%):

| goal | size | lying | standing | leaning | on_edge | mixed |
|---|---|---|---|---|---|---|
| bore | b16 | 3/3 → 2/3 ! | 0/3 → 2/3 ! | 2/3 → 1/3 ! | - | - |
| bore | b24 | 3/3 → 3/3 | 3/3 → 3/3 | 2/3 → 3/3 | - | - |
| bore | b30 | 0/3 → 2/3 ! | 0/2 → 0/3 ! | 0/3 → 0/3 ! | - | - |
| bore+decoy | b16 | 1/3 → 2/3 ! | - | - | - | - |
| bore+decoy | b24 | 3/3 → 3/3 | - | - | - | - |
| bore+decoy | b30 | 0/3 → 0/3 ! | - | - | - | - |
| hex | n24 | 3/3 → 3/3 | - | - | 2/3 → 2/3 ! | - |
| hex | n30 | 3/3 → 3/3 | - | - | 1/3 → 0/3 ! | - |
| hex | n36 | 2/3 → 1/3 ! | - | - | 3/3 → 3/3 | - |
| hex+decoy | n24 | - | - | - | 2/3 → 3/3 | - |
| hex+decoy | n30 | - | - | - | 1/3 → 1/3 ! | - |
| hex+decoy | n36 | - | - | - | 2/3 → 0/3 ! | - |
| on_bolt | w16b16 | - | 2/3 → 1/3 ! | - | - | - |
| on_bolt | w20b16 | - | 1/3 → 0/3 ! | - | - | - |
| on_bolt | w33b30 | - | 3/3 → 3/3 | - | - | - |
| on_bolt+decoy | w16b16 | - | 2/3 → 1/3 ! | - | - | - |
| on_bolt+decoy | w20b16 | - | 0/3 → 2/3 ! | - | - | - |
| on_bolt+decoy | w33b30 | - | 1/3 → 1/3 ! | - | - | - |
| ordered3 | set0 | - | - | - | - | 0/3 S1 → 1/3 ! |
| ordered3 | set1 | - | - | - | - | 0/3 → 0/3 ! |
| ordered3 | set2 | - | - | - | - | 0/3 → 0/3 ! |
| ordered3 | set3 | - | - | - | - | 0/3 → 0/3 ! |
| sort | bolts | 0/3 → 0/3 ! | 0/3 → 1/3 ! | - | - | - |
| sort | nuts | 2/3 → 1/3 ! | - | - | 0/3 → 0/3 ! | - |
| through | b16w20 | 0/3 → 1/3 ! | 0/3 → 1/3 ! | 1/3 → 0/3 ! | - | - |
| through | b24w33 | 0/3 → 2/3 ! | 0/3 → 0/3 ! | 0/3 → 2/3 ! | - | - |
| through | b30w33 | 0/3 → 1/3 ! | 0/3 → 2/3 ! | 0/3 → 2/3 ! | - | - |
| tray | b16 | 3/3 → 3/3 | 3/3 → 3/3 | 3/3 → 2/3 ! | - | - |
| tray | b24 | 3/3 → 3/3 | 3/3 → 3/3 | 2/3 → 3/3 | - | - |
| tray | b30 | 3/3 → 3/3 | 2/3 → 2/3 ! | 3/3 → 3/3 | - | - |
| tray | n12 | 2/3 → 2/3 ! | - | - | 0/3 → 0/3 ! | - |
| tray | n16 | 2/3 → 2/3 ! | - | - | 0/3 → 1/3 ! | - |
| tray | n20 | 2/3 → 2/3 ! | - | - | 3/3 → 2/3 ! | - |
| tray | n24 | 3/3 → 3/3 | - | - | 0/3 → 1/2 ! | - |
| tray | n30 | 3/3 → 3/3 | - | - | 3/3 → 1/3 ! | - |
| tray | n36 | 3/3 → 3/3 | - | - | 3/3 → 3/3 | - |
| tray | w12 | 2/3 → 3/3 | - | - | - | - |
| tray | w16 | 2/3 → 2/3 ! | - | - | - | - |
| tray | w20 | 2/3 → 1/2 ! | - | - | - | - |
| tray | w33 | 3/3 → 3/3 | - | - | - | - |
| tray_standing | b16 | 1/3 → 1/3 ! | 3/3 → 3/3 | 3/3 → 3/3 | - | - |
| tray_standing | b24 | 2/3 → 2/3 ! | 3/3 → 3/3 | 3/3 → 3/3 | - | - |
| tray_standing | b30 | 2/3 → 2/3 ! | 3/3 → 3/3 | 2/3 → 3/3 | - | - |
| washer_over | w20h16 | 0/3 → 3/3 | - | - | - | - |
| washer_over | w33h16 | 2/3 → 2/3 ! | - | - | - | - |
| washer_over | w33h24 | 1/3 → 1/3 ! | - | - | - | - |
| washer_over | w33h30 | 3/3 → 3/3 | - | - | - | - |

Total 148/244 (60.7%), protective stops 0; cells under 67%: 52/82
Before: 134/245 (54.7%)

- weak bore lying b16: 2/3, failing seeds [2]
- weak bore standing b16: 2/3, failing seeds [1]
- weak bore leaning b16: 1/3, failing seeds [0, 1]
- weak bore lying b30: 2/3, failing seeds [2]
- weak bore standing b30: 0/3, failing seeds [0, 1, 2]
- weak bore leaning b30: 0/3, failing seeds [0, 2, 1]
- weak bore+decoy lying b16: 2/3, failing seeds [0]
- weak bore+decoy lying b30: 0/3, failing seeds [0, 2, 1]
- weak hex on_edge n24: 2/3, failing seeds [0]
- weak hex on_edge n30: 0/3, failing seeds [1, 2, 0]
- weak hex lying n36: 1/3, failing seeds [2, 0]
- weak hex+decoy on_edge n30: 1/3, failing seeds [0, 2]
- weak hex+decoy on_edge n36: 0/3, failing seeds [0, 2, 1]
- weak on_bolt standing w16b16: 1/3, failing seeds [2, 0]
- weak on_bolt standing w20b16: 0/3, failing seeds [0, 2, 1]
- weak on_bolt+decoy standing w16b16: 1/3, failing seeds [1, 2]
- weak on_bolt+decoy standing w20b16: 2/3, failing seeds [1]
- weak on_bolt+decoy standing w33b30: 1/3, failing seeds [0, 1]
- weak ordered3 mixed set0: 1/3, failing seeds [0, 1]
- weak ordered3 mixed set1: 0/3, failing seeds [2, 0, 1]
- weak ordered3 mixed set2: 0/3, failing seeds [0, 2, 1]
- weak ordered3 mixed set3: 0/3, failing seeds [2, 0, 1]
- weak sort lying bolts: 0/3, failing seeds [0, 2, 1]
- weak sort standing bolts: 1/3, failing seeds [2, 1]
- weak sort lying nuts: 1/3, failing seeds [0, 1]
- weak sort on_edge nuts: 0/3, failing seeds [1, 0, 2]
- weak through lying b16w20: 1/3, failing seeds [2, 1]
- weak through standing b16w20: 1/3, failing seeds [2, 0]
- weak through leaning b16w20: 0/3, failing seeds [2, 0, 1]
- weak through lying b24w33: 2/3, failing seeds [1]
- weak through standing b24w33: 0/3, failing seeds [1, 2, 0]
- weak through leaning b24w33: 2/3, failing seeds [0]
- weak through lying b30w33: 1/3, failing seeds [1, 2]
- weak through standing b30w33: 2/3, failing seeds [1]
- weak through leaning b30w33: 2/3, failing seeds [1]
- weak tray leaning b16: 2/3, failing seeds [2]
- weak tray standing b30: 2/3, failing seeds [0]
- weak tray lying n12: 2/3, failing seeds [2]
- weak tray on_edge n12: 0/3, failing seeds [0, 2, 1]
- weak tray lying n16: 2/3, failing seeds [1]
- weak tray on_edge n16: 1/3, failing seeds [1, 0]
- weak tray lying n20: 2/3, failing seeds [0]
- weak tray on_edge n20: 2/3, failing seeds [1]
- weak tray on_edge n24: 1/2, failing seeds [2]
- weak tray on_edge n30: 1/3, failing seeds [0, 2]
- weak tray lying w16: 2/3, failing seeds [2]
- weak tray lying w20: 1/2, failing seeds [1]
- weak tray_standing lying b16: 1/3, failing seeds [1, 0]
- weak tray_standing lying b24: 2/3, failing seeds [1]
- weak tray_standing lying b30: 2/3, failing seeds [1]
- weak washer_over lying w33h16: 2/3, failing seeds [1]
- weak washer_over lying w33h24: 1/3, failing seeds [1, 0]

Public regression gate (camera, a4979fc, seeds 300-323, 48 eps):
- before (precision + #36, no governor): tray 23/24 (101.6), b&n 15/24 (51.1), 1 stop;
- teacher fixes on the earlier base + governor: tray 24/24 (107.1), b&n 18/24 (59.3), 0 stops;
- teacher-generalise (rebuilt on #53) + #36: tray 24/24 (107.1), b&n 20/24 (65.0), 0 stops.

## Teacher changes (this branch)

1. `align_part_xy`: the in-hand servo no longer winds the z command down into a surface (cap
   `align_z_press_max` = 3 mm). It pressed up to 30 mm and levered thin washers into the bore chamfer.
2. Washer over a hole is let go 10 mm above rest (`washer_over_drop`): a thin washer tilts in the pads on the way.
   M20 over bore_m16 2/8 -> 4/8, ordered set1 2/8 -> 4/8 (truth).
3. A side-held (leaning-start) bolt with no top-down tray pose goes into the tray standing on its head (lowest
   let-go that clears, wrist turned in place high above first) instead of lay-down + re-grasp (`tray_side_stand`).
   Leaning M16 to the tray / standing in the tray: 340-455 -> 190-298 steps, 16/16, 0 stops.
4. Bolt through a washer: when the washer's height estimate is stale (camera), the head rests on block top +
   washer thickness. On camera it was 0/27 (no IK -> lay-down loop); c_thru_ly_b24w33 s0 now succeeds in 368 steps.
5. The M30 shank-release fix (open past the head before backing off) was found here (M30 bore/through/sort 0/48 ->
   8/8 per cell) and is now carried by #53 in its own form.

## Still failing, by owner (repro seeds on the board, comment 7242507660)

- Alex (a) lay-down loop on camera (M30 and also M16): c_bore_ly_b30, c_sort_ly_bolts s0, c_ord3_mx_set0 s0.
- Alex (b) washer on a standing bolt: c_onb_st_w16b16 3/8 truth.
- Alex (c) `trust_own_placement` accepts a misplaced part against a fresh confident estimate (phantom rule):
  c_thru_st_b16w20 s1/s7, c_thru_ly_b30w33 s5, c_tray_ly_w20 s1/s3.
- Perception (Ian): on-edge nuts to the tray / hex on camera, standing M16 to its bore, M33 washer over a hole.
- Teacher, open: a soft-closed M20 washer dropped in the carry is not detected (the gap reads 29.5 mm held vs a 29 mm
  soft target); the M20-over-bore_m16 family needs sub-mm centring (37 mm OD over a 36 mm chamfered mouth).

Goal views: the teacher's planner uses only the instruction. The goal images reach only the legacy classical
vision. There is no fallback when the planner returns no goals; a goal-view diff would give one, plus a decoy veto
(perception/planner work).

Modal spend for G1: about $14 billed at the time of writing (billing lags about an hour), about $20 projected with
the camera run.
