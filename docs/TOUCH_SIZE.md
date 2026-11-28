# Size check by touch: reading -> size table, false rejects / accepts, touch_v2

After a grasp the teacher reads the pad gap and puts the part back if it is the wrong size (`Teacher.touch_mismatch`,
`TOUCH_GAP`; sim gripper only, the real gripper only logs: #17's ~0.05 lower reading never reaches a reject).
This page measures what the reading really says, on the engine with the TRUE kit between the pads.

## How it was measured

`tools/teacher_touch_sweep.py` runs the sim teacher and logs, at every touch decision, the part actually between the
pads (pad contacts), its true kit and pose, the grasp kind, the soft-close target and the decision. Engine 60b22ac,
packs fastener_tasks_v3 + v4 + coverage_v1 (173 tasks), seed 0, source modes:

- `truth`, `noisy2` (noisy truth x2),
- `swap`: the goal part's label swapped with the nearest-size same-shape part (a decoy-adjacent size misread, G2's P3),
- `flat`: on-edge nuts reported flat (the camera pose misread behind the hunt-set skips c_tray_oe_n30, v4_07).

The camera path uses the same log through `tools/eval_teacher_submission.run_one` on Modal (judged pins, det_real_v3).

## Reading -> size (true kit between the pads, sim, mm)

"soft" = the small-part soft close (#43): the pads stop at the commanded gap, so the reading is the target set by the
LABEL's width, whatever is held. Rows with a soft close for a big kit are wrong-part grasps under a small label.

| true kit | grasp | close | pose | n | gap median mm | min | max |
|---|---|---|---|---|---|---|---|
| bolt_m16x50 | coaxial | full | standing | 20 | 2.8 | 2.8 | 2.8 |
| bolt_m16x50 | head | full | lying | 89 | 14.3 | 13.0 | 14.3 |
| bolt_m16x50 | shank | full | lying | 10 | 2.8 | 2.8 | 2.8 |
| bolt_m16x50 | shank | full | tilted | 47 | 2.8 | 2.8 | 2.8 |
| bolt_m16x50 | shank | soft | standing | 16 | 22.5 | 22.5 | 22.5 |
| bolt_m24x70 | coaxial | full | standing | 12 | 13.8 | 13.8 | 13.8 |
| bolt_m24x70 | head | full | lying | 93 | 31.5 | 31.3 | 31.5 |
| bolt_m24x70 | head | full | tilted | 2 | 31.3 | 31.3 | 31.3 |
| bolt_m24x70 | shank | full | lying | 16 | 13.8 | 13.8 | 13.8 |
| bolt_m24x70 | shank | full | tilted | 36 | 13.8 | 13.8 | 13.8 |
| bolt_m30x100 | coaxial | full | standing | 14 | 20.2 | 20.2 | 20.2 |
| bolt_m30x100 | head | full | lying | 8 | 43.6 | 20.2 | 43.6 |
| bolt_m30x100 | shank | full | lying | 99 | 20.2 | 20.2 | 20.3 |
| bolt_m30x100 | shank | full | tilted | 27 | 20.2 | 20.1 | 20.2 |
| nut_m12 | - | soft | flat | 20 | 12.4 | 12.4 | 12.4 |
| nut_m12 | - | soft | on_edge | 12 | 12.3 | 12.2 | 12.3 |
| nut_m16 | - | full | flat | 22 | 8.7 | 8.7 | 8.7 |
| nut_m16 | - | full | on_edge | 4 | 5.4 | 5.3 | 5.5 |
| nut_m20 | - | full | flat | 32 | 17.9 | 17.9 | 17.9 |
| nut_m20 | - | full | on_edge | 9 | 18.8 | 5.9 | 18.8 |
| nut_m20 | - | soft | flat | 2 | 17.9 | 17.9 | 17.9 |
| nut_m24 | - | full | flat | 69 | 25.4 | 25.3 | 25.5 |
| nut_m24 | - | full | on_edge | 17 | 28.2 | 10.7 | 28.9 |
| nut_m30 | - | full | flat | 81 | 36.2 | 36.2 | 37.3 |
| nut_m30 | - | full | on_edge | 10 | 43.9 | 15.6 | 44.9 |
| nut_m36 | - | full | flat | 78 | 46.0 | 14.6 | 46.5 |
| nut_m36 | - | full | on_edge | 18 | 58.4 | 53.8 | 58.4 |
| washer_m12 | - | full | flat | 2 | 4.9 | 4.9 | 4.9 |
| washer_m12 | - | soft | flat | 20 | 16.5 | 16.5 | 16.5 |
| washer_m16 | - | full | flat | 4 | 14.1 | 13.8 | 14.4 |
| washer_m16 | - | soft | flat | 47 | 22.5 | 22.5 | 22.5 |
| washer_m20 | - | full | flat | 2 | 22.5 | 22.5 | 22.5 |
| washer_m20 | - | soft | flat | 85 | 29.6 | 21.9 | 29.6 |
| washer_m33 | - | full | flat | 138 | 49.7 | 6.9 | 50.0 |
| washer_m33 | - | soft | flat | 24 | 30.0 | 29.8 | 30.0 |

Where neighbouring sizes overlap:

- **Bolts:** M16 head 14.3 ~ M24 shank 13.8 (already guarded: "head-or-shank ambiguous: re-grasp"). Everything else
  is >= 6 mm apart and repeatable to 0.2 mm.
- **Nuts, flat:** 8.7 / 17.9 / 25.4 / 36.2 / 46.0 (M12 soft 12.4): >= 7 mm apart, repeatable to 0.2 mm (M30 up to 37.3).
- **Nuts on edge / tilted in the hand:** read across the thickness or the corners: M16 5.4, M20 5.9, M24 10.7,
  M30 15.6 (thickness), M30 43.9-44.9, M24 28.2-28.9, M36 53.8-58.4 (face/corners). These land BETWEEN the flat
  readings (>= 1.1 mm off any of them), e.g. M30 on edge 15.6 looks like an M20 (17.9), M30 tilted 44.9 like an M36.
- **Washers, soft close:** the right part reads target +0.24..+0.58 mm (true state; camera re-grasps of the M20 up to
  +0.93). A BIGGER washer reads the target too: M20 under the M16 target +1.32..+1.44, M33 under the M20 target
  +0.80..+1.00 (overlaps the right part on camera). A bolt shank held as an M16 washer reads like the washer (+0.5).
- **Washers, full close:** M33 caught across its ring band read 6.9 ("M12").

## What goes wrong (sub5-build code, touch_v2 off)

| set | right-part reads | effective false rejects | wrong-part reads | false accepts | 'goal skipped' |
|---|---|---|---|---|---|
| swap + flat (346 eps) | 504 | 10 | 70 | 40 | 11 |
| truth + noisy2 (346 eps) | 590 | 9 | 7 | 6 | 9 |
| camera, 134 paired cells (seed 2200 + P3 repros) | see A/B | | | | 16 |

- 9/10 false rejects: a nut held on edge or tilted -> "touch reads nut_m20 (15.6 mm), not nut_m30: put back" -> no
  other candidate -> goal skipped -> 0. The tenth: the M33 washer caught across its band.
- False accepts: the soft-close bigger washer (v4_10 swap: "decoy washer_m20 in tray" = rep 0; v4_26, c_onb_* decoy),
  plus a bolt shank held as a washer (shape confusion, out of reach of a gap check).

## touch_v2 (flag, default off; recommend ON)

1. **Re-grasp before ruling out (nuts, washers read under the wanted size).** A first disagreeing read that is more
   than `touch_exact` (1.0 mm) from every other kit's own reading (i.e. between kits: an on-edge / tilted hold) puts
   the part back, pushes a nut at on-edge height along the pad axis (tips an on-edge nut, passes over a flat one;
   `push_over_nut` uses the pad axis as the nut axis), or re-looks a washer, and grasps again. Only a second
   disagreeing read rules it out. A read within 1 mm of another kit (a flat decoy reads its own value to ~0.2 mm)
   is rejected at once, as before.
2. **Soft close, bigger part:** after the table check, a soft-close reading more than `touch_soft_big` (1.1 mm) above
   the target means the next bigger kit of that shape (catches the M20 decoy for the M16 washer).
3. **Never skip the only goal:** a reject with no other candidate on a one-goal task keeps the part (skipping scores 0
   whatever it is). Multi-goal tasks keep the old behaviour (a decoy in a seat zeroes the whole rep).

Overlap: PR #128 `touch_onedge` (Alex's agent) handles rule 1 for nuts with calibrated on-edge bands. Use one of the
two; touch_v2's check runs first if both are on.

## Results (touch_v2 on vs off)

**True state, local engine (sim teacher, sub5-build code, paired task+seed+mode):**

| set | mean off -> on | zeros | decoy in a seat | eff. false rejects | false accepts | goal skipped |
|---|---|---|---|---|---|---|
| swap (decoy-adjacent label swaps), 173 | 79.1 -> 81.5 | 19 -> 14 | 1 -> 0 | (swap+flat) 10 -> 0 | (swap+flat) 40 -> 8 | 11 -> 0 |
| flat (on-edge nut reported flat), 173 | 82.3 -> 86.2 | 6 -> 1 | 0 -> 0 | | | |
| truth, 173 | 90.5 -> 90.5 | 1 -> 1 | 0 -> 0 | (truth+noisy2) 9 -> 1 | 6 -> 6 | 9 -> 2 |
| noisy2, 173 | 74.0 -> 75.5 | 9 -> 6 | 0 -> 0 | | | |

No episode got worse by more than 20 points in any true-state mode. The 8 false accepts left in swap+flat are a
bolt shank held when a washer was wanted (a shape confusion that a gap check cannot see).

**Camera path, Modal** (judged pins, det_real_v3, engine 60b22ac, `eval_teacher_submission.run_one`, paired
same-code base vs `touch_v2=1`; eval profile except public; held-out seeds 2200-2202 + G2's P3 repro seeds):

| slice | n | off | on | delta [90% CI] | zeros | goal skipped | stops |
|---|---|---|---|---|---|---|---|
| ALL | 215 | 69.6 | 75.4 | **+5.8 [+2.9, +8.7]** | 38 -> 25 | 19 -> 1 | 0 -> 0 |
| held-out (non-public) | 170 | 67.7 | 74.6 | +6.9 [+3.5, +10.3] | 34 -> 21 | 15 -> 0 | 0 -> 0 |
| decoy / size / sort | 89 | 62.7 | 64.0 | +1.4 [-1.4, +4.1] | 18 -> 15 | 5 -> 0 | 0 -> 0 |
| G2 P3 decoy-swap repros | 9 | 29.3 | 30.4 | +1.1 | 4 -> 4 | 3 -> 0 | 0 -> 0 |
| public (bolt_to_tray, b&n x 12 seeds) | 36 | 88.3 | 90.0 | +1.7 [-1.4, +4.9] | 0 -> 0 | 1 -> 1 | 0 -> 0 |

20 better / 6 worse by > 5 pts. The gains are the on-edge nut cells (c_tray_oe_n12..n36, v4_06, v4_07: 0 -> 85-98)
and decoy-adjacent repros (s1_086 s3 0 -> 92, s1_113 s2201 0 -> 80). Losses: s1_123_dense s0 (the re-grasp push
moved an on-edge M20 out of reach: 85 -> 2), c_tray_oe_n16 s2202 (kept a near-empty read on a one-goal task, 96 -> 1),
s1_014 s2200 (no touch difference: trajectory noise). Touch reads with the true kit: false rejects 23 -> 6 of ~310
right-part reads. The first camera batch used touch_soft_big 0.7 mm, which rejected a right M20 washer re-grasp
(+0.73 mm, v4_11 s2201); that pair is excluded and the default is 1.1 mm.

**Recommendation:** `touch_v2=True` in the next sub-N build (it composes with #128 `touch_onedge`: pick one; touch_v2
was measured without #128). Real gripper: unchanged (every touch_v2 path needs a sim-platform reject first).

Reproduce: `python tools/teacher_touch_sweep.py --packs ... --modes swap,flat --cfg '{"touch_v2": true}'`.

**Confirmation on build-sub6 + touch_v2 (this branch), packed GPU eval** (`tools/modal_eval_packed.py` from #124
@4d183e3, `--eval-fast --deterministic`, one GPU type L40S/EGL for both arms, det_real_v3, engine 60b22ac; 60 cells:
G2 decoy-adjacent + P3 repros, on-edge / big nuts, small parts, decoy/size/sort, public; seeds 3000-3002 public
profile + 3003 eval profile = 25% eval-like; 248 pairs, 190 of them byte-identical trajectories, i.e. touch_v2 never
fired):

| slice | n | off | on | delta [90% CI] | zeros | goal skipped | stops / errors |
|---|---|---|---|---|---|---|---|
| ALL | 248 | 71.4 | 75.2 | **+3.8 [+1.5, +6.1]** | 50 -> 38 | 18 -> 2 | 0 / 0 both |
| public profile | 186 | 73.3 | 76.8 | +3.6 [+1.0, +6.1] | 36 -> 26 | 13 -> 1 | 0 |
| eval profile | 62 | 65.8 | 70.2 | +4.4 [-0.6, +9.4] | 14 -> 12 | 5 -> 1 | 0 |
| on-edge / big nuts | 64 | 49.9 | 64.2 | +14.3 [+6.3, +22.3] | 21 -> 10 | 10 -> 0 | 0 |
| decoy-adjacent / P3 (stress) | 76 | 71.1 | 71.3 | +0.2 [-2.3, +2.7] | 15 -> 14 | 8 -> 1 | 0 |
| decoy / size / sort | 36 | 52.7 | 52.6 | -0.1 [-0.4, +0.1] | 11 -> 11 | 0 | 0 |
| small parts | 64 | 101.0 | 101.0 | 0.0 | 3 -> 3 | 0 | 0 |
| public tasks | 8 | 93.5 | 94.3 | +0.7 | 0 -> 0 | 0 -> 1 | 0 |

14 better / 3 worse by > 5 pts (c_tray_oe_n36 s3000 97 -> 0, s1_104 eval s3003 76 -> 0, c_sort_oe_nuts s3002 73 -> 10).
