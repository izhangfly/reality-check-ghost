# Integration matrix (issue #58)

## Yardstick v2: what selects sub4 (CONTEXT UPDATE 17:25)
- Suite: `configs/integration_suite_v2h.json`.
  - hl1 camera stand-ins (PR #55 pack @6542750), tasks with more than 2 goals dropped: 152 tasks, seed 2000, 1/4 on the eval-like profile (stratified by band).
  - Public `bolt_and_nut_to_fixture`: 32 reps, seeds 2000-2031. Public `bolt_to_tray`: 32 reps, seeds 2000-2031. Both 1/4 eval-like.
  - Engine 60b22ac, `--state perception` package path, official engine limits.
- Score: contest total = (tray + b&n + 6 x hl1)/8.
- **Same-container pairing:** for every job, all arms of a batch run concurrently in ONE container, one process per arm (`tools/intmatrix_modal2.py`).
- CIs: 90% bootstrap of the paired per-rep difference, components resampled independently.
- Compute guards (#53) scaled by 5 for every arm, because this harness's /act is about 5x slower than the judged one.
- `act` figures: the episode-mean /act ms. This harness does not record the per-call max.

## Headline (sub4 selection): SUB3 vs SUB3+#36 (det_v2) vs SUB4-BUILD. COMPLETE (216/216 paired jobs)

Common reps (every arm has them): 216/216 (hl1 152, b&n 32, tray 32).

| arm | contest total | hl1 | b&n | tray | success | stops (type: n) | step_limit | exceptions | d total vs SUB3 [90% CI] | d hl1 vs SUB3 | d b&n vs SUB3 | d total vs parent [90% CI] | d b&n vs parent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| X0_S3 | 47.2 | 36.1 | 53.7 | 107.4 | 114/216 | speed:tcp: 2 | 100 | 0 | - | - | - | - | - |
| X1_36v2 | 53.2 | 43.7 | 59.4 | 104.2 | 128/216 | 0 | 88 | 0 | +6.0 [+2.2, +9.8] | +7.6 [+2.9, +12.4] | +5.7 [-1.4, +13.1] | - | - |
| SUB4B | 52.4 | 42.5 | 62.9 | 100.8 | 127/216 | 0 | 89 | 0 | +5.2 [+0.6, +9.7] | +6.5 [+0.6, +12.2] | +9.1 [+2.9, +15.9] | - | - |

Profile split (mean pts over common reps): public / eval-like

- X0_S3: 55.3 (n=162) / 31.0 (n=54)
- X1_36v2: 62.6 (n=162) / 32.1 (n=54)
- SUB4B: 60.7 (n=162) / 34.8 (n=54)

Arms:
- X0_S3 = sub3-build 5e5b988 + det_real_v2 (the submitted sub3).
- X1_36v2 = X0 + #36@391d177, det_real_v2.
- SUB4B = sub4-build e2f3dfe + det_real_v3.

Note: in this harness b&n does NOT drop with #36 (+5.7 [-1.4, +13.1] with det_v2; SUB4B +9.1 [+2.9, +15.9]). Ian's n=32 run measured 77.1 -> 67.9 (different harness/seeds). Tray dips with SUB4B (-6.6 pts at n=32).

## Sub5 selection: arms on sub4-final 938d9cb (configs/integration_arms_v3.json, suite integration_suite_v3s.json, fresh seeds)
- A_S4F: sub4-final 938d9cb (kestrel-loop@20393de), det_real_v3.
- B_probe: A + `bore_probe=true,pocket_probe=true` (cfg).
- C_g2: B + eval-g2 @64e79c6. G1 round 2 flags on: `washer_recentre_tol=0.003`, `tray_spread`, `vertical_reapproach`. Merged by hand, see findings.
- D_45: C + #45 @2d01b76.

## Earlier sub4-chain arms (one same-container call only, n=1)
- Arms: X1_36v3, X2_62on, X3_45, X4_57 (configs/integration_arms_v2.json).
- They ran in the stopped v2a batch, so there is no usable n yet.

## Suite v1: superseded
- What: `configs/integration_suite_v1.json`, v3 + v4 + public, seeds 2000-2007, arms in configs/integration_arms_v1.json.
- Not run to completion:
  - jellyfishbound had no free GPU/containers;
  - the 17:25 validity audit replaced v3/v4 with hl1 and made same-container pairing binding.
- What remains of it: the v1 arms (BASE, P43, P17, P36v3, P45, P53, SUB3B, S4_*), with merge records in $IM_ROOT/arms/*.json.

## Integration findings (merges)

- **#43 vs main ce1f7b5 (#42 governor): textual conflict** in `rc/oracle/fastener_teacher.py` (+ vendored copy): TeacherConfig fields, the per-step governor vs the soft close, the release back-off vs the `_soft_close` reset. The hunks are independent; a union merge (ours then theirs) gives exactly Tejas's merge 4003f30 (same tree). Arm P43 uses it.
- **#17 vs #43: semantic conflict** in `Teacher.grasped`: #43 adds the `small_grasp_min_gap` gap rule, while #17 rewrites the check around gripper readings (`expected_reading`). It can't be merged mechanically. Tejas resolved it in `origin/sub3-build` 5e5b988 by keeping #17's version (the M12 "tiny" case counts as held). #43's soft close stays, but its gap rule in `grasped` is gone. SUB3B uses his resolution.
- **#64 watchdog vs sub3-build: textual conflict** (TeacherConfig fields; the `actions()` preamble: #17's `want_kit` vs the watchdog's `_PlausibleParts` wrap). The hunks are independent. I union-merged them locally for arm S4_64wd only; nothing was pushed.
- **#70 stale-track vs sub3-build (#17): semantic conflict, not run.** Both add a size-identity re-target under the same name, `Teacher.alias`:
  - #17 touch-size: `do_goal(goal, want)`, `want_kit`, `touch_kit`;
  - #70 `kit_check`: an alias re-target at the head of `do_goal`.

  On top of that, both add a `Hint` member (`SIZE` vs `TRACK_RESET`) and a line in `_observe` (`_apply_fix_corr` vs `_drop_seat_phantoms`). The owners need to pick one size-identity mechanism, or rename one of them, before #70 can stack on SUB3/SUB4.
- **#59** (perception flag `CORRECT_LYING_BOLT_ALONG`, a module constant, default off) and **#60** (eval tools and notes only) were not run. Merged as they are, they are no-ops.
- **#53 moved** from 99a305c to a6a97fd after `origin/sub3-candidate` was cut. So the early candidate (arm SUB3 = sub3-candidate 66b44a6) carries the older #53 and no #17. SUB3B = `origin/sub3-build` is the candidate as specified (main + #43 + #53 + #17).

## Harness notes

- **No nudge.** Engine 60b22ac has no nudge option (the `goal_image` import fails, so `TabletopCell.reset` never passes options), so every rep is un-nudged.
  - Side finding: on f864e36/a4979fc, `reset(nudge=True)` sends `{"nudge": True}` without a profile, and the engine then plays **public**. A nudged `--profile wide` rep there silently ran public. `eval_teacher_submission.py` on hidden-standins-v4 defaults to `--nudge on`.
  - This suite sets `env.profile` with no options, and every row records `profile_played`.
- **Compute guards.** #53 adds per-episode act() wall-time guards (lean 35 s, hold 50 s). This harness runs 12 episode processes per GPU and is about 5x slower per /act than the judged runner (leaderboard p50 3 ms), so the guards would fire here and not when judged. Every arm therefore runs with `RC_TEACHER_LEAN_S=175` and `RC_TEACHER_HOLD_S=250`, a no-op for arms without the guards. #53's `orient_part` bounds (0.6 s / 2 s) can't be scaled by the environment, so they bind a little earlier here than when judged.
- **GPU type.** It comes from a fallback list (L40S, A10G, L4, A100) because L40S capacity was short; each row records its device. Arm BASE_AA is an A/A repeat of BASE that measures the pairing noise floor.

- **eval-g2 (64e79c6) vs sub4-final 938d9cb: 2 conflicts in fastener_teacher.py, resolved by hand locally.**
  - (1) `pick` hover: #17's `grip_selftest` branch vs G1's `vertical_reapproach` rise after `go_high`. Kept both: the selftest/go_high branch, then the rise.
  - (2) Before `do_goal`: G1's new helpers (`_washer_off_centre`, `goal_supported`) plus its `skip_unsupported_goals` preamble vs #17's `do_goal(goal, want, depth)` signature and want/alias head. Kept #17's signature, G1's skip block first, then #17's want logic.
  - Compiles; tests/test_teacher_submission.py passes (4 passed, 3 skipped).
  - **The owners should redo this resolution on the real sub5-build.**
- **#45 @2d01b76 vs sub4-final: planner conflict**. #45's `_ASIDE`/`_SEATREF` regex block is missing in HEAD, but #45's auto-merged code uses it, so I took #45's block. tools/test_planner_paraphrase.py: 61/61.


## Sub5 selection results, PARTIAL at 18:42 UTC (suite v3s: fresh seeds; judged-image pins #102 for runs4/runs5; CPU with 5x guards)

### Headline: SUB4-FINAL (938d9cb) vs SUB5-BUILD (1168f24), with A + #101 alone (F_A101), same container
Common reps (every arm has them): 152/200 (hl1 123, b&n 13, tray 16).

| arm | contest total | hl1 | b&n | tray | success | stops (type: n) | step_limit | exceptions | d total vs base [90% CI] | d hl1 vs base | d b&n vs base | d total vs parent [90% CI] | d b&n vs parent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_S4F | 72.3 | 67.1 | 68.0 | 107.9 | 120/152 | 0 | 32 | 0 | - | - | - | - | - |
| SUB5B | 70.2 | 63.3 | 73.6 | 107.9 | 115/152 | 0 | 37 | 0 | -2.1 [-4.4, +0.1] | -3.8 [-6.5, -1.4] | +5.7 [-0.5, +16.7] | - | - |
| F_A101 | 72.4 | 67.2 | 68.0 | 107.9 | 120/152 | 0 | 32 | 0 | +0.1 [+0.0, +0.2] | +0.1 [+0.0, +0.3] | +0.0 [+0.0, +0.0] | - | - |

Profile split (mean pts over common reps): public / eval-like

- A_S4F: 75.5 (n=110) / 61.0 (n=42)
- SUB5B: 73.6 (n=110) / 56.6 (n=42)
- F_A101: 75.6 (n=110) / 61.0 (n=42)

HLS-lite (PR #89 cell masses T1 .10 / S1 .25 / W1 .10 / M2 .28 / O2 .12 / K2 .15 on hl1 rows; no phrasing exclusions) and projected total = (tray + b&n + 6 x HLS-lite)/8:

| arm | HLS-lite | projected total | d HLS-lite vs base [90% CI] | d HLS-lite vs parent [90% CI] |
|---|---|---|---|---|
| A_S4F | 63.3 | 69.5 | - | - |
| SUB5B | 60.0 | 67.7 | -3.3 [-5.9, -1.2] | - |
| F_A101 | 63.4 | 69.5 | +0.1 [+0.0, +0.2] | - |

### SUB5-BUILD vs SUB5-BUILD + #105 (RC_ONEDGE_FIX=1), same container
Common reps (every arm has them): 188/200 (hl1 147, b&n 25, tray 16).

| arm | contest total | hl1 | b&n | tray | success | stops (type: n) | step_limit | exceptions | d total vs base [90% CI] | d hl1 vs base | d b&n vs base | d total vs parent [90% CI] | d b&n vs parent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SUB5B | 62.9 | 54.2 | 69.9 | 107.9 | 127/188 | 0 | 61 | 0 | - | - | - | - | - |
| SUB5_105 | 63.9 | 55.5 | 69.9 | 107.9 | 130/188 | 0 | 58 | 0 | +1.0 [+0.1, +2.1] | +1.3 [+0.2, +2.7] | +0.1 [-0.2, +0.3] | - | - |

Profile split (mean pts over common reps): public / eval-like

- SUB5B: 63.5 (n=143) / 52.6 (n=45)
- SUB5_105: 64.8 (n=143) / 52.6 (n=45)

HLS-lite (PR #89 cell masses T1 .10 / S1 .25 / W1 .10 / M2 .28 / O2 .12 / K2 .15 on hl1 rows; no phrasing exclusions) and projected total = (tray + b&n + 6 x HLS-lite)/8:

| arm | HLS-lite | projected total | d HLS-lite vs base [90% CI] | d HLS-lite vs parent [90% CI] |
|---|---|---|---|---|
| SUB5B | 49.4 | 59.3 | - | - |
| SUB5_105 | 51.3 | 60.7 | +1.8 [+0.1, +4.0] | - |

### Legacy-pin batch (stopped early, superseded): A vs B probes vs C eval-g2 (hand merge) vs D +#45
Common reps (every arm has them): 53/200 (hl1 43, b&n 2, tray 8).

| arm | contest total | hl1 | b&n | tray | success | stops (type: n) | step_limit | exceptions | d total vs base [90% CI] | d hl1 vs base | d b&n vs base | d total vs parent [90% CI] | d b&n vs parent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_S4F | 80.5 | 75.7 | 80.2 | 109.8 | 47/53 | 0 | 6 | 0 | - | - | - | - | - |
| B_probe | 81.1 | 76.7 | 78.7 | 109.8 | 47/53 | 0 | 6 | 0 | +0.5 [-0.4, +1.5] | +1.0 [-0.3, +2.2] | -1.5 [-2.3, -0.7] | - | - |
| C_g2 | 77.2 | 71.3 | 79.8 | 109.8 | 44/53 | 0 | 9 | 0 | -3.3 [-7.5, +0.4] | -4.4 [-9.9, +0.5] | -0.4 [-1.2, +0.4] | B_probe: -3.9 [-7.9, -0.4] | +1.1 [+1.1, +1.1] |
| D_45 | 77.2 | 71.3 | 79.8 | 109.8 | 44/53 | 0 | 9 | 0 | -3.3 [-7.5, +0.4] | -4.4 [-9.9, +0.5] | -0.4 [-1.2, +0.4] | C_g2: +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |

Profile split (mean pts over common reps): public / eval-like

- A_S4F: 84.4 (n=36) / 74.0 (n=17)
- B_probe: 85.0 (n=36) / 74.9 (n=17)
- C_g2: 79.1 (n=36) / 74.1 (n=17)
- D_45: 79.1 (n=36) / 74.1 (n=17)

HLS-lite (PR #89 cell masses T1 .10 / S1 .25 / W1 .10 / M2 .28 / O2 .12 / K2 .15 on hl1 rows; no phrasing exclusions) and projected total = (tray + b&n + 6 x HLS-lite)/8:

| arm | HLS-lite | projected total | d HLS-lite vs base [90% CI] | d HLS-lite vs parent [90% CI] |
|---|---|---|---|---|
| A_S4F | 73.7 | 79.0 | - | - |
| B_probe | 73.6 | 78.8 | -0.1 [-1.4, +1.1] | - |
| C_g2 | 68.7 | 75.3 | -5.0 [-9.7, -0.8] | B_probe: -4.8 [-9.4, -1.0] |
| D_45 | 68.7 | 75.3 | -5.0 [-9.7, -0.8] | C_g2: +0.0 [+0.0, +0.0] |


## Revised SUB5 (b73ce61) vs SUB4-FINAL, same container, 190/200 (stopped)
Common reps (every arm has them): 190/200 (hl1 144, b&n 30, tray 16).

| arm | contest total | hl1 | b&n | tray | success | stops (type: n) | step_limit | exceptions | d total vs base [90% CI] | d hl1 vs base | d b&n vs base | d total vs parent [90% CI] | d b&n vs parent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_S4F | 63.1 | 55.8 | 61.8 | 107.9 | 128/190 | 0 | 62 | 0 | - | - | - | - | - |
| SUB5R | 65.1 | 56.9 | 71.1 | 107.9 | 134/190 | 0 | 56 | 0 | +2.0 [+0.4, +3.7] | +1.1 [-0.0, +2.5] | +9.3 [-0.6, +20.8] | - | - |

Profile split (mean pts over common reps): public / eval-like

- A_S4F: 63.6 (n=142) / 53.8 (n=48)
- SUB5R: 67.1 (n=142) / 52.8 (n=48)

HLS-lite (PR #89 cell masses T1 .10 / S1 .25 / W1 .10 / M2 .28 / O2 .12 / K2 .15 on hl1 rows; no phrasing exclusions) and projected total = (tray + b&n + 6 x HLS-lite)/8:

| arm | HLS-lite | projected total | d HLS-lite vs base [90% CI] | d HLS-lite vs parent [90% CI] |
|---|---|---|---|---|
| A_S4F | 50.2 | 58.9 | - | - |
| SUB5R | 51.5 | 61.0 | +1.3 [-0.2, +3.0] | - |

## SUB6 selection (suite v4s, fresh seeds), COMPLETE 200/200
A = SUB5B b73ce61, B = SUB6 d69c030, C = SUB6 + det_alex_v1.
Common reps (every arm has them): 200/200 (hl1 152, b&n 32, tray 16).

| arm | contest total | hl1 | b&n | tray | success | stops (type: n) | step_limit | exceptions | d total vs base [90% CI] | d hl1 vs base | d b&n vs base | d total vs parent [90% CI] | d b&n vs parent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S6A_SUB5B | 64.8 | 59.1 | 55.7 | 107.9 | 139/200 | 0 | 61 | 0 | - | - | - | - | - |
| S6B_SUB6 | 70.6 | 65.4 | 64.3 | 108.0 | 152/200 | 0 | 48 | 0 | +5.8 [+2.7, +9.0] | +6.3 [+2.5, +10.2] | +8.6 [-0.4, +17.9] | - | - |
| S6C_alex | 78.5 | 75.8 | 64.9 | 108.0 | 171/200 | 0 | 29 | 0 | +13.7 [+9.8, +17.8] | +16.8 [+11.9, +21.8] | +9.2 [+0.0, +18.7] | S6B_SUB6: +7.9 [+3.9, +12.3] | +0.6 [-10.8, +11.9] |

Profile split (mean pts over common reps): public / eval-like

- S6A_SUB5B: 64.2 (n=150) / 57.2 (n=50)
- S6B_SUB6: 70.7 (n=150) / 62.2 (n=50)
- S6C_alex: 77.1 (n=150) / 75.3 (n=50)

HLS-lite (PR #89 cell masses T1 .10 / S1 .25 / W1 .10 / M2 .28 / O2 .12 / K2 .15 on hl1 rows; no phrasing exclusions) and projected total = (tray + b&n + 6 x HLS-lite)/8:

| arm | HLS-lite | projected total | d HLS-lite vs base [90% CI] | d HLS-lite vs parent [90% CI] |
|---|---|---|---|---|
| S6A_SUB5B | 55.1 | 61.8 | - | - |
| S6B_SUB6 | 64.0 | 69.6 | +8.9 [+4.5, +13.5] | - |
| S6C_alex | 74.3 | 77.3 | +19.1 [+13.2, +25.0] | S6B_SUB6: +10.2 [+4.8, +15.9] |

## SUB7 vs SUB6 (det_alex_v1, suite v5s, pre-judge-timing harness), COMPLETE
Guard-fired pairs dropped: 0. Common reps (every arm has them): 200/200 (hl1 152, b&n 32, tray 16).

| arm | contest total | hl1 | b&n | tray | success | stops (type: n) | step_limit | exceptions | d total vs base [90% CI] | d hl1 vs base | d b&n vs base | d total vs parent [90% CI] | d b&n vs parent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S6C_alex | 79.4 | 77.4 | 62.5 | 108.0 | 171/200 | 0 | 29 | 0 | - | - | - | - | - |
| S7B_SUB7 | 82.5 | 80.2 | 71.1 | 108.0 | 180/200 | 0 | 20 | 0 | +3.1 [+1.6, +4.8] | +2.7 [+1.1, +4.7] | +8.6 [+2.1, +15.3] | - | - |

Profile split (mean pts over common reps): public / eval-like

- S6C_alex: 79.2 (n=150) / 72.4 (n=50)
- S7B_SUB7: 82.8 (n=150) / 75.3 (n=50)

HLS-lite (PR #89 cell masses T1 .10 / S1 .25 / W1 .10 / M2 .28 / O2 .12 / K2 .15 on hl1 rows; no phrasing exclusions) and projected total = (tray + b&n + 6 x HLS-lite)/8:

| arm | HLS-lite | projected total | d HLS-lite vs base [90% CI] | d HLS-lite vs parent [90% CI] |
|---|---|---|---|---|
| S6C_alex | 74.0 | 76.8 | - | - |
| S7B_SUB7 | 77.2 | 80.3 | +3.2 [+1.2, +5.5] | - |

## SUB6 vs SUB7 vs SUB7B (det_alex_v1, suite v6s, judge timing RC_TIME_SCALE=5, guard-fired pairs dropped), 199/200
No policy_errors, no exceptions in any arm. One plane:front stop, the same rep in all three arms.
Guard-fired pairs dropped: 0. Common reps (every arm has them): 199/200 (hl1 152, b&n 32, tray 15).

| arm | contest total | hl1 | b&n | tray | success | stops (type: n) | step_limit | exceptions | d total vs base [90% CI] | d hl1 vs base | d b&n vs base | d total vs parent [90% CI] | d b&n vs parent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S6C_alex | 76.8 | 74.9 | 57.2 | 107.9 | 164/199 | plane:front: 1 | 34 | 0 | - | - | - | - | - |
| S7B_SUB7 | 81.0 | 78.3 | 70.4 | 107.9 | 176/199 | plane:front: 1 | 22 | 0 | +4.2 [+2.3, +6.2] | +3.4 [+1.5, +5.5] | +13.3 [+4.2, +22.4] | - | - |
| S7C_SUB7B | 82.9 | 79.1 | 80.5 | 107.9 | 180/199 | plane:front: 1 | 18 | 0 | +6.1 [+4.1, +8.3] | +4.2 [+2.1, +6.5] | +23.4 [+12.4, +34.4] | S7B_SUB7: +1.9 [+0.8, +3.1] | +10.1 [+2.8, +18.7] |

Profile split (mean pts over common reps): public / eval-like

- S6C_alex: 77.1 (n=150) / 66.9 (n=49)
- S7B_SUB7: 80.1 (n=150) / 76.7 (n=49)
- S7C_SUB7B: 82.9 (n=150) / 77.4 (n=49)

HLS-lite (PR #89 cell masses T1 .10 / S1 .25 / W1 .10 / M2 .28 / O2 .12 / K2 .15 on hl1 rows; no phrasing exclusions) and projected total = (tray + b&n + 6 x HLS-lite)/8:

| arm | HLS-lite | projected total | d HLS-lite vs base [90% CI] | d HLS-lite vs parent [90% CI] |
|---|---|---|---|---|
| S6C_alex | 70.3 | 73.4 | - | - |
| S7B_SUB7 | 75.1 | 78.6 | +4.8 [+1.5, +8.4] | - |
| S7C_SUB7B | 76.4 | 80.8 | +6.1 [+2.6, +10.0] | S7B_SUB7: +1.3 [+0.4, +2.6] |

## SUB7B (e8b4f3a) vs SUB8 (build-sub8 6f606e7), det_alex_v1, suite v7s, judge timing, 196/200
No policy_errors, exceptions or stops in either arm. The large single-rep swings are b&n s2179 eval (SUB8 stalls at step 1200: 80.6 -> 7.5) and tray s2108 (SUB7B stalls: 0 -> 100.3).
Guard-fired pairs dropped: 0. Common reps (every arm has them): 199/200 (hl1 151, b&n 32, tray 16).

| arm | contest total | hl1 | b&n | tray | success | stops (type: n) | step_limit | exceptions | d total vs base [90% CI] | d hl1 vs base | d b&n vs base | d total vs parent [90% CI] | d b&n vs parent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S7C_SUB7B | 79.9 | 75.8 | 84.1 | 100.9 | 176/199 | 0 | 23 | 0 | - | - | - | - | - |
| S8_SUB8 | 80.7 | 76.1 | 81.8 | 107.1 | 176/199 | 0 | 23 | 0 | +0.8 [-0.4, +2.3] | +0.3 [+0.2, +0.5] | -2.3 [-6.8, +0.1] | - | - |

Profile split (mean pts over common reps): public / eval-like

- S7C_SUB7B: 81.3 (n=149) / 72.7 (n=50)
- S8_SUB8: 82.1 (n=149) / 71.8 (n=50)

HLS-lite (PR #89 cell masses T1 .10 / S1 .25 / W1 .10 / M2 .28 / O2 .12 / K2 .15 on hl1 rows; no phrasing exclusions) and projected total = (tray + b&n + 6 x HLS-lite)/8:

| arm | HLS-lite | projected total | d HLS-lite vs base [90% CI] | d HLS-lite vs parent [90% CI] |
|---|---|---|---|---|
| S7C_SUB7B | 74.0 | 78.6 | - | - |
| S8_SUB8 | 74.3 | 79.4 | +0.3 [+0.1, +0.5] | - |

## SUB8 (6f606e7) vs SUB8+statehead (e7003d8) vs SUB9 (bdd9413), all on HF kestrel-loop@2b16b2e weights, suite v8s, judge timing, 198/201
State head: loaded in 198/198 rows of both state-head arms (2,298 calls), never in SUB8. SUB9 == SUB8+statehead on every pair (onedge_abort never changed an episode here). b&n s2179 extra rep: 82.9 / 82.2 / 82.2, all succeed.
Guard-fired pairs dropped: 0. Common reps (every arm has them): 201/201 (hl1 152, b&n 33, tray 16).

| arm | contest total | hl1 | b&n | tray | success | stops (type: n) | step_limit | exceptions | d total vs base [90% CI] | d hl1 vs base | d b&n vs base | d total vs parent [90% CI] | d b&n vs parent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S8w | 87.6 | 84.9 | 83.4 | 108.0 | 191/201 | 0 | 10 | 0 | - | - | - | - | - |
| S8SH | 89.4 | 87.6 | 81.8 | 108.0 | 196/201 | 0 | 5 | 0 | +1.8 [+0.1, +3.8] | +2.7 [+0.5, +5.2] | -1.6 [-6.4, +1.2] | - | - |
| S9 | 89.4 | 87.6 | 81.8 | 108.0 | 196/201 | 0 | 5 | 0 | +1.8 [+0.1, +3.8] | +2.7 [+0.5, +5.2] | -1.6 [-6.4, +1.2] | S8SH: +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |

Profile split (mean pts over common reps): public / eval-like

- S8w: 86.7 (n=150) / 85.8 (n=51)
- S8SH: 88.4 (n=150) / 87.9 (n=51)
- S9: 88.4 (n=150) / 87.9 (n=51)

HLS-lite (PR #89 cell masses T1 .10 / S1 .25 / W1 .10 / M2 .28 / O2 .12 / K2 .15 on hl1 rows; no phrasing exclusions) and projected total = (tray + b&n + 6 x HLS-lite)/8:

| arm | HLS-lite | projected total | d HLS-lite vs base [90% CI] | d HLS-lite vs parent [90% CI] |
|---|---|---|---|---|
| S8w | 83.9 | 86.8 | - | - |
| S8SH | 86.6 | 88.7 | +2.8 [+0.5, +5.3] | - |
| S9 | 86.6 | 88.7 | +2.8 [+0.5, +5.3] | S8SH: +0.0 [+0.0, +0.0] |

## Mis-size check: SUB8 (6f606e7) vs SUB9 (bdd9413), HF 2b16b2e, sweep b4_standins (acb3f84) on its eval.json, 218 paired episodes
```
paired episodes 218
S8w: mean 71.0 succ 166/218 | episodes with a wrong-size part moved: 9 | episodes with est!=true kit at grasp: 15 (58 events) | errors 0
   est->true kit at grasp: {('nut_m24', 'nut_m20'): 12, ('nut_m16', 'nut_m12'): 10, ('bolt_m30x100', 'bolt_m16x50'): 8, ('washer_m16', 'bolt_m16x50'): 6, ('bolt_m30x100', 'bolt_m24x70'): 6, ('bolt_m16x50', 'bolt_m30x100'): 5, ('bolt_m16x50', 'bolt_m24x70'): 4, ('washer_m20', 'bolt_m16x50'): 3}
   wrong-size moved examples: [('s6_00_tray_bolt_m16x50', 2508, [('bolt_m24x70', 579)]), ('s6_05_tray_nut_m20', 2567, [('nut_m16', 107)]), ('s6_11_tray_washer_m20', 2411, [('washer_m16', 448)]), ('s6_13_bore_bolt_m16x50', 2467, [('bolt_m24x70', 147)]), ('s6_22_over_washer_m20_bore_m16', 2530, [('washer_m16', 481)]), ('s6_33_size_bolt', 2541, [('bolt_m16x50', 133), ('bolt_m30x100', 298)])]
S9: mean 75.4 succ 176/218 | episodes with a wrong-size part moved: 7 | episodes with est!=true kit at grasp: 14 (99 events) | errors 0
   est->true kit at grasp: {('bolt_m24x70', 'bolt_m16x50'): 38, ('washer_m16', 'bolt_m16x50'): 20, ('bolt_m30x100', 'bolt_m16x50'): 8, ('washer_m20', 'bolt_m16x50'): 7, ('bolt_m30x100', 'bolt_m24x70'): 4, ('nut_m24', 'nut_m30'): 4, ('bolt_m16x50', 'bolt_m30x100'): 4, ('nut_m16', 'nut_m12'): 3}
   wrong-size moved examples: [('s6_11_tray_washer_m20', 2411, [('washer_m16', 448)]), ('s6_13_bore_bolt_m16x50', 2467, [('bolt_m24x70', 143)]), ('s6_22_over_washer_m20_bore_m16', 2530, [('washer_m16', 481)]), ('s6_36_size_washer', 2436, [('washer_m33', 384)]), ('s6_36_size_washer', 2544, [('washer_m33', 461)]), ('s6_37_multi2_0', 2437, [('nut_m30', 115)])]
('s6_01_tray_bolt_m24x70', 61001) S8w 110.0 done wrong_moved [] mismatch []
('s6_01_tray_bolt_m24x70', 61001) S9 109.9 done wrong_moved [] mismatch []
('s6_07_tray_nut_m30', 61061) S8w 97.7 done wrong_moved [] mismatch []
('s6_07_tray_nut_m30', 61061) S9 0.0 step_limit wrong_moved [] mismatch []
S9-S8w mean pts +4.4 [+1.4, +7.3] n=218
```

## SUB9 (bdd9413) vs SUB9.5 (cacb762), HF 2b16b2e, suite v9s, judge timing, 200/200
Guard-fired pairs dropped: 0. Common reps (every arm has them): 200/200 (hl1 152, b&n 32, tray 16).

| arm | contest total | hl1 | b&n | tray | success | stops (type: n) | step_limit | exceptions | d total vs base [90% CI] | d hl1 vs base | d b&n vs base | d total vs parent [90% CI] | d b&n vs parent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S9 | 87.8 | 86.7 | 80.9 | 101.3 | 194/200 | 0 | 6 | 0 | - | - | - | - | - |
| S95 | 88.7 | 87.8 | 81.2 | 101.3 | 196/200 | 0 | 4 | 0 | +0.9 [+0.2, +1.8] | +1.2 [+0.2, +2.4] | +0.3 [+0.1, +0.5] | - | - |

Profile split (mean pts over common reps): public / eval-like

- S9: 86.3 (n=150) / 88.8 (n=50)
- S95: 87.4 (n=150) / 89.1 (n=50)

HLS-lite (PR #89 cell masses T1 .10 / S1 .25 / W1 .10 / M2 .28 / O2 .12 / K2 .15 on hl1 rows; no phrasing exclusions) and projected total = (tray + b&n + 6 x HLS-lite)/8:

| arm | HLS-lite | projected total | d HLS-lite vs base [90% CI] | d HLS-lite vs parent [90% CI] |
|---|---|---|---|---|
| S9 | 85.3 | 86.7 | - | - |
| S95 | 86.7 | 87.8 | +1.4 [+0.3, +3.0] | - |

## SUB9.5 (cacb762) vs SUB10 (8b20cf5), HF 2b16b2e, suite v10s, judge timing, 201/201
Extra b&n seed 7002: public SUB9.5 0.0 (step limit) -> SUB10 82.9; eval (separate same-container pair, runs17e) 0.0 -> 83.0. No stops, policy errors or exceptions.
Guard-fired pairs dropped: 0. Common reps (every arm has them): 201/201 (hl1 152, b&n 33, tray 16).

| arm | contest total | hl1 | b&n | tray | success | stops (type: n) | step_limit | exceptions | d total vs base [90% CI] | d hl1 vs base | d b&n vs base | d total vs parent [90% CI] | d b&n vs parent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S95 | 87.2 | 85.4 | 76.9 | 107.7 | 189/201 | 0 | 12 | 0 | - | - | - | - | - |
| S10 | 88.2 | 85.9 | 82.1 | 107.7 | 192/201 | 0 | 9 | 0 | +1.0 [+0.3, +2.0] | +0.5 [+0.0, +1.3] | +5.1 [+0.2, +10.4] | - | - |

Profile split (mean pts over common reps): public / eval-like

- S95: 85.7 (n=151) / 86.2 (n=50)
- S10: 87.3 (n=151) / 86.3 (n=50)

HLS-lite (PR #89 cell masses T1 .10 / S1 .25 / W1 .10 / M2 .28 / O2 .12 / K2 .15 on hl1 rows; no phrasing exclusions) and projected total = (tray + b&n + 6 x HLS-lite)/8:

| arm | HLS-lite | projected total | d HLS-lite vs base [90% CI] | d HLS-lite vs parent [90% CI] |
|---|---|---|---|---|
| S95 | 82.9 | 85.3 | - | - |
| S10 | 83.4 | 86.3 | +0.5 [+0.0, +1.2] | - |

## SUB10 (8b20cf5) vs SUB11b (1605020), HF 2b16b2e, suite v11s (+48 washer-on-bolt cells), judge timing, 247/248
hl1 washer_on_bolt reps that drop with SUB11b (step limit): tr077, tr078, tr086, tr090, tr092 (s2009); gains tr084, tr089. Dedicated on-bolt cells (v4_26-28, c_onb_*): +21.4 [+9.1, +33.5].
Guard-fired pairs dropped: 0. Common reps (every arm has them): 247/248 (hl1 152, b&n 32, tray 16).

| arm | contest total | hl1 | b&n | tray | success | stops (type: n) | step_limit | exceptions | d total vs base [90% CI] | d hl1 vs base | d b&n vs base | d total vs parent [90% CI] | d b&n vs parent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S10 | 88.4 | 85.8 | 84.5 | 107.9 | 215/247 | 0 | 32 | 0 | - | - | - | - | - |
| S11b | 86.8 | 83.6 | 84.5 | 107.9 | 222/247 | 0 | 25 | 0 | -1.6 [-3.2, -0.2] | -2.2 [-4.3, -0.2] | +0.0 [+0.0, +0.0] | - | - |

Profile split (mean pts over common reps): public / eval-like

- S10: 78.2 (n=188) / 79.4 (n=59)
- S11b: 81.6 (n=188) / 80.1 (n=59)

Extra cells (onbolt), n=47 paired: mean pts / success, paired d vs base [90% CI], episodes with a wrong-size part moved / with est!=true kit at a grasp:

- S10: 40.9 / 23/47 | wrong-size moved 0, kit mismatch 18
- S11b: 62.3 / 34/47 | d +21.4 [+9.1, +33.5] | wrong-size moved 0, kit mismatch 10

Max single /act (ms) per arm over all rows (act_ms_max):

- S10: max 4943 ms (n=247)
- S11b: max 2192 ms (n=247)

HLS-lite (PR #89 cell masses T1 .10 / S1 .25 / W1 .10 / M2 .28 / O2 .12 / K2 .15 on hl1 rows; no phrasing exclusions) and projected total = (tray + b&n + 6 x HLS-lite)/8:

| arm | HLS-lite | projected total | d HLS-lite vs base [90% CI] | d HLS-lite vs parent [90% CI] |
|---|---|---|---|---|
| S10 | 83.5 | 86.7 | - | - |
| S11b | 82.1 | 85.6 | -1.4 [-2.8, -0.2] | - |

## SUB11b (1605020) vs SUB11c (8bd2a72 + HF 3e3a6a1 seatcheck), suite v11s, partial
seatcheck loaded (SeatChecker) in 94 of 229 SUB11c rows, never in SUB11b (no attribute).
Guard-fired pairs dropped: 0. Common reps (every arm has them): 230/248 (hl1 145, b&n 32, tray 16).

| arm | contest total | hl1 | b&n | tray | success | stops (type: n) | step_limit | exceptions | d total vs base [90% CI] | d hl1 vs base | d b&n vs base | d total vs parent [90% CI] | d b&n vs parent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S11b | 88.8 | 86.4 | 84.2 | 107.9 | 221/230 | 0 | 9 | 0 | - | - | - | - | - |
| S11c | 88.9 | 86.5 | 84.2 | 107.9 | 221/230 | 0 | 9 | 0 | +0.0 [+0.0, +0.1] | +0.1 [+0.0, +0.1] | +0.0 [+0.0, +0.0] | - | - |

Profile split (mean pts over common reps): public / eval-like

- S11b: 86.9 (n=175) / 86.2 (n=55)
- S11c: 86.9 (n=175) / 86.2 (n=55)

Extra cells (onbolt), n=37 paired: mean pts / success, paired d vs base [90% CI], episodes with a wrong-size part moved / with est!=true kit at a grasp:

- S11b: 80.9 / 35/37 | wrong-size moved 0, kit mismatch 3
- S11c: 80.9 / 35/37 | d +0.0 [+0.0, +0.0] | wrong-size moved 0, kit mismatch 3

Max single /act (ms) per arm over all rows (act_ms_max):

- S11b: max 2953 ms (n=230)
- S11c: max 4011 ms (n=230)

HLS-lite (PR #89 cell masses T1 .10 / S1 .25 / W1 .10 / M2 .28 / O2 .12 / K2 .15 on hl1 rows; no phrasing exclusions) and projected total = (tray + b&n + 6 x HLS-lite)/8:

| arm | HLS-lite | projected total | d HLS-lite vs base [90% CI] | d HLS-lite vs parent [90% CI] |
|---|---|---|---|---|
| S11b | 85.1 | 87.9 | - | - |
| S11c | 85.2 | 87.9 | +0.1 [+0.0, +0.2] | - |

## SUB10 (8b20cf5, HF 2b16b2e) vs SUB11n (7da8b55, HF 3e3a6a1), suite v13s, judge timing, 198/200
seatcheck loaded (SeatChecker) in 98/198 SUB11n rows; no stops or errors.
Guard-fired pairs dropped: 0. Common reps (every arm has them): 198/200 (hl1 151, b&n 32, tray 15).

| arm | contest total | hl1 | b&n | tray | success | stops (type: n) | step_limit | exceptions | d total vs base [90% CI] | d hl1 vs base | d b&n vs base | d total vs parent [90% CI] | d b&n vs parent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S10 | 85.4 | 81.8 | 84.0 | 108.6 | 183/198 | 0 | 15 | 0 | - | - | - | - | - |
| S11n | 85.5 | 81.9 | 84.0 | 108.6 | 183/198 | 0 | 15 | 0 | +0.1 [+0.0, +0.2] | +0.1 [+0.0, +0.3] | +0.0 [+0.0, +0.0] | - | - |

Profile split (mean pts over common reps): public / eval-like

- S10: 85.3 (n=149) / 80.9 (n=49)
- S11n: 85.4 (n=149) / 80.9 (n=49)

Max single /act (ms) per arm over all rows (act_ms_max):

- S10: max 4934 ms (n=198)
- S11n: max 1974 ms (n=198)

HLS-lite (PR #89 cell masses T1 .10 / S1 .25 / W1 .10 / M2 .28 / O2 .12 / K2 .15 on hl1 rows; no phrasing exclusions) and projected total = (tray + b&n + 6 x HLS-lite)/8:

| arm | HLS-lite | projected total | d HLS-lite vs base [90% CI] | d HLS-lite vs parent [90% CI] |
|---|---|---|---|---|
| S10 | 79.7 | 83.9 | - | - |
| S11n | 79.9 | 84.0 | +0.2 [+0.0, +0.5] | - |

## SUB11n (7da8b55) vs SUB12n (a9a74c1), HF 3e3a6a1, suite v12s (+48 thin-washer, +48 small-nut cells), judge timing, 296/296
Guard-fired pairs dropped: 0. Common reps (every arm has them): 296/296 (hl1 152, b&n 32, tray 16).

| arm | contest total | hl1 | b&n | tray | success | stops (type: n) | step_limit | exceptions | d total vs base [90% CI] | d hl1 vs base | d b&n vs base | d total vs parent [90% CI] | d b&n vs parent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S11n | 90.1 | 88.1 | 84.7 | 107.4 | 281/296 | 0 | 15 | 0 | - | - | - | - | - |
| S12n | 90.1 | 88.1 | 84.7 | 107.4 | 288/296 | 0 | 8 | 0 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | - | - |

Profile split (mean pts over common reps): public / eval-like

- S11n: 89.6 (n=229) / 91.0 (n=67)
- S12n: 93.3 (n=229) / 91.8 (n=67)

Extra cells (smallnut), n=48 paired: mean pts / success, paired d vs base [90% CI], episodes with a wrong-size part moved / with est!=true kit at a grasp:

- S11n: 94.4 / 44/48 | wrong-size moved 0, kit mismatch 1
- S12n: 102.6 / 46/48 | d +8.2 [+1.3, +15.2] | wrong-size moved 0, kit mismatch 1

Extra cells (thinwasher), n=48 paired: mean pts / success, paired d vs base [90% CI], episodes with a wrong-size part moved / with est!=true kit at a grasp:

- S11n: 88.9 / 42/48 | wrong-size moved 1, kit mismatch 0
- S12n: 99.7 / 47/48 | d +10.9 [+2.9, +19.0] | wrong-size moved 0, kit mismatch 0

Max single /act (ms) per arm over all rows (act_ms_max):

- S11n: max 3057 ms (n=296)
- S12n: max 2283 ms (n=296)

HLS-lite (PR #89 cell masses T1 .10 / S1 .25 / W1 .10 / M2 .28 / O2 .12 / K2 .15 on hl1 rows; no phrasing exclusions) and projected total = (tray + b&n + 6 x HLS-lite)/8:

| arm | HLS-lite | projected total | d HLS-lite vs base [90% CI] | d HLS-lite vs parent [90% CI] |
|---|---|---|---|---|
| S11n | 86.4 | 88.8 | - | - |
| S12n | 86.4 | 88.8 | +0.0 [+0.0, +0.0] | - |

## SUB11n (7da8b55) vs SUB13 (aefae99, = sub12n + #176 ordered_look_first), hl1 only (seed 2013), HF 3e3a6a1, judge timing, 152/152
hl1 87.9 -> 88.4, paired d +0.46 [+0.0, +1.37]; only one rep differs (tr156_public_like 7.5 -> 77.0); success 146 -> 147; no errors; max /act 3735 / 3266 ms.

## PR #181 (d8a31d5 on build-sub13): OFF / look_cap=3 / wd_replace_max=2 / both, HF 3e3a6a1, suite v16s (hl1 + jl1 + loop cells), judge timing, 294/294
Guard-fired pairs dropped: 0. Common reps (every arm has them): 294/294 (hl1 152, b&n 32, tray 16).

| arm | contest total | hl1 | b&n | tray | success | stops (type: n) | step_limit | exceptions | d total vs base [90% CI] | d hl1 vs base | d b&n vs base | d total vs parent [90% CI] | d b&n vs parent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P181_off | 87.2 | 84.4 | 84.0 | 106.9 | 281/294 | 0 | 13 | 0 | - | - | - | - | - |
| P181_lc | 87.9 | 85.3 | 84.3 | 106.9 | 282/294 | 0 | 12 | 0 | +0.7 [+0.0, +1.6] | +0.9 [-0.0, +2.1] | +0.3 [+0.0, +0.8] | - | - |
| P181_wd | 87.2 | 84.4 | 84.0 | 106.9 | 281/294 | 0 | 13 | 0 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | - | - |
| P181_both | 87.9 | 85.3 | 84.3 | 106.9 | 282/294 | 0 | 12 | 0 | +0.7 [+0.0, +1.6] | +0.9 [-0.0, +2.1] | +0.3 [+0.0, +0.8] | - | - |

Profile split (mean pts over common reps): public / eval-like

- P181_off: 85.8 (n=220) / 87.2 (n=74)
- P181_lc: 85.8 (n=220) / 88.1 (n=74)
- P181_wd: 85.8 (n=220) / 87.2 (n=74)
- P181_both: 85.8 (n=220) / 88.1 (n=74)

Extra cells (jl1), n=46 paired: mean pts / success, paired d vs base [90% CI], episodes with a wrong-size part moved / with est!=true kit at a grasp:

- P181_off: 79.4 / 44/46 | wrong-size moved 0, kit mismatch 0
- P181_lc: 79.1 / 44/46 | d -0.3 [-0.7, +0.1] | wrong-size moved 0, kit mismatch 0
- P181_wd: 79.4 / 44/46 | d +0.0 [+0.0, +0.0] | wrong-size moved 0, kit mismatch 0
- P181_both: 79.1 / 44/46 | d -0.3 [-0.7, +0.1] | wrong-size moved 0, kit mismatch 0

Extra cells (loopcells), n=48 paired: mean pts / success, paired d vs base [90% CI], episodes with a wrong-size part moved / with est!=true kit at a grasp:

- P181_off: 92.7 / 45/48 | wrong-size moved 0, kit mismatch 3
- P181_lc: 91.4 / 44/48 | d -1.3 [-4.1, +0.2] | wrong-size moved 0, kit mismatch 4
- P181_wd: 92.7 / 45/48 | d +0.0 [+0.0, +0.0] | wrong-size moved 0, kit mismatch 3
- P181_both: 91.4 / 44/48 | d -1.3 [-4.1, +0.2] | wrong-size moved 0, kit mismatch 4

Max single /act (ms) per arm over all rows (act_ms_max):

- P181_off: max 9409 ms (n=294)
- P181_lc: max 9849 ms (n=294)
- P181_wd: max 8786 ms (n=294)
- P181_both: max 9895 ms (n=294)

HLS-lite (PR #89 cell masses T1 .10 / S1 .25 / W1 .10 / M2 .28 / O2 .12 / K2 .15 on hl1 rows; no phrasing exclusions) and projected total = (tray + b&n + 6 x HLS-lite)/8:

| arm | HLS-lite | projected total | d HLS-lite vs base [90% CI] | d HLS-lite vs parent [90% CI] |
|---|---|---|---|---|
| P181_off | 82.6 | 85.8 | - | - |
| P181_lc | 83.5 | 86.5 | +0.9 [+0.0, +1.9] | - |
| P181_wd | 82.6 | 85.8 | +0.0 [+0.0, +0.0] | - |
| P181_both | 83.5 | 86.5 | +0.9 [+0.0, +1.9] | - |
```
paired reps: 294
P181_off: success 281/294, mean steps on successes 404, step_limit 13, stops 0, errors 0, peak flange max 0.499 m/s (reps > 0.55: 0), events {'wd_replace': 7, 'wd_futile': 0, 'wd_any': 50, 'look_cap': 0, 'grasp_missed': 52, 'laid_down': 54}, wrong-size moved 1, kit mismatch eps 6
   washer-tray cells n=0: 1200-step stalls WITHOUT a violation 0 [], decoy/wrong-size moved 0
P181_lc: success 282/294, mean steps on successes 402, step_limit 12, stops 0, errors 0, peak flange max 0.499 m/s (reps > 0.55: 0), events {'wd_replace': 9, 'wd_futile': 0, 'wd_any': 59, 'look_cap': 96, 'grasp_missed': 56, 'laid_down': 56}, wrong-size moved 1, kit mismatch eps 7
   washer-tray cells n=0: 1200-step stalls WITHOUT a violation 0 [], decoy/wrong-size moved 0
   vs P181_off: flips +2 [('tr063_bolt_through', 2014), ('tr068_bolt_through', 2014)] / -1 [('v4_46_multi2o_2', 2893)]; steps on reps both succeed -1
P181_wd: success 281/294, mean steps on successes 404, step_limit 13, stops 0, errors 0, peak flange max 0.499 m/s (reps > 0.55: 0), events {'wd_replace': 7, 'wd_futile': 1, 'wd_any': 50, 'look_cap': 0, 'grasp_missed': 52, 'laid_down': 54}, wrong-size moved 1, kit mismatch eps 6
   washer-tray cells n=0: 1200-step stalls WITHOUT a violation 0 [], decoy/wrong-size moved 0
   vs P181_off: flips +0 [] / -0 []; steps on reps both succeed +0
P181_both: success 282/294, mean steps on successes 402, step_limit 12, stops 0, errors 0, peak flange max 0.499 m/s (reps > 0.55: 0), events {'wd_replace': 10, 'wd_futile': 1, 'wd_any': 61, 'look_cap': 96, 'grasp_missed': 56, 'laid_down': 56}, wrong-size moved 1, kit mismatch eps 7
   washer-tray cells n=0: 1200-step stalls WITHOUT a violation 0 [], decoy/wrong-size moved 0
   vs P181_off: flips +2 [('tr063_bolt_through', 2014), ('tr068_bolt_through', 2014)] / -1 [('v4_46_multi2o_2', 2893)]; steps on reps both succeed -1
```

## SUB14 A/B: A = sub13 aefae99, B = SUB13b 68a44f9 (gated #169), C = B + #136 tray flags, D(B)/D(C) = + #184 sub_size_guard; HF 3e3a6a1, suite v17s + side v17b (sweep b4 eval profile), judge timing
```
01:04
== main v17s
Guard-fired pairs dropped: 0. Common reps (every arm has them): 386/386 (hl1 172, b&n 64, tray 32).
| arm | contest total | hl1 | b&n | tray | success | stops (type: n) | step_limit | exceptions | d total vs base [90% CI] | d hl1 vs base | d b&n vs base | d total vs parent [90% CI] | d b&n vs parent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S14A | 88.4 | 86.0 | 84.1 | 107.2 | 353/386 | 0 | 33 | 0 | - | - | - | - | - |
| S14B | 88.4 | 86.0 | 84.1 | 107.2 | 359/386 | 0 | 27 | 0 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | - | - |
| S14C | 87.8 | 84.9 | 83.9 | 109.0 | 356/386 | 0 | 30 | 0 | -0.6 [-2.2, +1.0] | -1.0 [-3.2, +1.1] | -0.3 [-0.7, +0.2] | S14B: -0.6 [-2.2, +1.0] | -0.3 [-0.7, +0.2] |
| S14DB | 88.4 | 86.0 | 84.1 | 107.2 | 359/386 | 0 | 27 | 0 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | S14B: +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| S14DC | 87.8 | 84.9 | 83.9 | 109.0 | 356/386 | 0 | 30 | 0 | -0.6 [-2.2, +1.0] | -1.0 [-3.2, +1.1] | -0.3 [-0.7, +0.2] | S14C: +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
Profile split (mean pts over common reps): public / eval-like
- S14A: 83.2 (n=271) / 75.4 (n=115)
- S14B: 85.2 (n=271) / 76.4 (n=115)
- S14C: 85.0 (n=271) / 76.4 (n=115)
- S14DB: 85.2 (n=271) / 76.4 (n=115)
- S14DC: 85.0 (n=271) / 76.4 (n=115)
Extra cells (jl1), n=46 paired: mean pts / success, paired d vs base [90% CI], episodes with a wrong-size part moved / with est!=true kit at a grasp:
- S14A: 85.4 / 46/46 | wrong-size moved 0, kit mismatch 0
- S14B: 85.4 / 46/46 | d +0.0 [+0.0, +0.0] | wrong-size moved 0, kit mismatch 0
- S14C: 83.3 / 45/46 | d -2.0 [-6.0, +0.8] | wrong-size moved 0, kit mismatch 0
- S14DB: 85.4 / 46/46 | d +0.0 [+0.0, +0.0] | wrong-size moved 0, kit mismatch 0
- S14DC: 83.3 / 45/46 | d -2.0 [-6.0, +0.8] | wrong-size moved 0, kit mismatch 0
Extra cells (onbolt), n=72 paired: mean pts / success, paired d vs base [90% CI], episodes with a wrong-size part moved / with est!=true kit at a grasp:
- S14A: 51.1 / 46/72 | wrong-size moved 1, kit mismatch 22
- S14B: 60.5 / 52/72 | d +9.4 [+1.3, +17.4] | wrong-size moved 1, kit mismatch 14
- S14C: 62.8 / 54/72 | d +11.7 [+2.8, +20.9] | wrong-size moved 1, kit mismatch 13
- S14DB: 60.5 / 52/72 | d +9.4 [+1.3, +17.4] | wrong-size moved 1, kit mismatch 14
- S14DC: 62.8 / 54/72 | d +11.7 [+2.8, +20.9] | wrong-size moved 1, kit mismatch 13
Max single /act (ms) per arm over all rows (act_ms_max):
- S14A: max 7294 ms (n=386)
- S14B: max 7316 ms (n=386)
- S14C: max 9705 ms (n=386)
- S14DB: max 7337 ms (n=386)
- S14DC: max 9786 ms (n=386)
HLS-lite (PR #89 cell masses T1 .10 / S1 .25 / W1 .10 / M2 .28 / O2 .12 / K2 .15 on hl1 rows; no phrasing exclusions) and projected total = (tray + b&n + 6 x HLS-lite)/8:
| arm | HLS-lite | projected total | d HLS-lite vs base [90% CI] | d HLS-lite vs parent [90% CI] |
|---|---|---|---|---|
| S14A | 85.8 | 88.2 | - | - |
| S14B | 85.8 | 88.2 | +0.0 [+0.0, +0.0] | - |
| S14C | 84.9 | 87.8 | -0.9 [-2.5, +0.7] | S14B: -0.9 [-2.5, +0.7] |
| S14DB | 85.8 | 88.2 | +0.0 [+0.0, +0.0] | S14B: +0.0 [+0.0, +0.0] |
| S14DC | 84.9 | 87.8 | -0.9 [-2.5, +0.7] | S14C: +0.0 [+0.0, +0.0] |
paired reps: 386
S14A: success 353/386, mean steps on successes 381, step_limit 33, stops 0, errors 0, peak flange max 0.509 m/s (reps > 0.55: 0), events {'wd_replace': 1, 'wd_futile': 0, 'wd_any': 110, 'look_cap': 0, 'grasp_missed': 278, 'laid_down': 33}, wrong-size moved 2, kit mismatch eps 29
   wrong-part APPROACHES (grasp phase aimed within 2 cm of a non-goal part): 29 reps / 97 events; wrong-part PLACEMENTS (non-goal same-shape part moved > 3 cm): 2 reps
   washer-tray cells n=0: 1200-step stalls WITHOUT a violation 0 [], decoy/wrong-size moved 0
S14B: success 359/386, mean steps on successes 369, step_limit 27, stops 0, errors 0, peak flange max 0.509 m/s (reps > 0.55: 0), events {'wd_replace': 0, 'wd_futile': 0, 'wd_any': 86, 'look_cap': 0, 'grasp_missed': 183, 'laid_down': 33}, wrong-size moved 2, kit mismatch eps 21
   wrong-part APPROACHES (grasp phase aimed within 2 cm of a non-goal part): 21 reps / 75 events; wrong-part PLACEMENTS (non-goal same-shape part moved > 3 cm): 2 reps
   washer-tray cells n=0: 1200-step stalls WITHOUT a violation 0 [], decoy/wrong-size moved 0
   vs S14A: flips +14 [('c_onb_st_w16b16', 2903), ('c_onb_st_w16b16', 2904), ('c_onb_st_w16b16', 2905), ('c_onb_st_w16b16', 2907)] / -8 [('c_onb_st_w16b16', 2901), ('c_onb_st_w20b16_decoy', 2933), ('c_onb_st_w20b16_decoy', 2934), ('c_onb_st_w20b16_decoy', 2935)]; steps on reps both succeed -4
S14C: success 356/386, mean steps on successes 368, step_limit 30, stops 0, errors 0, peak flange max 0.528 m/s (reps > 0.55: 0), events {'wd_replace': 0, 'wd_futile': 0, 'wd_any': 100, 'look_cap': 0, 'grasp_missed': 233, 'laid_down': 33}, wrong-size moved 4, kit mismatch eps 22
   wrong-part APPROACHES (grasp phase aimed within 2 cm of a non-goal part): 22 reps / 90 events; wrong-part PLACEMENTS (non-goal same-shape part moved > 3 cm): 4 reps
   washer-tray cells n=0: 1200-step stalls WITHOUT a violation 0 [], decoy/wrong-size moved 0
   vs S14A: flips +19 [('c_onb_st_w16b16', 2900), ('c_onb_st_w16b16', 2903), ('c_onb_st_w16b16', 2904), ('c_onb_st_w16b16', 2905)] / -16 [('c_onb_st_w16b16', 2901), ('c_onb_st_w20b16_decoy', 2931), ('c_onb_st_w20b16_decoy', 2934), ('c_onb_st_w20b16_decoy', 2936)]; steps on reps both succeed -9
S14DB: success 359/386, mean steps on successes 369, step_limit 27, stops 0, errors 0, peak flange max 0.509 m/s (reps > 0.55: 0), events {'wd_replace': 0, 'wd_futile': 0, 'wd_any': 86, 'look_cap': 0, 'grasp_missed': 183, 'laid_down': 33}, wrong-size moved 2, kit mismatch eps 21
   wrong-part APPROACHES (grasp phase aimed within 2 cm of a non-goal part): 21 reps / 75 events; wrong-part PLACEMENTS (non-goal same-shape part moved > 3 cm): 2 reps
   washer-tray cells n=0: 1200-step stalls WITHOUT a violation 0 [], decoy/wrong-size moved 0
   vs S14A: flips +14 [('c_onb_st_w16b16', 2903), ('c_onb_st_w16b16', 2904), ('c_onb_st_w16b16', 2905), ('c_onb_st_w16b16', 2907)] / -8 [('c_onb_st_w16b16', 2901), ('c_onb_st_w20b16_decoy', 2933), ('c_onb_st_w20b16_decoy', 2934), ('c_onb_st_w20b16_decoy', 2935)]; steps on reps both succeed -4
S14DC: success 356/386, mean steps on successes 368, step_limit 30, stops 0, errors 0, peak flange max 0.528 m/s (reps > 0.55: 0), events {'wd_replace': 0, 'wd_futile': 0, 'wd_any': 100, 'look_cap': 0, 'grasp_missed': 233, 'laid_down': 33}, wrong-size moved 4, kit mismatch eps 22
   wrong-part APPROACHES (grasp phase aimed within 2 cm of a non-goal part): 22 reps / 90 events; wrong-part PLACEMENTS (non-goal same-shape part moved > 3 cm): 4 reps
   washer-tray cells n=0: 1200-step stalls WITHOUT a violation 0 [], decoy/wrong-size moved 0
   vs S14A: flips +19 [('c_onb_st_w16b16', 2900), ('c_onb_st_w16b16', 2903), ('c_onb_st_w16b16', 2904), ('c_onb_st_w16b16', 2905)] / -16 [('c_onb_st_w16b16', 2901), ('c_onb_st_w20b16_decoy', 2931), ('c_onb_st_w20b16_decoy', 2934), ('c_onb_st_w20b16_decoy', 2936)]; steps on reps both succeed -9
== side v17b (sweep b4 decoy washers)
paired reps: 25
S14A: success 24/25, mean steps on successes 160, step_limit 1, stops 0, errors 0, peak flange max 0.498 m/s (reps > 0.55: 0), events {'wd_replace': 6, 'wd_futile': 0, 'wd_any': 21, 'look_cap': 0, 'grasp_missed': 0, 'laid_down': 0}, wrong-size moved 1, kit mismatch eps 0
   wrong-part APPROACHES (grasp phase aimed within 2 cm of a non-goal part): 1 reps / 2 events; wrong-part PLACEMENTS (non-goal same-shape part moved > 3 cm): 1 reps
   washer-tray cells n=17: 1200-step stalls WITHOUT a violation 0 [], decoy/wrong-size moved 1
S14B: success 24/25, mean steps on successes 160, step_limit 1, stops 0, errors 0, peak flange max 0.498 m/s (reps > 0.55: 0), events {'wd_replace': 6, 'wd_futile': 0, 'wd_any': 21, 'look_cap': 0, 'grasp_missed': 0, 'laid_down': 0}, wrong-size moved 1, kit mismatch eps 0
   wrong-part APPROACHES (grasp phase aimed within 2 cm of a non-goal part): 1 reps / 2 events; wrong-part PLACEMENTS (non-goal same-shape part moved > 3 cm): 1 reps
   washer-tray cells n=17: 1200-step stalls WITHOUT a violation 0 [], decoy/wrong-size moved 1
   vs S14A: flips +0 [] / -0 []; steps on reps both succeed +0
S14C: success 24/25, mean steps on successes 131, step_limit 1, stops 0, errors 0, peak flange max 0.525 m/s (reps > 0.55: 0), events {'wd_replace': 0, 'wd_futile': 0, 'wd_any': 3, 'look_cap': 0, 'grasp_missed': 7, 'laid_down': 0}, wrong-size moved 0, kit mismatch eps 0
   wrong-part APPROACHES (grasp phase aimed within 2 cm of a non-goal part): 0 reps / 0 events; wrong-part PLACEMENTS (non-goal same-shape part moved > 3 cm): 0 reps
   washer-tray cells n=17: 1200-step stalls WITHOUT a violation 1 [('s6_11_tray_washer_m20', 3120)], decoy/wrong-size moved 0
   vs S14A: flips +0 [] / -0 []; steps on reps both succeed -29
S14DB: success 24/25, mean steps on successes 160, step_limit 1, stops 0, errors 0, peak flange max 0.498 m/s (reps > 0.55: 0), events {'wd_replace': 0, 'wd_futile': 0, 'wd_any': 9, 'look_cap': 0, 'grasp_missed': 5, 'laid_down': 0}, wrong-size moved 0, kit mismatch eps 0
   wrong-part APPROACHES (grasp phase aimed within 2 cm of a non-goal part): 0 reps / 0 events; wrong-part PLACEMENTS (non-goal same-shape part moved > 3 cm): 0 reps
   washer-tray cells n=17: 1200-step stalls WITHOUT a violation 1 [('s6_11_tray_washer_m20', 3120)], decoy/wrong-size moved 0
   vs S14A: flips +0 [] / -0 []; steps on reps both succeed +0
S14DC: success 24/25, mean steps on successes 131, step_limit 1, stops 0, errors 0, peak flange max 0.525 m/s (reps > 0.55: 0), events {'wd_replace': 0, 'wd_futile': 0, 'wd_any': 3, 'look_cap': 0, 'grasp_missed': 7, 'laid_down': 0}, wrong-size moved 0, kit mismatch eps 0
   wrong-part APPROACHES (grasp phase aimed within 2 cm of a non-goal part): 0 reps / 0 events; wrong-part PLACEMENTS (non-goal same-shape part moved > 3 cm): 0 reps
   washer-tray cells n=17: 1200-step stalls WITHOUT a violation 1 [('s6_11_tray_washer_m20', 3120)], decoy/wrong-size moved 0
   vs S14A: flips +0 [] / -0 []; steps on reps both succeed -29

[exited with code 0]
```
Verdict: A->B PASS (contest +0.0 [+0.0, +0.0], washer-on-bolt +9.4 [+1.3, +17.4]); B->C FAIL (-0.6 [-2.2, +1.0], b&n -0.3); D(B) == B on main, removes the s6_11 s3120 decoy placement but the rep still stalls (no violation).

## #197 place_sup vs #201 seat_supervise (on SUB13b), HF 3e3a6a1, targeted suite v18t (158 jobs), judge timing
Supervisor fires: #197 0 (all four message types 0); #201 1 (v4_18_hex_nut_m36 s3280 'yaw-swept re-drop on the pocket', rep ended done 77.4). P197_on == P201_on on 157/158 reps; their common deltas vs OFF (onbolt -2.6, tall +0.2, one fewer success) come from reps where no supervisor fired.
Guard-fired pairs dropped: 0. Common reps (every arm has them): 158/158 (hl1 0, b&n 16, tray 8).

| arm | contest total | hl1 | b&n | tray | success | stops (type: n) | step_limit | exceptions | d total vs base [90% CI] | d hl1 vs base | d b&n vs base | d total vs parent [90% CI] | d b&n vs parent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P197_off | nan | nan | 84.1 | 108.2 | 141/158 | 0 | 17 | 0 | - | - | - | - | - |
| P197_on | nan | nan | 84.1 | 108.2 | 140/158 | 0 | 18 | 0 | - | - | - | - | - |
| P201_on | nan | nan | 84.1 | 108.2 | 140/158 | 0 | 18 | 0 | - | - | - | - | - |

Profile split (mean pts over common reps): public / eval-like

- P197_off: 78.9 (n=92) / 77.5 (n=66)
- P197_on: 78.9 (n=92) / 76.2 (n=66)
- P201_on: 78.9 (n=92) / 76.2 (n=66)

Extra cells (jl1), n=30 paired: mean pts / success, paired d vs base [90% CI], episodes with a wrong-size part moved / with est!=true kit at a grasp:

- P197_off: 71.4 / 26/30 | wrong-size moved 0, kit mismatch 0
- P197_on: 71.4 / 26/30 | d +0.0 [+0.0, +0.0] | wrong-size moved 0, kit mismatch 0
- P201_on: 71.4 / 26/30 | d +0.0 [+0.0, +0.0] | wrong-size moved 0, kit mismatch 0

Extra cells (nutpocket), n=36 paired: mean pts / success, paired d vs base [90% CI], episodes with a wrong-size part moved / with est!=true kit at a grasp:

- P197_off: 94.7 / 36/36 | wrong-size moved 0, kit mismatch 0
- P197_on: 94.7 / 36/36 | d +0.0 [+0.0, +0.0] | wrong-size moved 0, kit mismatch 0
- P201_on: 94.7 / 36/36 | d +0.0 [+0.0, +0.0] | wrong-size moved 0, kit mismatch 0

Extra cells (onbolt), n=36 paired: mean pts / success, paired d vs base [90% CI], episodes with a wrong-size part moved / with est!=true kit at a grasp:

- P197_off: 66.9 / 29/36 | wrong-size moved 0, kit mismatch 9
- P197_on: 64.3 / 28/36 | d -2.6 [-6.3, -0.0] | wrong-size moved 0, kit mismatch 9
- P201_on: 64.3 / 28/36 | d -2.6 [-6.3, -0.0] | wrong-size moved 0, kit mismatch 9

Extra cells (onbolt_tall (hl1 tasks, extra seeds)), n=32 paired: mean pts / success, paired d vs base [90% CI], episodes with a wrong-size part moved / with est!=true kit at a grasp:

- P197_off: 68.9 / 26/32 | wrong-size moved 0, kit mismatch 4
- P197_on: 69.2 / 26/32 | d +0.2 [-6.1, +6.8] | wrong-size moved 0, kit mismatch 4
- P201_on: 69.2 / 26/32 | d +0.2 [-6.1, +6.8] | wrong-size moved 0, kit mismatch 4

Max single /act (ms) per arm over all rows (act_ms_max):

- P197_off: max 3574 ms (n=158)
- P197_on: max 3417 ms (n=158)
- P201_on: max 3434 ms (n=158)

HLS-lite (PR #89 cell masses T1 .10 / S1 .25 / W1 .10 / M2 .28 / O2 .12 / K2 .15 on hl1 rows; no phrasing exclusions) and projected total = (tray + b&n + 6 x HLS-lite)/8:

| arm | HLS-lite | projected total | d HLS-lite vs base [90% CI] | d HLS-lite vs parent [90% CI] |
|---|---|---|---|---|
| P197_off | nan | nan | - | - |
| P197_on | nan | nan | +0.0 [+0.0, +0.0] | - |
| P201_on | nan | nan | +0.0 [+0.0, +0.0] | - |
```
paired reps: 158
P197_off: success 141/158, mean steps on successes 378, step_limit 17, stops 0, errors 0, peak flange max 0.532 m/s (reps > 0.55: 0), events {'wd_replace': 6, 'wd_futile': 0, 'wd_any': 48, 'look_cap': 0, 'grasp_missed': 101, 'laid_down': 28, 'sup_perched_rim': 0, 'sup_hung_press': 0, 'sup_hung_unsafe': 0, 'sup_perched_miss': 0, 'ss_any': 0, 'ss_seated': 0, 'ss_verify': 1, 'ss_regrip_missed': 0}, wrong-size moved 1, kit mismatch eps 13
   wrong-part APPROACHES (grasp phase aimed within 2 cm of a non-goal part): 13 reps / 96 events; wrong-part PLACEMENTS (non-goal same-shape part moved > 3 cm): 1 reps
   washer-tray cells n=0: 1200-step stalls WITHOUT a violation 0 [], decoy/wrong-size moved 0
P197_on: success 140/158, mean steps on successes 375, step_limit 18, stops 0, errors 0, peak flange max 0.532 m/s (reps > 0.55: 0), events {'wd_replace': 6, 'wd_futile': 0, 'wd_any': 54, 'look_cap': 0, 'grasp_missed': 109, 'laid_down': 28, 'sup_perched_rim': 0, 'sup_hung_press': 0, 'sup_hung_unsafe': 0, 'sup_perched_miss': 0, 'ss_any': 0, 'ss_seated': 0, 'ss_verify': 1, 'ss_regrip_missed': 0}, wrong-size moved 1, kit mismatch eps 13
   wrong-part APPROACHES (grasp phase aimed within 2 cm of a non-goal part): 13 reps / 50 events; wrong-part PLACEMENTS (non-goal same-shape part moved > 3 cm): 1 reps
   washer-tray cells n=0: 1200-step stalls WITHOUT a violation 0 [], decoy/wrong-size moved 0
   vs P197_off: flips +2 [('tr077_washer_on_bolt', 3443), ('tr087_washer_on_bolt', 3420)] / -3 [('c_onb_st_w16b16', 3293), ('tr077_washer_on_bolt', 3440), ('tr077_washer_on_bolt', 3441)]; steps on reps both succeed +2
P201_on: success 140/158, mean steps on successes 375, step_limit 18, stops 0, errors 0, peak flange max 0.532 m/s (reps > 0.55: 0), events {'wd_replace': 6, 'wd_futile': 0, 'wd_any': 54, 'look_cap': 0, 'grasp_missed': 109, 'laid_down': 28, 'sup_perched_rim': 0, 'sup_hung_press': 0, 'sup_hung_unsafe': 0, 'sup_perched_miss': 0, 'ss_any': 1, 'ss_seated': 0, 'ss_verify': 1, 'ss_regrip_missed': 0}, wrong-size moved 1, kit mismatch eps 13
   wrong-part APPROACHES (grasp phase aimed within 2 cm of a non-goal part): 13 reps / 50 events; wrong-part PLACEMENTS (non-goal same-shape part moved > 3 cm): 1 reps
   washer-tray cells n=0: 1200-step stalls WITHOUT a violation 0 [], decoy/wrong-size moved 0
   vs P197_off: flips +2 [('tr077_washer_on_bolt', 3443), ('tr087_washer_on_bolt', 3420)] / -3 [('c_onb_st_w16b16', 3293), ('tr077_washer_on_bolt', 3440), ('tr077_washer_on_bolt', 3441)]; steps on reps both succeed +2
```
