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

## Headline: SUB3 vs SUB3+#36 (det_v2) vs SUB4-BUILD. PARTIAL at 17:45 UTC
Common reps (every arm has them): 138/216 (hl1 102, b&n 15, tray 21).

| arm | contest total | hl1 | b&n | tray | success | stops (type: n) | step_limit | exceptions | d total vs SUB3 [90% CI] | d hl1 vs SUB3 | d b&n vs SUB3 | d total vs parent [90% CI] | d b&n vs parent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| X0_S3 | 52.6 | 41.4 | 63.3 | 109.2 | 80/138 | speed:tcp: 1 | 57 | 0 | - | - | - | - | - |
| X1_36v2 | 59.0 | 49.8 | 64.1 | 109.3 | 89/138 | 0 | 49 | 0 | +6.4 [+2.1, +10.7] | +8.4 [+2.9, +14.0] | +0.8 [-10.3, +11.7] | - | - |
| SUB4B | 57.0 | 47.5 | 62.3 | 109.1 | 87/138 | 0 | 51 | 0 | +4.4 [-0.5, +9.3] | +6.1 [-0.5, +12.6] | -0.9 [-2.6, +0.7] | - | - |

Profile split (mean pts over common reps): public / eval-like

- X0_S3: 61.7 (n=102) / 32.4 (n=36)
- X1_36v2: 68.7 (n=102) / 36.9 (n=36)
- SUB4B: 65.5 (n=102) / 38.6 (n=36)

Caveats:
- PARTIAL: 130/216 paired jobs (hl1 99/152, b&n 15/32, tray 16/32). The jobs still missing are the long ones (step-limit runs, multi-goal tasks), so the absolute levels will drop. The paired deltas are the decision signal.
- b&n has only n=15 here. Ian's separate n=32 run (sub3 teacher, det_v2) measured #36 lowering b&n: 31/32 77.1 vs 27/32 67.9.

Arms:
- X0_S3 = sub3-build 5e5b988 + det_real_v2 (the submitted sub3).
- X1_36v2 = X0 + #36@391d177, det_real_v2.
- SUB4B = sub4-build e2f3dfe + det_real_v3.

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
