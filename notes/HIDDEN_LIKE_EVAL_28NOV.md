# Hidden-like camera-path eval at scale + failure taxonomy (28 Nov, Alex's lane, issue #31)

**What this is.** The first camera-path (judged-like) number for the team teacher on hidden-like tasks at scale, with
the truth path on the same jobs so every loss can be attributed. Each run covers 305 jobs over 156 tasks, on Modal
(Alex's workspace) L40S/A10G with 12 episodes per GPU. Tools: `tools/eval_suite_fastener.py` (pack builder, episode
runner with diagnostics, taxonomy report, sub3 gate summary) and `tools/eval_suite_modal.py` (fan-out).

## 1. The pack: `configs/fastener_tasks_hl1/`

- 156 tasks converted from Alex's generator (fastseat-tasks-v1, TRAIN split, which is never one of Alex's selection
  pools), already in the real-cell layout without materials. Every task passes the engine's own `TableTask.from_pack`
  on f864e36, a4979fc and 60b22ac.
- `meta/index.json`: the factor vector of each task (family, forms, n_goals, ordered, decoy kind, reference kind,
  start poses, clutter, unused seats, nearest-refs), its likelihood band and its weight. Bands peak a bit above public
  difficulty: easier x0.4, public-level x0.7, a-bit-harder x1.0, much-harder x0.5, extreme x0.15. The mix is 92
  a-bit-harder, 21 public-level, 28 easier and 15 extreme tasks.
- `meta/jobs.json`: 305 jobs (task, seed, profile). The likely bands get 2 seeds each, extreme tasks 1, and 3-goal
  tasks +2. Seeds are each task's own range + 7000, never used before.
- **1/4 of the jobs (76) run on the harder scene profile** `profiles/eval.json`, mounted as the engine's `eval` profile:
  fixture +-4.5 cm / +-22 deg, tripod cameras +-2.5 cm / 2.5 deg, wider light, 3 clutter parts and novel phrasings.
- Rebuild it with `python tools/eval_suite_fastener.py build --src <fastseat>/runs/tasks/train --out configs/fastener_tasks_hl1 --validate`.

## 2. The paths (same jobs, paired)

| path | state | goals |
|---|---|---|
| truth | simulator truth | the engine's task goals (shows controller-only failures) |
| truth-pplan | simulator truth | the JUDGED planner adapter (`ghost.perception.Estimator._plan`) on the true part list (isolates the planner) |
| perception | the package's own perception (det_real_v2) | the package planner on the instruction over the detections (judged-like) |

The camera path never gets the engine's goals. All 305 hl1 camera reps took their plan inside
`ghost.perception.Estimator._plan`, and the suite snapshots that plan and maps it onto the true parts. The suite's
`truth-planner` mode instead tests the fallback adapter `ghost.goals.plan_goals`, which runs only when perception
returns no goals. That adapter has two bugs of its own: it ignores `through:` destinations and drops `pose`. With it,
bolt-through-washer and stand-in-tray tasks score 0, but the judged path is not affected (see section 6).

## 3. Headline (hl1, n = 305 per path, mean points per rep [95% bootstrap CI])

| teacher / engine | truth | truth-pplan | camera | camera, likelihood-weighted | camera on the eval profile (n=76) | protective stops (camera) |
|---|---|---|---|---|---|---|
| main 2b9c4a6 / f864e36 (no safety box) | 300/305, 89.3 [87.5, 90.9] | 294/305, 87.8 | **141/305, 43.0 [38.5, 47.7]** | 39.5 | 30/76, 37.5 | n/a |
| main 2b9c4a6 / a4979fc | 157/305, 48.9 | 157/305, 48.7 | 78/305, 24.7 [20.4, 29.4] | 21.6 | 17/76, 22.1 | **160** (133 speed:tcp, 11 front, 10 left, 6 right) |
| **#42 9f24855 / 60b22ac** | 299/305, 88.6 [86.8, 90.3] | 295/305, 87.5 | **139/305, 41.9 [37.2, 46.5]** | 38.8 (n<=2 goals) | 26/76, 32.7 | **0** |

Second pack, v3 stand-ins: 26 tasks x seeds, camera vs truth.
- main / f864e36 (s500-511, run by the main session): camera 201/312 (59.9 [55.2, 64.6]) vs truth 311/312 (93.1).
- #42 / 60b22ac (fresh seeds 800-807): camera 119/208 (54.3 [48.4, 60.2]) vs truth 208/208 (93.1).

**Reading.**
- On hidden-like tasks the controller with true state is about 89 points per rep. The planner on true parts loses
  only 1-2 points. **The camera path loses about 46 points per rep, and 55 % of reps fail on the camera path while
  their truth run succeeds.**
- The gap is larger on a-bit-harder tasks: camera 32.8 vs truth 84.7.
- The harder scene profile costs another 12 points on camera (32.7 vs 44.9) and nothing on truth.

## 4. Taxonomy (#42 / 60b22ac hl1 camera reps; failed, low-scoring (< 0.8 x truth), crashed or over the /act budget)

Points lost per rep:
- When the paired truth run succeeded: truth points minus camera points.
- Otherwise: the family's median truth points minus camera points.

"Gain on weighted mean" = the class's likelihood-weighted points lost / sum of weights, i.e. what the hidden-like
weighted mean gains if the class is fixed.

| class | reps | share | mean pts lost | weighted lost | gain on weighted mean |
|---|---|---|---|---|---|
| perception (truth run succeeds, camera fails) | 167 | 54.8 % | 78.5 | 11067 | **+45.0** |
| planner (judged planner wrong on true parts too) | 8 | 2.6 % | 80.3 | 468 | +1.9 |
| controller (truth run fails too) | 2 | 0.7 % | 72.1 | 144 | +0.6 |
| timeout (truth slow / /act budget) | 2 | 0.7 % | 80.8 | 47 | +0.2 |
| protective_stop | 0 | 0 | - | - | (main on a4979fc: 160 reps, +46.8) |
| crash / exception | 0 | 0 | - | - | (main on f864e36: 1 rep with policy_errors) |

Perception subclasses, as the controller and perception owners should read them:

| subclass | reps | mean lost | gain | what it is | examples (task seed profile) |
|---|---|---|---|---|---|
| near_miss_seat_offset | 38 | 85.7 | **+10.3** | every unmet goal ended < 20 mm from its seat; the teacher placed it against the perceived seat (often "placed (own estimate; perception stale)") and then idled to the step limit. Seat estimate error at plan time is 5-6.5 mm median for every seat, against tolerances of a few mm | tr022_nut_pocket 1227001 public, tr023_nut_pocket 1237000 public |
| pose_ok (target accurate at first grasp, then fails) | 30 | 80.1 | +8.8 | camera-run skill loops: grasp_miss 14, insert_place_fail 8, push_loop 3; stale estimate after a failed attempt, M30 bolt "laid down for a re-grasp" loops | tr010_bolt_bore 1107000 public, tr030_nut_pocket 1307000 public |
| decoy_picked | 19 | 89.4 | +6.0 | the plan on detections chose the decoy (the judged planner on true parts chooses correctly) | tr000_bolt_bore 1007001 public, tr017_bolt_bore 1177000 eval |
| pose_error_8_50mm | 19 | 77.7 | +5.0 | target off by 8-50 mm (or nut yaw > 8 deg) at the first grasp | tr004_bolt_bore 1047000 public, tr021_bolt_bore 1217001 public |
| plan_on_bad_detections | 13 | 85.1 | +4.1 | wrong goal set from the detections (missing or extra parts) | tr029_nut_pocket 1297000 public |
| wrong_size_id | 13 | 81.0 | +3.9 | planned part has the wrong kit (nut/washer size misread) | tr031_nut_pocket 1317000 eval |
| target_kit_absent / goal_part_not_detected / phantom / kit_confusion / bolt_axis | 26 | 57-82 | +6.4 | missed or hallucinated parts, size confusions, bolt axis > 30 deg | tr019_bolt_bore 1197001 eval, tr058_bolt_through 1587000 eval |

**Planner subclasses (true parts, judged adapter):**
- **list to tray:** "Put the M16 bolt and the M33 washer in the tray" and "Put the bolt, the M24 nut and the washer in
  the tray" send the bolt (and the nut) to their holes instead of the tray (tr110, tr113: 4 reps, about 90 points each).
- **ordinals:** "the second-largest hole" is read as bore_m30 (tr018).
- **extra goal:** "the larger of the two bolts through the washer" adds the decoy as a third `through` goal (tr063,
  tr069, tr073). It is mostly harmless because the first two goals get done.

**Controller (truth fails too, 6 of 305 truth reps):**
- the M30 bolt stalls on the bore rim (offset 1-5) and then "laid down for a re-grasp" (tr010, tr138);
- grasp miss (tr072);
- "no collision-free tray pose" (tr098).

On v4 (wide), the teacher also fails the small kit parts on truth: nut_m12 and washer_m12/m16 to the tray give 27
zero-progress grasp reps out of 216.

The full per-rep tables are `notes/hl1_60b22ac_pr42.md` (#42), `notes/hl1_f864e36_main.md` (main, no safety box)
and `notes/hl1_a4979fc_main.md` (main with the safety box). The per-rep classes are in `*.classes.json`.

## 5. Per-factor table (#42 / 60b22ac, hl1; camera vs truth, mean points per rep; n = camera reps)

| factor = value | n | camera success | camera pts [95% CI] | truth pts | gap |
|---|---|---|---|---|---|
| band = a bit harder | 192 | 70/192 | 32.8 [27.5, 38.3] | 84.7 | 51.8 |
| band = public level | 42 | 28/42 | 59.9 [47.9, 72.3] | 93.8 | 33.9 |
| band = easier | 56 | 36/56 | 62.2 [50.5, 73.9] | 96.6 | 34.4 |
| band = extreme | 15 | 5/15 | 31.5 [10.8, 54.5] | 94.9 | 63.5 |
| n_goals = 1 | 172 | 98/172 | 52.1 [45.6, 59.1] | 94.8 | 42.7 |
| n_goals = 2 | 117 | 34/117 | 27.4 [21.5, 33.9] | 80.4 | 53.1 |
| n_goals = 3 | 16 | 7/16 | 38.4 [20.5, 56.3] | 82.1 | 43.8 |
| stack = bolt through washer | 39 | 7/39 | 16.4 [8.8, 25.7] | 74.9 | 58.4 |
| stack = washer on bolt | 33 | 14/33 | 34.8 [21.3, 48.9] | 86.0 | 51.2 |
| stack = none | 233 | 118/233 | 47.1 [41.4, 52.7] | 91.3 | 44.1 |
| ordered | 37 | 11/37 | 25.9 [15.0, 37.1] | 76.0 | 50.1 |
| unordered | 268 | 128/268 | 44.1 [39.2, 49.1] | 90.3 | 46.3 |
| family = washer over hole | 26 | 2/26 | **10.9** [4.4, 20.3] | 89.8 | 79.0 |
| family = nut to pocket | 41 | 17/41 | 36.7 [24.5, 49.9] | 96.5 | 59.8 |
| family = bolt to hole | 42 | 28/42 | 59.0 [46.5, 71.6] | 92.7 | 33.7 |
| family = sort mixed | 34 | 15/34 | 40.0 [27.4, 52.8] | 85.2 | 45.2 |
| family = public-like (bolt + nut) | 28 | 9/28 | 28.7 [16.9, 41.3] | 81.5 | 52.8 |
| family = bolt standing in tray | 25 | 21/25 | 83.0 [68.1, 95.6] | 97.0 | 14.0 |
| family = parts to tray | 20 | 15/20 | 77.3 [57.8, 94.6] | 94.2 | 17.0 |
| unused seat (bore_m24/m30, hex_m24/m36) = yes | 176 | 53/176 | **27.6** [22.5, 32.8] | 84.9 | 57.3 |
| unused seat = no | 129 | 86/129 | 61.4 [54.0, 68.2] | 93.7 | 32.3 |
| decoy = same shape | 96 | 48/96 | 45.7 [37.5, 53.9] | 89.4 | 43.7 |
| decoy = none | 190 | 84/190 | 40.6 [34.9, 46.7] | 87.9 | 47.3 |
| profile = eval (harder) | 76 | 26/76 | 32.7 [24.0, 41.6] | 91.6 | 59.0 |
| profile = public | 229 | 113/229 | 44.9 [39.5, 50.7] | 87.6 | 42.7 |

For v3 (fresh seeds 800-807, #42), the camera path runs out of steps on all 89 failures. The worst tasks:
- cov_bolt_m30_hole: 3/12
- cov_bolt_through_washer: 1/12
- cov2_through_washer_m24: 0/12
- cov2_sort_three_bolts: 0/12
- washer over bore m16/m30: 4/12 and 3/12
- cov_washer_on_bolt: 3/12

Truth succeeds on all of them.

## 6. Fixes ranked by recoverable points (likelihood-weighted, #42 hl1)

Fix 1 is already measured: PR #36 + det_real_v3 gives +15.4 [10.6, 20.2] paired on hl1 (section 8). After it, the
order is part pose at grasp, then camera-run grasp loops, then identity, then planner.

1. **Seat and fixture localisation, plus verify-before-done (+10 to +19).** The near-miss seat offset is worth +10.3,
   plus the seat-driven part of "pose_ok" insert failures and the unused-seat gap (27.6 vs 61.4). Seat error at plan
   time is a uniform 5-6.5 mm (`plan.seat_err_mm`). PR #36 (fixture from keypoints, rims off: 5.0 -> 1.6 mm) targets
   exactly this, and its run on hl1 is in section 8. On the teacher side: never declare "placed (own estimate;
   perception stale)" without a wrist re-look of the seat; re-seat when the part sits < 2 cm off. Owners: Sam
   (perception), Tejas (teacher).
2. **Part identity: decoy, size and phantom (+16 combined).** decoy_picked +6.0, wrong_size_id +3.9,
   plan_on_bad_detections +4.1, target_kit_absent/kit_confusion/goal_part_not_detected/phantom +4.5. The judged
   planner chooses correctly on true parts, so these are detector size and identity errors. Fix with the detector's
   size head, the touch size check of PR #17 (decoy guard), and re-planning after the first wrist look. Owners: Sam,
   Tejas.
3. **Camera-run skill loops when the first estimate was right (+8.8).** grasp_miss 14, insert_place_fail 8 and
   push_loop 3, plus the M30 bolt re-grasp loop. Use the in-hand pose and a re-look after a failed attempt instead of
   retrying the stale estimate. Owner: Tejas.
4. **Part pose at the first grasp (+5.0, bolt axis +0.8).** 8-50 mm or a yaw/axis error at grasp time; tighten the
   wrist re-look (descend re-look, keypoint plane casts). Owner: Sam.
5. **Planner (+1.9).**
   - Distribute a tray destination over a conjunction list ("the bolt and the washer in the tray").
   - Ordinals ("second-largest").
   - Don't add the decoy as an extra `through` goal.
   - Separately, fix the fallback adapter `ghost.goals.plan_goals`: it must map `through:<seat>:<w>` to
     (seat, on=washer) and keep `pose` (the perception adapter already does both). Otherwise any episode where
     perception returns no goals loses every bolt-through and stand-in-tray goal.

   Owner: Ian.

Not ranked:
- The safety box. #42 takes protective stops from 160/305 to 0/305 at no camera cost.
- Small-part grasps on v4 (nut_m12, washer_m12/m16 fail on truth too).
- /act time: on #42 the policy costs 6.5 ms/step on truth vs 2.7 for main, and 18.7 vs 13.8 ms/step on contended
  Modal GPUs; max 79 s per rep on Modal. The judge's GPU is faster, but watch the 60 s budget.

## 7. sub3 gate (#42 @ 9f24855 on 60b22ac)

See `/home/deploy/team/results/sub3_gate_g42_9f24855.md`.

| set | stops |
|---|---|
| public (32 reps, 32/32, 93.2) | 0 |
| v3 camera + truth (208 + 208) | 0 |
| hl1 camera + truth (305 + 305) | 0 |
| v4 wide camera, truth (216 each) | 1, 1 (speed:tcp) |

**GO on the stop criterion.**

## 8. Stress slice and the next perception (#42 on 60b22ac, hl1, camera)

| run | n | success | mean pts [95% CI] | n<=2-goal pts (n) | 3+-goal pts (n) | hidden-like weighted (n<=2) | protective stops (by limit) | step_limit | exceptions |
|---|---|---|---|---|---|---|---|---|---|
| hl1 clean #42 camera | 305 | 139/305 | 41.9 [37.2, 46.5] | 42.1 (289) | 38.4 (16) | 38.8 | 0  | 166 | 0 |
| hl1 clean #42 truth | 305 | 299/305 | 88.6 [86.8, 90.3] | 89.0 (289) | 82.1 (16) | 87.3 | 0  | 6 | 0 |
| hl1 STRESSED #42 (stress 1 + noise 12 + blur 2.5 + table_z 1cm) camera | 305 | 6/305 | 2.3 [0.9, 3.9] | 2.3 (289) | 0.8 (16) | 1.5 | 2 {'plane:front': 2} | 297 | 0 |
| hl1 STRESSED #42 (stress 1 + noise 12 + blur 2.5 + table_z 1cm) truth | 305 | 279/305 | 82.5 [79.4, 85.2] | 83.1 (289) | 72.9 (16) | 81.3 | 0  | 26 | 0 |
| hl1 clean #42+PR36+det_real_v3 camera | 305 | 191/305 | 57.3 [52.7, 62.0] | 58.0 (289) | 44.2 (16) | 53.7 | 0  | 114 | 0 |

**Next perception, PR #36 (ac891b7) + det_real_v3, stacked on #42 (same 305 jobs, paired):**
- camera 191/305, 57.3 [52.7, 62.0] vs 139/305, 41.9 for #42 with det_real_v2;
- paired difference +15.4 [10.6, 20.2] (n=305);
- hidden-like weighted (n<=2 goals) 53.7 vs 38.8.

Goal-seat error at plan time falls from 5.9 mm median (p90 7.2) to 1.6 mm (p90 3.2). As a result:
- near_miss_seat_offset falls from 38 to 6 reps;
- decoy_picked from 19 to 10;
- wrong_size_id from 13 to 5.

What remains with #36 + v3 (`notes/hl1_60b22ac_pr42_pr36_detv3.md`):
- perception +30.0 on the weighted mean;
- pose_error_8_50mm at the first grasp +9.2 (33 reps);
- pose_ok skill loops +6.1;
- decoy +3.0, target_kit_absent +2.4, planner +1.9, controller +1.3.

So with #36 the ranking becomes: (1) part pose at grasp, (2) camera-run grasp loops, (3) identity/decoy, (4) planner.

**Stress (PR #20 layer: `--stress 1.0 --perturb noise:1,blur:1,table_z:1`):**
- Hidden-like weighted (n<=2): **clean 38.8 vs stressed 1.5** on camera. Truth: clean 87.3 vs stressed 81.3.
- The scenes remain feasible, but the camera path collapses: 170/305 plans come back empty, i.e. no goal part is
  detected.

Per-axis ablation (every 8th job, paired with the clean run):

| slice (hl1 every 8th job, camera, #42 / 60b22ac) | n | clean pts (success) | perturbed pts (success) | empty plans (no goal parts detected) |
|---|---|---|---|---|
| scene stress 1.0 only (fixture +-6 cm/+-25 deg, cams +-3 cm, 4 touching clutter, spawn jitter x2) | 39 | 44.6 (19) | 40.7 (17) | 0 |
| table_z only (+-1 cm) | 39 | 44.6 (19) | 36.6 (16) | 0 |
| noise only (sigma 12) | 39 | 44.6 (19) | 16.3 (6) | 12 |
| blur only (2.5 px) | 39 | 44.6 (19) | 25.9 (10) | 2 |
| ALL: stress 1 + noise + blur + table_z (all 305) | 305 | 41.9 (139) | 2.3 (6) | 170 |

- The image corruption kills the detector (noise sigma 12: 12/39 empty plans; blur 2.5 px: 2/39 and -19 points).
- Scene stress costs only -4 points and table_z -8 points.
- det_real_v2 was not trained with sensor noise or blur augmentation. Whether the judged/real cameras are that noisy
  is unknown, but the real-arm final will be. Augmenting the detector with noise and blur is the cheapest guard.
  This was measured with det_real_v2; det_real_v3 under stress was not run.

## 9. Reproduce

```sh
# event engine + weights (det_real_v2 = HF tng4480/kestrel-loop@eb4a01bc)
export RC_ENGINE=<pack>/reality-check-practice/engine RC_WEIGHTS_DIR=<kestrel-loop snapshot>
python tools/eval_suite_fastener.py build --validate                      # the pack (already committed)
RC_MODAL_CPU=1 modal run tools/eval_suite_modal.py --state truth --out T.json
RC_MODAL_CPU=1 modal run tools/eval_suite_modal.py --state truth-pplan --out P.json
RC_MODAL_GPU=L40S,A10G RC_MODAL_GPUS=2 modal run tools/eval_suite_modal.py --state perception --out C.json
python tools/eval_suite_fastener.py report --truth T.json --planner P.json --perception C.json --out notes/x.md
# any pack x seeds (v3, v4 wide): --pack configs/fastener_tasks_v3 --seeds 800-807 [--profile eval]
# PR #20 stress layer (needs teacher-stress merged): --stress 1.0 --perturb noise:1,blur:1,table_z:1
# one rep locally:
python tools/eval_suite_fastener.py run --state perception --tasks tr022_nut_pocket --limit 1
```

Cost: 12 episodes per L40S at about 1 min per wave. A 305-rep camera run costs about $1-2; truth runs cost cents.
