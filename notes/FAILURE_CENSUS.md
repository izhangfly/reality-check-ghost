# Failure census: main ce1f7b5 on hidden-like stand-ins (camera path)

Issue #56. Eval only: no policy change. Tool: `tools/failure_census.py` (pack builder + clusterer); episodes run
through `tools/eval_suite_modal.py` / `eval_suite_fastener.run_job` from PR #55 (judged-like package path, plan
snapshot mapped onto the true parts, full teacher event trace, end_reason, protective_stop).

## Setup

- Code under test: team main **ce1f7b5** (governor #42 + planner #40 + gate #44), unmodified.
- Detector: det_real_v2 (`weights-team`, the sub3 detector; same detector.pt md5 as kestrel-loop@eb4a01b).
- Engine: organiser pack 60b22ac (safety box on, 7pi/8 tool mount). Official per-joint limits (judge-like).
- State: `perception` (the shipping camera path: 3 cameras + goal image -> `ghost.perception` -> planner -> teacher).
- Tasks (A): 30 FRESH v4 stand-in packs from `tools/gen_standins.py` (origin/hidden-standins-v4), generator seeds
  30-59 (54 tasks each, every kit part and seat type, 1-3 goals, decoys, size references; feasibility-checked by
  the engine), ids renamed `c<seed>_<i>_<family>`, x episode seeds 3000-3003, 3/4 public profile + 1/4 the pack's
  wide profile (`eval`); plus the v3 pack (26 tasks) x seeds 3000-3007, public. 6688 jobs.
- Truth subset (B): 600 random jobs of A under `--state truth` (true parts and seats, engine goals, same teacher):
  labels each camera cluster PERCEPTION (truth succeeds) vs CONTROLLER (truth also fails).
- Hard scenes (C, second Modal account): PR #20 (teacher-stress) merged locally onto ce1f7b5 (not pushed),
  `--stress 1` (fixture +-6 cm / +-25 deg, tripods +-3 cm, up to 4 touching clutter parts, spawn jitter x2) and ONE
  perturbation axis per rep: noise sigma 6 / 12 (noise:0.5 / noise:1), blur 1.5 / 2.5 px (blur:0.6 / blur:1),
  table_z +-1 cm (table_z:1). Fresh v4 packs from generator seeds 60-79 x seeds 3100-3101 + v3 x 3100-3103.
- Raw rows: `results/census_cam_cpu.jsonl`, `census_cam_gpu.jsonl`, `census_truth.jsonl`, `census_hard_*.jsonl`
  (team server, /home/deploy/team/results).

## How to read the tables

- A failure = an unsuccessful episode, or a success below 0.6 x the reference points. Points lost = reference -
  points, reference = the truth-state points of the same job when it succeeded, else 100.
- Cluster = goal kind (first unmet goal) x part kit x end_reason x key teacher event (most diagnostic event of the
  episode, priority order in `EVENT_TAGS`) x perception-vs-truth at plan time (`ok`, `goal_missing`, `wrong_part`,
  `wrong_kit`, `wrong_seat`, `pos_err>25mm`, `dup_track`, `seat_err>8mm`, `noplan`). The fine table adds the
  perceived start pose and the last teacher phase.
- Truth label: share of the cluster's jobs (in the truth subset) that succeed under truth state.
- Owner: rule-based (`owner()`): Alex = M30 bolt, washer-on-bolt, stale-track, watchdog; Tejas G1 = small-part
  grasp, on-edge/leaning, bolt-through-washer, drop-regrasp, ordered/sort multi-goal, best-effort placement;
  Ian = perception (camera fails, truth succeeds), planner (goal missing / wrong seat at plan time), safety governor.
- Repro: `task sN` (+ `wide` = profile eval). Rerun one (pack rebuilt identically by `failure_census.py::packs`, same
  generator seeds): `modal run tools/eval_suite_modal.py --state perception --pack configs/census_v4 --tasks <task>
  --seeds <seed> --profile public|eval`.
- Stand-in caveat: the v4 generator samples every kit part uniformly, so small parts (M12/M16 washers, M12 nut)
  weigh more here than they may on the hidden set. Rank by your own prior on hidden-task content.

- Section C's "truth state" goal column is the BASE truth subset (no stressed truth run): read it as a reference.

## Summary (final, 28 Nov ~18:00 London; shards stopped early on the coordinator's call, tables use every row collected)

Numbers are stand-in (hidden-LIKE) data, not hidden-task scores. Every number below has its n in the tables.

1. **Small parts are a hard controller hole on main.** Goals on nut_m12, washer_m12, washer_m16 (tray) and washer_m20
   (over a hole / on a bolt) are met 0-10% on the camera path AND 0-7% under truth state. The teacher loops
   `grasp missed` -> `estimate suspect at the same spot` -> `round N` until the 1200-step limit (key event
   `grasp_miss`, 3+ misses). Episodes with any such goal: camera 9.7% success (n=1744), truth 6.7% (n=193). Owner: Tejas G1
   (small-part grasp; PR #43 teacher-small-parts is not in ce1f7b5) + Alex watchdog (stop looping and spend the time
   on the other goals: multi-goal tasks lose every goal queued behind a stuck small part).
2. **Without small-part goals, truth state is 98.3% (n=407) but the camera path is 54.4% (n=3442)** (section A2). The remaining loss is
   the camera path, ranked:
   - washer_m33 over a hole, `placed (own estimate; perception stale)`: the washer is released a few mm off
     (e.g. 7.4 mm), the teacher declares done on its own estimate and idles to the step limit. Truth succeeds on
     every twin. Owner: Alex (stale-track reset: re-verify and retry) + Ian (seat estimate).
   - bolt_m30x100 into bore_m30: `laid down for a re-grasp` loop on a lying/standing M30 (truth 98% met, camera
     14%). Owner: Alex (M30 lying bolt) with Ian (pose estimate of the lying M30).
   - nut_m30 / nut_m24 into hex pockets: `pocket_stall` and grasp misses with `wrong_kit` / `goal_missing` at plan
     time (the perceived nut kit or the goal binding is wrong). Owner: Ian (perception: nut size) and planner.
   - washer_m33 + bolt through washer (v4 through_* tasks): `wrong_seat` / `no_ik` at plan time, truth ok.
     Owner: planner (Ian) for the through-washer goal mapping; Tejas G1 for the insertion skill.
3. **Hard scenes (section C)** cut camera success from 39.4% (n=5186) to 24.9% (n=2016); noise sigma 12 is the worst axis (10.0%, n=259),
   blur 2.5 px and table_z +-1 cm next. The difference is perception at plan time: the plan-time part list matches
   truth in 18% of hard episodes vs 64% of base episodes (n=2016 vs 5186); `dup_track` (one part tracked twice)
   23% vs 6%, `goal_missing` 19% vs 9%, `wrong_kit` 20% vs 10%, `pos_err>25mm` 11% vs 5%. Clusters that grow most
   under stress: bolt_m16x50-in-hole grasp misses (x4.5 per episode), nut_m12 on-edge not flipped (x2.3), washer_m33
   over-hole grasp misses / goal missing (x2). Stress-only clusters (31, 6541 pts lost, each n<=9: goal_missing on single goals under
   noise/blur, small-washer drops): the hard quarter mostly amplifies the base clusters through perception.
   Owner: Ian (perception: de-duplicate tracks, robust kit sizing under noise/blur).
4. Protective stops are rare on main ce1f7b5 (18 of 5186 camera episodes): the governor works.
5. The hard/noise/blur shards are weight 0 in the newer HLS hidden score: section C is robustness context only.

## A. Base census: main ce1f7b5, camera path, hidden-like stand-ins

- camera episodes: 5186; success 2043/5186 (39.4%); mean points 40.0 [38.7, 41.3] (95% CI, n=5186)
- failures (unsuccessful or < 0.6 x reference points): 3143; points lost 303792 (58.6 per episode)
- end_reason: {'step_limit': 3125, 'success': 2043, 'protective_stop': 18}
- truth rows joined: 464 (truth success 324/464)

Factor breakdown:

| factor | n | success | mean pts |
|---|---|---|---|
| class=1goal | 1054 | 54.8% | 55.0 |
| class=1goal+decoy | 2058 | 56.9% | 56.8 |
| class=2goal-ordered | 501 | 12.6% | 13.6 |
| class=2goal-ordered+decoy | 264 | 12.9% | 13.7 |
| class=2goal-unordered | 255 | 21.6% | 22.5 |
| class=2goal-unordered+decoy | 392 | 18.9% | 19.6 |
| class=3goal-ordered | 241 | 6.2% | 9.5 |
| class=3goal-ordered+decoy | 26 | 11.5% | 13.8 |
| class=3goal-unordered | 294 | 12.2% | 15.7 |
| class=3goal-unordered+decoy | 101 | 12.9% | 14.9 |
| pack=v3 | 201 | 61.2% | 57.4 |
| pack=v4 | 4985 | 38.5% | 39.3 |
| profile=eval | 1608 | 40.2% | 40.6 |
| profile=public | 3578 | 39.0% | 39.7 |
| small_part_goal=no | 3442 | 54.4% | 54.3 |
| small_part_goal=yes | 1744 | 9.7% | 11.8 |

Goal-level met rate (worst first):

| goal kind | kit | goals (camera) | met (camera) | goals (truth state) | met (truth state) |
|---|---|---|---|---|---|
| tray | nut_m12 | 363 | 0% | 49 | 0% |
| tray | washer_m12 | 369 | 0% | 47 | 0% |
| washer_over_hole | washer_m20 | 321 | 0% | 35 | 0% |
| bolt_through_washer | bolt_m24x70 | 100 | 0% | 11 | 100% |
| bolt_through_washer | bolt_m16x50 | 88 | 0% | 8 | 0% |
| washer_on_bolt | washer_m16 | 89 | 0% | 5 | 0% |
| tray | washer_m16 | 404 | 5% | 43 | 0% |
| washer_on_bolt | washer_m20 | 96 | 9% | 14 | 0% |
| bolt_in_hole | bolt_m30x100 | 461 | 15% | 54 | 98% |
| bolt_through_washer | bolt_m30x100 | 102 | 21% | 13 | 85% |
| washer_over_hole | washer_m33 | 773 | 37% | 94 | 97% |
| washer_on_bolt | washer_m33 | 99 | 38% | 13 | 100% |
| nut_in_pocket | nut_m24 | 426 | 39% | 51 | 100% |
| nut_in_pocket | nut_m30 | 427 | 48% | 47 | 100% |
| nut_in_pocket | nut_m36 | 456 | 60% | 48 | 100% |
| tray | nut_m16 | 393 | 65% | 58 | 97% |
| tray | nut_m20 | 349 | 74% | 37 | 97% |
| bolt_in_hole | bolt_m24x70 | 477 | 74% | 49 | 100% |
| tray | nut_m30 | 167 | 75% | 18 | 100% |
| tray | washer_m20 | 245 | 78% | 23 | 70% |
| tray | bolt_m24x70 | 166 | 80% | 16 | 100% |
| tray | nut_m36 | 160 | 84% | 14 | 100% |
| bolt_in_hole | bolt_m16x50 | 449 | 85% | 58 | 100% |
| tray | nut_m24 | 153 | 86% | 19 | 100% |
| tray | bolt_m30x100 | 204 | 86% | 31 | 97% |
| tray_standing | bolt_m24x70 | 8 | 88% | 2 | 100% |
| tray_standing | bolt_m16x50 | 109 | 89% | 18 | 100% |
| tray | bolt_m16x50 | 178 | 94% | 18 | 100% |
| tray | washer_m33 | 191 | 96% | 18 | 100% |
| tray_standing | bolt_m30x100 | 99 | 98% | 10 | 100% |

### Top 10 clusters by points lost (goal kind x part kit x end_reason x key event; perception@plan as a column)

| # | goal kind | part | end_reason | key event | perception@plan (top) | n | pts lost | % of lost | truth label | last phase (top) | start pose | owner | repro (task seed) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | tray | washer_m16 | step_limit | grasp_miss | ok 198, pos_err>25mm 18 | 257 | 25004 | 8.2 | CONTROLLER (truth fails 23/23) | done 233, relook 8 | flat 256, ? 1 | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c31_10_tray_washer_m16 s3003 wide; c30_10_tray_washer_m16 s3000; c31_36_size_washer s3000 |
| 2 | tray | washer_m12 | step_limit | grasp_miss | ok 169, pos_err>25mm 20 | 236 | 23038 | 7.6 | CONTROLLER (truth fails 24/24) | done 208, approach 9 | flat 235, ? 1 | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c30_09_tray_washer_m12 s3001; c31_09_tray_washer_m12 s3002; c30_47_multi2o_3 s3000 |
| 3 | washer_over_hole | washer_m33 | step_limit | placed_stale | ok 130, wrong_seat 49 | 208 | 19839 | 6.5 | PERCEPTION (truth ok 19/19) | done 207, push 1 | flat 201, ? 7 | Alex (stale-track reset) | c34_19_over_washer_m33_bore_m16 s3001; cov_washer_over_bore_m30 s3000; c31_19_over_washer_m33_bore_m16 s3000 |
| 4 | tray | nut_m12 | step_limit | grasp_miss | ok 143, pos_err>25mm 16 | 190 | 18469 | 6.1 | CONTROLLER (truth fails 25/25) | done 148, close 12 | flat 187, on_edge 3 | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c31_03_tray_nut_m12 s3000; c32_03_tray_nut_m12 s3001; c39_03_tray_nut_m12 s3003 wide |
| 5 | bolt_in_hole | bolt_m30x100 | step_limit | regrasp_laydown | ok 136, pos_err>25mm 15 | 182 | 17550 | 5.8 | PERCEPTION (truth ok 19/19) | approach 50, laydown 32 | lying 101, standing 64 | Alex (M30 lying bolt) / Ian (perception) | c35_15_bore_bolt_m30x100 s3000; c41_15_bore_bolt_m30x100 s3003 wide; c47_41_multi2_4 s3003 wide |
| 6 | nut_in_pocket | nut_m30 | step_limit | pocket_stall | wrong_kit 76, goal_missing 12 | 98 | 9372 | 3.1 | PERCEPTION (truth ok 4/4) | done 66, approach 10 | flat 67, on_edge 30 | Ian (perception) | c37_17_hex_nut_m30 s3001; c54_34_size_nut s3001; c50_35_size_nut s3001 |
| 7 | washer_over_hole | washer_m20 | step_limit | placed_stale | ok 44, goal_missing 35 | 96 | 9215 | 3.0 | CONTROLLER (truth fails 8/8) | done 96 | flat 93, ? 3 | Alex (stale-track reset) | c30_22_over_washer_m20_bore_m16 s3003 wide; c33_22_over_washer_m20_bore_m16 s3003 wide; c41_22_over_washer_m20_bore_m16 s3003 wide |
| 8 | washer_on_bolt | washer_m16 | step_limit | grasp_miss | ok 68, dup_track 6 | 86 | 8592 | 2.8 | CONTROLLER (truth fails 3/3) | done 85, close 1 | flat 84, ? 2 | Alex (washer-on-bolt) | c30_26_onbolt_washer_m16_bolt_m1 s3002; c31_26_onbolt_washer_m16_bolt_m1 s3000; c47_26_onbolt_washer_m16_bolt_m1 s3003 wide |
| 9 | nut_in_pocket | nut_m24 | step_limit | pocket_stall | goal_missing 33, ok 33 | 91 | 8550 | 2.8 | PERCEPTION (truth ok 6/6) | done 36, approach 17 | flat 79, on_edge 11 | Ian (perception) | c33_16_hex_nut_m24 s3003 wide; c33_34_size_nut s3002; c34_34_size_nut s3000 |
| 10 | washer_on_bolt | washer_m20 | step_limit | grasp_miss | ok 45, wrong_kit 11 | 68 | 6758 | 2.2 | CONTROLLER (truth fails 9/9) | done 64, descend 3 | flat 63, ? 5 | Alex (washer-on-bolt) | c30_27_onbolt_washer_m20_bolt_m1 s3000; c43_27_onbolt_washer_m20_bolt_m1 s3003 wide; c35_27_onbolt_washer_m20_bolt_m1 s3000 |

### Fine clusters (top 20: + start pose x last phase x perception@plan)

| # | signature | n | pts lost | truth label | owner | repro |
|---|---|---|---|---|---|---|
| 1 | tray x washer x flat x step_limit x done x grasp_missx3+ x perc_ok x washer_m16 | 179 | 17411 | CONTROLLER (truth fails 18/18) | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c31_10_tray_washer_m16 s3003 wide; c30_10_tray_washer_m16 s3000; c31_36_size_washer s3000 |
| 2 | tray x washer x flat x step_limit x done x grasp_missx3+ x perc_ok x washer_m12 | 154 | 15019 | CONTROLLER (truth fails 16/16) | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c30_09_tray_washer_m12 s3001; c31_09_tray_washer_m12 s3002; c30_47_multi2o_3 s3000 |
| 3 | washer_over_hole x washer x flat x step_limit x done x placed_stale x perc_ok x washer_m33 | 129 | 12244 | PERCEPTION (truth ok 14/14) | Alex (stale-track reset) | c34_19_over_washer_m33_bore_m16 s3001; cov_washer_over_bore_m30 s3000; c31_19_over_washer_m33_bore_m16 s3000 |
| 4 | tray x nut x flat x step_limit x done x grasp_missx3+ x perc_ok x nut_m12 | 108 | 10515 | CONTROLLER (truth fails 15/15) | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c31_03_tray_nut_m12 s3000; c32_03_tray_nut_m12 s3001; c39_03_tray_nut_m12 s3003 wide |
| 5 | washer_on_bolt x washer x flat x step_limit x done x grasp_missx3+ x perc_ok x washer_m16 | 67 | 6695 | CONTROLLER (truth fails 2/2) | Alex (washer-on-bolt) | c30_26_onbolt_washer_m16_bolt_m1 s3002; c31_26_onbolt_washer_m16_bolt_m1 s3000; c47_26_onbolt_washer_m16_bolt_m1 s3003 wide |
| 6 | washer_over_hole x washer x flat x step_limit x done x placed_stale x wrong_seat x washer_m33 | 49 | 4736 | PERCEPTION (truth ok 4/4) | planner (Ian) | c52_24_through_bolt_m24x70_washe s3002; c48_24_through_bolt_m24x70_washe s3002; c30_24_through_bolt_m24x70_washe s3002 |
| 7 | washer_over_hole x washer x flat x step_limit x done x placed_stale x perc_ok x washer_m20 | 44 | 4212 | CONTROLLER (truth fails 3/3) | Alex (stale-track reset) | c30_22_over_washer_m20_bore_m16 s3003 wide; c33_22_over_washer_m20_bore_m16 s3003 wide; c41_22_over_washer_m20_bore_m16 s3003 wide |
| 8 | nut_in_pocket x nut x flat x step_limit x done x pocket_stall x wrong_kit x nut_m30 | 42 | 4024 | PERCEPTION (truth ok 3/3) | Ian (perception) | c37_17_hex_nut_m30 s3001; c54_34_size_nut s3001; c53_44_multi2o_0 s3003 wide |
| 9 | washer_on_bolt x washer x flat x step_limit x done x grasp_missx3+ x perc_ok x washer_m20 | 40 | 3974 | CONTROLLER (truth fails 4/4) | Alex (washer-on-bolt) | c30_27_onbolt_washer_m20_bolt_m1 s3000; c43_27_onbolt_washer_m20_bolt_m1 s3003 wide; c35_27_onbolt_washer_m20_bolt_m1 s3000 |
| 10 | washer_over_hole x washer x flat x step_limit x done x none x goal_missing x washer_m33 | 39 | 3898 | PERCEPTION (truth ok 7/7) | planner (Ian) | c45_19_over_washer_m33_bore_m16 s3001; c34_19_over_washer_m33_bore_m16 s3002; c44_19_over_washer_m33_bore_m16 s3001 |
| 11 | washer_over_hole x washer x flat x step_limit x done x none x goal_missing x washer_m20 | 34 | 3400 | CONTROLLER (truth fails 5/5) | Tejas G1 (best-effort placement) | c31_22_over_washer_m20_bore_m16 s3001; c32_22_over_washer_m20_bore_m16 s3000; c43_22_over_washer_m20_bore_m16 s3003 wide |
| 12 | washer_over_hole x washer x flat x step_limit x done x placed_stale x goal_missing x washer_m20 | 32 | 3099 | CONTROLLER (truth fails 4/4) | Alex (stale-track reset) | c41_43_multi2_6 s3003 wide; c59_23_through_bolt_m16x50_washe s3003 wide; c43_23_through_bolt_m16x50_washe s3003 wide |
| 13 | bolt_in_hole x bolt x lying x step_limit x approach x regrasp_laydown x perc_ok x bolt_m30x100 | 26 | 2518 | PERCEPTION (truth ok 1/1) | Alex (M30 lying bolt) / Ian (perception) | c41_15_bore_bolt_m30x100 s3003 wide; c47_41_multi2_4 s3003 wide; c59_33_size_bolt s3003 wide |
| 14 | washer_over_hole x washer x flat x step_limit x done x grasp_miss x perc_ok x washer_m20 | 26 | 2513 | CONTROLLER (truth fails 2/2) | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c36_22_over_washer_m20_bore_m16 s3000; c47_22_over_washer_m20_bore_m16 s3003 wide; c42_22_over_washer_m20_bore_m16 s3000 |
| 15 | nut_in_pocket x nut x flat x step_limit x done x grasp_missx3+ x perc_ok x nut_m24 | 23 | 2199 | PERCEPTION (truth ok 3/3) | Ian (perception) | c41_35_size_nut s3003 wide; c58_16_hex_nut_m24 s3003 wide; c40_16_hex_nut_m24 s3000 |
| 16 | tray x nut x flat x step_limit x done x grasp_missx3+ x perc_ok x nut_m16 | 22 | 2145 | MIXED (truth ok 2/3) | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c32_35_size_nut s3003 wide; c47_34_size_nut s3002; c57_04_tray_nut_m16 s3002 |
| 17 | tray x nut x flat x step_limit x done x on_edge_unflipped x perc_ok x nut_m12 | 20 | 1940 | CONTROLLER (truth fails 2/2) | Tejas G1 (on-edge/leaning pickup) | c30_03_tray_nut_m12 s3001; c42_03_tray_nut_m12 s3003 wide; c34_03_tray_nut_m12 s3003 wide |
| 18 | washer_over_hole x washer x flat x step_limit x done x no_ik x wrong_seat x washer_m33 | 20 | 1929 | PERCEPTION (truth ok 2/2) | planner (Ian) | c42_24_through_bolt_m24x70_washe s3001; c40_24_through_bolt_m24x70_washe s3003 wide; c56_24_through_bolt_m24x70_washe s3000 |
| 19 | washer_on_bolt x washer x flat x step_limit x done x grasp_missx3+ x perc_ok x washer_m33 | 19 | 1848 | PERCEPTION (truth ok 1/1) | Ian (perception) | c49_28_onbolt_washer_m33_bolt_m3 s3003 wide; c37_28_onbolt_washer_m33_bolt_m3 s3003 wide; c33_28_onbolt_washer_m33_bolt_m3 s3001 |
| 20 | bolt_in_hole x bolt x lying x step_limit x done x placed_stale x perc_ok x bolt_m30x100 | 19 | 1754 | PERCEPTION (truth ok 3/3) | Alex (stale-track reset) | c37_33_size_bolt s3002; c39_47_multi2o_3 s3002; c49_15_bore_bolt_m30x100 s3003 wide |

## A2. Base census WITHOUT small-part goals (nut_m12, washer_m12/m16/m20): the camera-path clusters

- camera episodes: 3442; success 1873/3442 (54.4%); mean points 54.3 [52.7, 55.9] (95% CI, n=3442)
- failures (unsuccessful or < 0.6 x reference points): 1569; points lost 150395 (43.7 per episode)
- end_reason: {'success': 1873, 'step_limit': 1554, 'protective_stop': 15}
- truth rows joined: 321 (truth success 315/321)

Factor breakdown:

| factor | n | success | mean pts |
|---|---|---|---|
| class=1goal | 766 | 69.5% | 69.5 |
| class=1goal+decoy | 1616 | 68.8% | 68.2 |
| class=2goal-ordered | 295 | 16.6% | 17.4 |
| class=2goal-ordered+decoy | 121 | 24.8% | 24.2 |
| class=2goal-unordered | 98 | 39.8% | 37.5 |
| class=2goal-unordered+decoy | 157 | 36.9% | 34.0 |
| class=3goal-ordered | 137 | 10.9% | 13.3 |
| class=3goal-ordered+decoy | 21 | 14.3% | 16.3 |
| class=3goal-unordered | 172 | 15.7% | 18.6 |
| class=3goal-unordered+decoy | 59 | 13.6% | 16.1 |
| pack=v3 | 201 | 61.2% | 57.4 |
| pack=v4 | 3241 | 54.0% | 54.1 |
| profile=eval | 1040 | 56.7% | 56.4 |
| profile=public | 2402 | 53.4% | 53.4 |
| small_part_goal=no | 3442 | 54.4% | 54.3 |

Goal-level met rate (worst first):

| goal kind | kit | goals (camera) | met (camera) | goals (truth state) | met (truth state) |
|---|---|---|---|---|---|
| bolt_through_washer | bolt_m24x70 | 100 | 0% | 11 | 100% |
| bolt_in_hole | bolt_m30x100 | 365 | 16% | 54 | 98% |
| bolt_through_washer | bolt_m30x100 | 102 | 21% | 13 | 85% |
| washer_over_hole | washer_m33 | 660 | 38% | 94 | 97% |
| washer_on_bolt | washer_m33 | 99 | 38% | 13 | 100% |
| nut_in_pocket | nut_m24 | 353 | 39% | 51 | 100% |
| nut_in_pocket | nut_m30 | 338 | 44% | 47 | 100% |
| tray | nut_m16 | 288 | 58% | 58 | 97% |
| nut_in_pocket | nut_m36 | 367 | 61% | 48 | 100% |
| bolt_in_hole | bolt_m24x70 | 388 | 73% | 49 | 100% |
| tray | nut_m30 | 144 | 74% | 18 | 100% |
| tray | nut_m20 | 242 | 75% | 37 | 97% |
| tray | bolt_m24x70 | 139 | 80% | 16 | 100% |
| bolt_in_hole | bolt_m16x50 | 345 | 83% | 58 | 100% |
| tray | nut_m24 | 135 | 84% | 19 | 100% |
| tray | nut_m36 | 142 | 85% | 14 | 100% |
| tray | bolt_m30x100 | 164 | 85% | 31 | 97% |
| tray_standing | bolt_m24x70 | 8 | 88% | 2 | 100% |
| tray_standing | bolt_m16x50 | 109 | 89% | 18 | 100% |
| tray | bolt_m16x50 | 138 | 95% | 18 | 100% |
| tray | washer_m33 | 166 | 98% | 18 | 100% |
| tray_standing | bolt_m30x100 | 99 | 98% | 10 | 100% |

### Top 10 clusters by points lost (goal kind x part kit x end_reason x key event; perception@plan as a column)

| # | goal kind | part | end_reason | key event | perception@plan (top) | n | pts lost | % of lost | truth label | last phase (top) | start pose | owner | repro (task seed) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | washer_over_hole | washer_m33 | step_limit | placed_stale | ok 124, wrong_seat 48 | 195 | 18603 | 12.4 | PERCEPTION (truth ok 19/19) | done 194, push 1 | flat 188, ? 7 | Alex (stale-track reset) | c34_19_over_washer_m33_bore_m16 s3001; cov_washer_over_bore_m30 s3000; c31_19_over_washer_m33_bore_m16 s3000 |
| 2 | bolt_in_hole | bolt_m30x100 | step_limit | regrasp_laydown | ok 116, pos_err>25mm 12 | 149 | 14325 | 9.5 | PERCEPTION (truth ok 18/18) | approach 43, laydown 25 | lying 80, standing 55 | Alex (M30 lying bolt) / Ian (perception) | c35_15_bore_bolt_m30x100 s3000; c41_15_bore_bolt_m30x100 s3003 wide; c59_33_size_bolt s3003 wide |
| 3 | nut_in_pocket | nut_m24 | step_limit | pocket_stall | goal_missing 32, ok 29 | 86 | 8062 | 5.4 | PERCEPTION (truth ok 6/6) | done 33, approach 16 | flat 74, on_edge 11 | Ian (perception) | c33_16_hex_nut_m24 s3003 wide; c33_34_size_nut s3002; c34_34_size_nut s3000 |
| 4 | nut_in_pocket | nut_m30 | step_limit | pocket_stall | wrong_kit 65, goal_missing 9 | 84 | 8035 | 5.3 | PERCEPTION (truth ok 4/4) | done 59, approach 7 | flat 60, on_edge 23 | Ian (perception) | c37_17_hex_nut_m30 s3001; c54_34_size_nut s3001; c50_35_size_nut s3001 |
| 5 | washer_over_hole | washer_m33 | step_limit | no_ik | wrong_seat 22, ok 16 | 47 | 4512 | 3.0 | PERCEPTION (truth ok 5/5) | done 35, descend 5 | flat 47 | Ian (perception) | c42_24_through_bolt_m24x70_washe s3001; c40_24_through_bolt_m24x70_washe s3003 wide; c56_24_through_bolt_m24x70_washe s3000 |
| 6 | washer_over_hole | washer_m33 | step_limit | regrasp_laydown | ok 25, wrong_seat 7 | 45 | 4357 | 2.9 | PERCEPTION (truth ok 5/7) | approach 11, verify 10 | flat 45 | Ian (perception) | c31_50_multi3_1 s3001; c35_25_through_bolt_m30x100_wash s3003 wide; c30_24_through_bolt_m24x70_washe s3003 wide |
| 7 | washer_over_hole | washer_m33 | step_limit | none | goal_missing 41 | 41 | 4098 | 2.7 | PERCEPTION (truth ok 7/7) | done 41 | flat 39, ? 2 | planner (Ian) | c45_19_over_washer_m33_bore_m16 s3001; c34_19_over_washer_m33_bore_m16 s3002; c44_19_over_washer_m33_bore_m16 s3001 |
| 8 | bolt_in_hole | bolt_m30x100 | step_limit | placed_stale | ok 29, dup_track 6 | 44 | 4091 | 2.7 | PERCEPTION (truth ok 4/4) | done 44 | lying 25, standing 13 | Alex (stale-track reset) | c56_15_bore_bolt_m30x100 s3002; c30_15_bore_bolt_m30x100 s3000; c56_53_multi3o_1 s3003 wide |
| 9 | tray | nut_m16 | step_limit | grasp_miss | ok 26, goal_missing 5 | 40 | 3846 | 2.6 | PERCEPTION (truth ok 5/6) | done 35, relook 2 | flat 38, lying 1 | Ian (perception) | c32_35_size_nut s3003 wide; c47_34_size_nut s3002; c57_04_tray_nut_m16 s3002 |
| 10 | nut_in_pocket | nut_m24 | step_limit | grasp_miss | ok 27, goal_missing 4 | 38 | 3659 | 2.4 | PERCEPTION (truth ok 4/4) | done 33, approach 2 | flat 33, on_edge 4 | Ian (perception) | c41_35_size_nut s3003 wide; c58_16_hex_nut_m24 s3003 wide; c40_16_hex_nut_m24 s3000 |

### Fine clusters (top 20: + start pose x last phase x perception@plan)

| # | signature | n | pts lost | truth label | owner | repro |
|---|---|---|---|---|---|---|
| 1 | washer_over_hole x washer x flat x step_limit x done x placed_stale x perc_ok x washer_m33 | 123 | 11690 | PERCEPTION (truth ok 14/14) | Alex (stale-track reset) | c34_19_over_washer_m33_bore_m16 s3001; cov_washer_over_bore_m30 s3000; c31_19_over_washer_m33_bore_m16 s3000 |
| 2 | washer_over_hole x washer x flat x step_limit x done x placed_stale x wrong_seat x washer_m33 | 48 | 4647 | PERCEPTION (truth ok 4/4) | planner (Ian) | c52_24_through_bolt_m24x70_washe s3002; c48_24_through_bolt_m24x70_washe s3002; c30_24_through_bolt_m24x70_washe s3002 |
| 3 | washer_over_hole x washer x flat x step_limit x done x none x goal_missing x washer_m33 | 39 | 3898 | PERCEPTION (truth ok 7/7) | planner (Ian) | c45_19_over_washer_m33_bore_m16 s3001; c34_19_over_washer_m33_bore_m16 s3002; c44_19_over_washer_m33_bore_m16 s3001 |
| 4 | nut_in_pocket x nut x flat x step_limit x done x pocket_stall x wrong_kit x nut_m30 | 39 | 3732 | PERCEPTION (truth ok 3/3) | Ian (perception) | c37_17_hex_nut_m30 s3001; c54_34_size_nut s3001; c34_17_hex_nut_m30 s3003 wide |
| 5 | bolt_in_hole x bolt x lying x step_limit x approach x regrasp_laydown x perc_ok x bolt_m30x100 | 23 | 2218 | PERCEPTION (truth ok 1/1) | Alex (M30 lying bolt) / Ian (perception) | c41_15_bore_bolt_m30x100 s3003 wide; c59_33_size_bolt s3003 wide; c55_41_multi2_4 s3003 wide |
| 6 | tray x nut x flat x step_limit x done x grasp_missx3+ x perc_ok x nut_m16 | 21 | 2048 | PERCEPTION (truth ok 2/2) | Ian (perception) | c32_35_size_nut s3003 wide; c47_34_size_nut s3002; c57_04_tray_nut_m16 s3002 |
| 7 | washer_over_hole x washer x flat x step_limit x done x no_ik x wrong_seat x washer_m33 | 20 | 1929 | PERCEPTION (truth ok 2/2) | planner (Ian) | c42_24_through_bolt_m24x70_washe s3001; c40_24_through_bolt_m24x70_washe s3003 wide; c56_24_through_bolt_m24x70_washe s3000 |
| 8 | nut_in_pocket x nut x flat x step_limit x done x grasp_missx3+ x perc_ok x nut_m24 | 20 | 1907 | PERCEPTION (truth ok 3/3) | Ian (perception) | c41_35_size_nut s3003 wide; c58_16_hex_nut_m24 s3003 wide; c40_16_hex_nut_m24 s3000 |
| 9 | washer_on_bolt x washer x flat x step_limit x done x grasp_missx3+ x perc_ok x washer_m33 | 19 | 1848 | PERCEPTION (truth ok 1/1) | Ian (perception) | c49_28_onbolt_washer_m33_bolt_m3 s3003 wide; c37_28_onbolt_washer_m33_bolt_m3 s3003 wide; c33_28_onbolt_washer_m33_bolt_m3 s3001 |
| 10 | bolt_in_hole x bolt x lying x step_limit x done x placed_stale x perc_ok x bolt_m30x100 | 18 | 1663 | PERCEPTION (truth ok 3/3) | Alex (stale-track reset) | c37_33_size_bolt s3002; c39_47_multi2o_3 s3002; c49_15_bore_bolt_m30x100 s3003 wide |
| 11 | nut_in_pocket x nut x flat x step_limit x done x pocket_stall x wrong_kit x nut_m36 | 15 | 1412 | PERCEPTION (truth ok 1/1) | Ian (perception) | c30_18_hex_nut_m36 s3000; c53_18_hex_nut_m36 s3003 wide; c39_34_size_nut s3002 |
| 12 | nut_in_pocket x nut x flat x step_limit x done x placed_stale x perc_ok x nut_m24 | 14 | 1317 | unknown (no truth row) | Alex (stale-track reset) | c45_16_hex_nut_m24 s3001; c56_16_hex_nut_m24 s3001; c48_16_hex_nut_m24 s3001 |
| 13 | nut_in_pocket x nut x on_edge x step_limit x done x pocket_stall x wrong_kit x nut_m30 | 13 | 1245 | PERCEPTION (truth ok 1/1) | Ian (perception) | c50_35_size_nut s3001; c54_34_size_nut s3003 wide; c37_17_hex_nut_m30 s3002 |
| 14 | nut_in_pocket x nut x flat x step_limit x done x pocket_stall x goal_missing x nut_m24 | 13 | 1220 | PERCEPTION (truth ok 2/2) | planner (Ian) | c49_32_sort_nuts s3003 wide; c43_32_sort_nuts s3002; c47_32_sort_nuts s3001 |
| 15 | washer_on_bolt x washer x flat x step_limit x done x none x goal_missing x washer_m33 | 11 | 1087 | PERCEPTION (truth ok 3/3) | planner (Ian) | c51_28_onbolt_washer_m33_bolt_m3 s3001; c37_28_onbolt_washer_m33_bolt_m3 s3000; c40_28_onbolt_washer_m33_bolt_m3 s3000 |
| 16 | bolt_in_hole x bolt x standing x step_limit x laydown x regrasp_laydown x perc_ok x bolt_m30x100 | 11 | 1077 | PERCEPTION (truth ok 2/2) | Alex (M30 lying bolt) / Ian (perception) | c45_15_bore_bolt_m30x100 s3001; cov_bolt_m30_hole s3002; c44_15_bore_bolt_m30x100 s3001 |
| 17 | washer_over_hole x washer x flat x step_limit x done x no_ik x perc_ok x washer_m33 | 11 | 1038 | PERCEPTION (truth ok 2/2) | Ian (perception) | c30_24_through_bolt_m24x70_washe s3001; c44_24_through_bolt_m24x70_washe s3000; c37_24_through_bolt_m24x70_washe s3000 |
| 18 | bolt_in_hole x bolt x lying x step_limit x laydown x regrasp_laydown x perc_ok x bolt_m30x100 | 10 | 970 | PERCEPTION (truth ok 2/2) | Alex (M30 lying bolt) / Ian (perception) | c35_15_bore_bolt_m30x100 s3000; c59_15_bore_bolt_m30x100 s3003 wide; c32_15_bore_bolt_m30x100 s3000 |
| 19 | bolt_in_hole x bolt x standing x step_limit x done x placed_stale x perc_ok x bolt_m30x100 | 10 | 903 | PERCEPTION (truth ok 1/1) | Alex (stale-track reset) | c55_15_bore_bolt_m30x100 s3001; c55_33_size_bolt s3000; c41_46_multi2o_2 s3003 wide |
| 20 | tray x nut x flat x step_limit x done x on_edge_unflipped x perc_ok x nut_m16 | 9 | 882 | unknown (no truth row) | Tejas G1 (on-edge/leaning pickup) | c38_04_tray_nut_m16 s3003 wide; c32_04_tray_nut_m16 s3002; c32_35_size_nut s3000 |

## B. Truth-state subset (600 random jobs of A): controller-only failures

- camera episodes: 600; success 413/600 (68.8%); mean points 66.9 [63.4, 70.4] (95% CI, n=600)
- failures (unsuccessful or < 0.6 x reference points): 187; points lost 18002 (30.0 per episode)
- end_reason: {'success': 413, 'step_limit': 187}
- truth rows joined: 0 (truth success 0/0)

Factor breakdown:

| factor | n | success | mean pts |
|---|---|---|---|
| class=1goal | 115 | 76.5% | 76.3 |
| class=1goal+decoy | 227 | 83.3% | 84.5 |
| class=2goal-ordered | 69 | 59.4% | 51.6 |
| class=2goal-ordered+decoy | 31 | 54.8% | 49.4 |
| class=2goal-unordered | 42 | 45.2% | 43.8 |
| class=2goal-unordered+decoy | 53 | 37.7% | 36.2 |
| class=3goal-ordered | 25 | 52.0% | 43.4 |
| class=3goal-ordered+decoy | 3 | 100.0% | 78.8 |
| class=3goal-unordered | 23 | 69.6% | 59.4 |
| class=3goal-unordered+decoy | 12 | 58.3% | 53.1 |
| pack=v3 | 27 | 100.0% | 94.8 |
| pack=v4 | 573 | 67.4% | 65.6 |
| profile=eval | 150 | 70.7% | 68.2 |
| profile=public | 450 | 68.2% | 66.4 |
| small_part_goal=no | 407 | 98.3% | 93.6 |
| small_part_goal=yes | 193 | 6.7% | 10.6 |

Goal-level met rate (worst first):

| goal kind | kit | goals (camera) | met (camera) | goals (truth state) | met (truth state) |
|---|---|---|---|---|---|
| tray | washer_m16 | 43 | 0% | 0 | - |
| tray | nut_m12 | 49 | 0% | 0 | - |
| washer_over_hole | washer_m20 | 35 | 0% | 0 | - |
| bolt_through_washer | bolt_m16x50 | 8 | 0% | 0 | - |
| washer_on_bolt | washer_m20 | 14 | 0% | 0 | - |
| tray | washer_m12 | 47 | 0% | 0 | - |
| washer_on_bolt | washer_m16 | 5 | 0% | 0 | - |
| tray | washer_m20 | 23 | 70% | 0 | - |
| bolt_through_washer | bolt_m30x100 | 13 | 85% | 0 | - |
| tray | nut_m16 | 58 | 97% | 0 | - |
| tray | bolt_m30x100 | 31 | 97% | 0 | - |
| washer_over_hole | washer_m33 | 94 | 97% | 0 | - |
| tray | nut_m20 | 37 | 97% | 0 | - |
| bolt_in_hole | bolt_m30x100 | 54 | 98% | 0 | - |
| nut_in_pocket | nut_m30 | 47 | 100% | 0 | - |
| washer_on_bolt | washer_m33 | 13 | 100% | 0 | - |
| nut_in_pocket | nut_m24 | 51 | 100% | 0 | - |
| nut_in_pocket | nut_m36 | 48 | 100% | 0 | - |
| tray | nut_m30 | 18 | 100% | 0 | - |
| bolt_through_washer | bolt_m24x70 | 11 | 100% | 0 | - |
| tray | nut_m24 | 19 | 100% | 0 | - |
| bolt_in_hole | bolt_m24x70 | 49 | 100% | 0 | - |
| tray_standing | bolt_m30x100 | 10 | 100% | 0 | - |
| tray | nut_m36 | 14 | 100% | 0 | - |
| tray_standing | bolt_m24x70 | 2 | 100% | 0 | - |
| bolt_in_hole | bolt_m16x50 | 58 | 100% | 0 | - |
| tray_standing | bolt_m16x50 | 18 | 100% | 0 | - |
| tray | washer_m33 | 18 | 100% | 0 | - |
| tray | bolt_m24x70 | 16 | 100% | 0 | - |
| tray | bolt_m16x50 | 18 | 100% | 0 | - |

### Top 10 clusters by points lost (goal kind x part kit x end_reason x key event; perception@plan as a column)

| # | goal kind | part | end_reason | key event | perception@plan (top) | n | pts lost | % of lost | truth label | last phase (top) | start pose | owner | repro (task seed) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | tray | washer_m12 | step_limit | grasp_miss | noplan 39 | 39 | 3751 | 20.8 | unknown (no truth row) | done 37, relook 1 | ? 39 | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c57_36_size_washer s3002; c53_09_tray_washer_m12 s3000; c37_09_tray_washer_m12 s3003 wide |
| 2 | tray | washer_m16 | step_limit | grasp_miss | noplan 38 | 38 | 3658 | 20.3 | unknown (no truth row) | done 33, relook 2 | ? 38 | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c50_10_tray_washer_m16 s3002; c48_36_size_washer s3003 wide; c32_10_tray_washer_m16 s3003 wide |
| 3 | tray | nut_m12 | step_limit | grasp_miss | noplan 23 | 23 | 2196 | 12.2 | unknown (no truth row) | done 15, approach 4 | ? 23 | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c48_03_tray_nut_m12 s3003 wide; c30_03_tray_nut_m12 s3000; c53_03_tray_nut_m12 s3003 wide |
| 4 | washer_over_hole | washer_m20 | step_limit | placed_stale | noplan 18 | 18 | 1718 | 9.5 | unknown (no truth row) | done 18 | ? 18 | Alex (stale-track reset) | c43_22_over_washer_m20_bore_m16 s3002; c38_22_over_washer_m20_bore_m16 s3000; c55_22_over_washer_m20_bore_m16 s3001 |
| 5 | tray | nut_m12 | step_limit | on_edge_unflipped | noplan 13 | 13 | 1233 | 6.9 | unknown (no truth row) | done 13 | ? 13 | Tejas G1 (on-edge/leaning pickup) | c33_03_tray_nut_m12 s3001; c36_03_tray_nut_m12 s3003 wide; c47_45_multi2o_1 s3000 |
| 6 | washer_over_hole | washer_m20 | step_limit | grasp_miss | noplan 11 | 11 | 1061 | 5.9 | unknown (no truth row) | done 11 | ? 11 | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c32_22_over_washer_m20_bore_m16 s3003 wide; c49_45_multi2o_1 s3000; c48_42_multi2_5 s3002 |
| 7 | washer_on_bolt | washer_m20 | step_limit | grasp_miss | noplan 9 | 9 | 900 | 5.0 | unknown (no truth row) | descend 6, done 2 | ? 9 | Alex (washer-on-bolt) | c41_27_onbolt_washer_m20_bolt_m1 s3000; c39_27_onbolt_washer_m20_bolt_m1 s3000; c57_27_onbolt_washer_m20_bolt_m1 s3003 wide |
| 8 | washer_on_bolt | washer_m16 | step_limit | grasp_miss | noplan 5 | 5 | 500 | 2.8 | unknown (no truth row) | done 5 | ? 5 | Alex (washer-on-bolt) | c50_26_onbolt_washer_m16_bolt_m1 s3002; c31_26_onbolt_washer_m16_bolt_m1 s3002; c56_26_onbolt_washer_m16_bolt_m1 s3002 |
| 9 | washer_on_bolt | washer_m20 | step_limit | shank_stall | noplan 5 | 5 | 500 | 2.8 | unknown (no truth row) | centre 2, descend 1 | ? 5 | Alex (washer-on-bolt) | c39_27_onbolt_washer_m20_bolt_m1 s3003 wide; c34_27_onbolt_washer_m20_bolt_m1 s3002; c50_27_onbolt_washer_m20_bolt_m1 s3000 |
| 10 | tray | washer_m20 | step_limit | placed_stale | noplan 4 | 4 | 374 | 2.1 | unknown (no truth row) | done 4 | ? 4 | Alex (stale-track reset) | c37_11_tray_washer_m20 s3003 wide; c57_11_tray_washer_m20 s3000; c30_46_multi2o_2 s3002 |

### Fine clusters (top 20: + start pose x last phase x perception@plan)

| # | signature | n | pts lost | truth label | owner | repro |
|---|---|---|---|---|---|---|
| 1 | tray x washer x ? x step_limit x done x grasp_missx3+ x noplan x washer_m12 | 37 | 3556 | unknown (no truth row) | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c57_36_size_washer s3002; c53_09_tray_washer_m12 s3000; c37_09_tray_washer_m12 s3003 wide |
| 2 | tray x washer x ? x step_limit x done x grasp_missx3+ x noplan x washer_m16 | 33 | 3163 | unknown (no truth row) | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c50_10_tray_washer_m16 s3002; c48_36_size_washer s3003 wide; c32_10_tray_washer_m16 s3003 wide |
| 3 | washer_over_hole x washer x ? x step_limit x done x placed_stale x noplan x washer_m20 | 18 | 1718 | unknown (no truth row) | Alex (stale-track reset) | c43_22_over_washer_m20_bore_m16 s3002; c38_22_over_washer_m20_bore_m16 s3000; c55_22_over_washer_m20_bore_m16 s3001 |
| 4 | tray x nut x ? x step_limit x done x grasp_missx3+ x noplan x nut_m12 | 15 | 1436 | unknown (no truth row) | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c48_03_tray_nut_m12 s3003 wide; c30_03_tray_nut_m12 s3000; c53_03_tray_nut_m12 s3003 wide |
| 5 | tray x nut x ? x step_limit x done x on_edge_unflipped x noplan x nut_m12 | 13 | 1233 | unknown (no truth row) | Tejas G1 (on-edge/leaning pickup) | c33_03_tray_nut_m12 s3001; c36_03_tray_nut_m12 s3003 wide; c47_45_multi2o_1 s3000 |
| 6 | washer_over_hole x washer x ? x step_limit x done x grasp_miss x noplan x washer_m20 | 9 | 864 | unknown (no truth row) | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c32_22_over_washer_m20_bore_m16 s3003 wide; c33_23_through_bolt_m16x50_washe s3002; c41_22_over_washer_m20_bore_m16 s3002 |
| 7 | washer_on_bolt x washer x ? x step_limit x descend x grasp_missx3+ x noplan x washer_m20 | 5 | 500 | unknown (no truth row) | Alex (washer-on-bolt) | c41_27_onbolt_washer_m20_bolt_m1 s3000; c39_27_onbolt_washer_m20_bolt_m1 s3000; c57_27_onbolt_washer_m20_bolt_m1 s3003 wide |
| 8 | washer_on_bolt x washer x ? x step_limit x done x grasp_missx3+ x noplan x washer_m16 | 5 | 500 | unknown (no truth row) | Alex (washer-on-bolt) | c50_26_onbolt_washer_m16_bolt_m1 s3002; c31_26_onbolt_washer_m16_bolt_m1 s3002; c56_26_onbolt_washer_m16_bolt_m1 s3002 |
| 9 | tray x nut x ? x step_limit x approach x grasp_missx3+ x noplan x nut_m12 | 4 | 377 | unknown (no truth row) | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c42_48_multi2o_4 s3003 wide; c41_41_multi2_4 s3001; c33_43_multi2_6 s3000 |
| 10 | tray x washer x ? x step_limit x done x placed_stale x noplan x washer_m20 | 4 | 374 | unknown (no truth row) | Alex (stale-track reset) | c37_11_tray_washer_m20 s3003 wide; c57_11_tray_washer_m20 s3000; c30_46_multi2o_2 s3002 |
| 11 | tray x nut x ? x step_limit x descend x grasp_missx3+ x noplan x nut_m12 | 3 | 282 | unknown (no truth row) | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c52_41_multi2_4 s3000; c50_43_multi2_6 s3002; c40_49_multi3_0 s3000 |
| 12 | tray x washer x ? x step_limit x relook x grasp_missx3+ x noplan x washer_m16 | 2 | 200 | unknown (no truth row) | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c32_43_multi2_6 s3000; c55_45_multi2o_1 s3001 |
| 13 | washer_on_bolt x washer x ? x step_limit x centre x shank_stall x noplan x washer_m20 | 2 | 200 | unknown (no truth row) | Alex (washer-on-bolt) | c39_27_onbolt_washer_m20_bolt_m1 s3003 wide; c34_27_onbolt_washer_m20_bolt_m1 s3002 |
| 14 | washer_on_bolt x washer x ? x step_limit x done x grasp_missx3+ x noplan x washer_m20 | 2 | 200 | unknown (no truth row) | Alex (washer-on-bolt) | c46_27_onbolt_washer_m20_bolt_m1 s3003 wide; c32_27_onbolt_washer_m20_bolt_m1 s3003 wide |
| 15 | tray x nut x ? x step_limit x done x on_edge_unflipped x noplan x nut_m16 | 2 | 200 | unknown (no truth row) | Tejas G1 (on-edge/leaning pickup) | c37_04_tray_nut_m16 s3001; c32_35_size_nut s3001 |
| 16 | washer_over_hole x washer x ? x step_limit x done x grasp_missx3+ x noplan x washer_m20 | 2 | 197 | unknown (no truth row) | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c49_45_multi2o_1 s3000; c48_42_multi2_5 s3002 |
| 17 | tray x washer x ? x step_limit x descend x grasp_missx3+ x noplan x washer_m16 | 2 | 195 | unknown (no truth row) | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c32_43_multi2_6 s3002; c54_49_multi3_0 s3002 |
| 18 | washer_over_hole x washer x ? x step_limit x done x placed_stale x noplan x washer_m33 | 2 | 195 | unknown (no truth row) | Alex (stale-track reset) | c31_25_through_bolt_m30x100_wash s3000; c30_25_through_bolt_m30x100_wash s3001 |
| 19 | tray x nut x ? x step_limit x descend x regrasp_laydown x noplan x nut_m12 | 2 | 194 | unknown (no truth row) | Tejas G1 (drop-regrasp) | c52_53_multi3o_1 s3003 wide; c42_53_multi3o_1 s3000 |
| 20 | tray x nut x ? x step_limit x descend x dropped x noplan x nut_m12 | 2 | 189 | unknown (no truth row) | Tejas G1 (drop-regrasp) | c35_48_multi2o_4 s3003 wide; c59_37_multi2_0 s3003 wide |

## C. Hard-scene census: --stress 1 + one perturbation axis per rep (PR #20 merged locally)

- camera episodes: 2016; success 502/2016 (24.9%); mean points 25.3 [23.5, 27.1] (95% CI, n=2016)
- failures (unsuccessful or < 0.6 x reference points): 1514; points lost 148425 (73.6 per episode)
- end_reason: {'step_limit': 1505, 'success': 502, 'protective_stop': 9}
- truth rows joined: 0 (truth success 0/0)

Factor breakdown:

| factor | n | success | mean pts |
|---|---|---|---|
| class=1goal | 286 | 31.1% | 31.3 |
| class=1goal+decoy | 918 | 38.7% | 38.1 |
| class=2goal-ordered | 162 | 6.2% | 7.5 |
| class=2goal-ordered+decoy | 135 | 4.4% | 6.4 |
| class=2goal-unordered | 89 | 12.4% | 13.5 |
| class=2goal-unordered+decoy | 166 | 13.3% | 13.4 |
| class=3goal-ordered | 81 | 3.7% | 5.8 |
| class=3goal-ordered+decoy | 21 | 4.8% | 6.4 |
| class=3goal-unordered | 95 | 2.1% | 5.7 |
| class=3goal-unordered+decoy | 63 | 4.8% | 7.9 |
| pack=v3 | 62 | 43.5% | 41.1 |
| pack=v4 | 1954 | 24.3% | 24.8 |
| perturb=blur:0.6 | 453 | 28.7% | 29.2 |
| perturb=blur:1 | 453 | 24.7% | 25.1 |
| perturb=noise:0.5 | 399 | 27.6% | 27.8 |
| perturb=noise:1 | 259 | 10.0% | 10.5 |
| perturb=table_z:1 | 452 | 27.4% | 27.9 |
| profile=public | 2016 | 24.9% | 25.3 |
| small_part_goal=no | 1321 | 34.8% | 34.5 |
| small_part_goal=yes | 695 | 6.0% | 7.9 |

Goal-level met rate (worst first):

| goal kind | kit | goals (camera) | met (camera) | goals (truth state) | met (truth state) |
|---|---|---|---|---|---|
| washer_over_hole | washer_m20 | 127 | 0% | 35 | 0% |
| bolt_through_washer | bolt_m16x50 | 37 | 0% | 8 | 0% |
| tray | nut_m12 | 151 | 0% | 49 | 0% |
| tray | washer_m12 | 148 | 0% | 47 | 0% |
| bolt_through_washer | bolt_m24x70 | 37 | 0% | 11 | 100% |
| washer_on_bolt | washer_m16 | 36 | 0% | 5 | 0% |
| washer_on_bolt | washer_m20 | 36 | 3% | 14 | 0% |
| bolt_in_hole | bolt_m30x100 | 197 | 4% | 54 | 98% |
| bolt_through_washer | bolt_m30x100 | 38 | 5% | 13 | 85% |
| tray | washer_m16 | 165 | 10% | 43 | 0% |
| washer_over_hole | washer_m33 | 259 | 18% | 94 | 97% |
| nut_in_pocket | nut_m30 | 184 | 22% | 47 | 100% |
| nut_in_pocket | nut_m36 | 148 | 26% | 48 | 100% |
| washer_on_bolt | washer_m33 | 40 | 28% | 13 | 100% |
| nut_in_pocket | nut_m24 | 160 | 34% | 51 | 100% |
| tray | nut_m16 | 147 | 37% | 58 | 97% |
| bolt_in_hole | bolt_m24x70 | 176 | 39% | 49 | 100% |
| bolt_in_hole | bolt_m16x50 | 174 | 40% | 58 | 100% |
| tray | nut_m20 | 147 | 51% | 37 | 97% |
| tray | washer_m20 | 121 | 54% | 23 | 70% |
| tray | nut_m30 | 65 | 54% | 18 | 100% |
| tray_standing | bolt_m16x50 | 38 | 55% | 18 | 100% |
| tray | nut_m36 | 72 | 56% | 14 | 100% |
| tray | nut_m24 | 70 | 60% | 19 | 100% |
| tray_standing | bolt_m30x100 | 39 | 64% | 10 | 100% |
| tray | bolt_m16x50 | 72 | 67% | 18 | 100% |
| tray | washer_m33 | 86 | 79% | 18 | 100% |
| tray | bolt_m24x70 | 58 | 84% | 16 | 100% |
| tray | bolt_m30x100 | 57 | 88% | 31 | 97% |
| tray_standing | bolt_m24x70 | 3 | 100% | 2 | 100% |

### Top 10 clusters by points lost (goal kind x part kit x end_reason x key event; perception@plan as a column)

| # | goal kind | part | end_reason | key event | perception@plan (top) | n | pts lost | % of lost | truth label | last phase (top) | start pose | owner | repro (task seed) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | tray | washer_m16 | step_limit | grasp_miss | ok 22, dup_track 22 | 76 | 7411 | 5.0 | unknown (no truth row) | done 68, approach 4 | flat 73, ? 2 | Ian (perception)? (no truth twin) | c65_10_tray_washer_m16 s3101 [blur:0.6]; c75_10_tray_washer_m16 s3101 [blur:0.6]; c64_10_tray_washer_m16 s3101 [blur:1] |
| 2 | tray | washer_m12 | step_limit | grasp_miss | dup_track 23, ok 16 | 71 | 6978 | 4.7 | unknown (no truth row) | done 55, descend 5 | flat 71 | Ian (perception)? (no truth twin) | c61_09_tray_washer_m12 s3101 [noise:0.5]; c63_09_tray_washer_m12 s3100 [noise:0.5]; c66_09_tray_washer_m12 s3101 [noise:0.5] |
| 3 | bolt_in_hole | bolt_m30x100 | step_limit | regrasp_laydown | dup_track 21, ok 17 | 64 | 6264 | 4.2 | unknown (no truth row) | descend 12, laydown 12 | standing 33, lying 28 | Ian (perception)? (no truth twin) | c65_15_bore_bolt_m30x100 s3101 [blur:0.6]; c64_33_size_bolt s3101 [table_z:1]; c76_33_size_bolt s3100 [table_z:1] |
| 4 | washer_over_hole | washer_m33 | step_limit | placed_stale | dup_track 21, ok 20 | 59 | 5668 | 3.8 | unknown (no truth row) | done 59 | flat 57, ? 1 | Ian (perception)? (no truth twin) | c73_21_over_washer_m33_bore_m30 s3100 [blur:0.6]; c66_20_over_washer_m33_bore_m24 s3100 [blur:1]; c64_20_over_washer_m33_bore_m24 s3100 [noise:0.5] |
| 5 | tray | nut_m12 | step_limit | grasp_miss | pos_err>25mm 9, ok 9 | 44 | 4322 | 2.9 | unknown (no truth row) | done 33, close 6 | flat 30, on_edge 7 | Ian (perception)? (no truth twin) | c72_03_tray_nut_m12 s3100 [noise:0.5]; c61_34_size_nut s3100 [blur:0.6]; c70_03_tray_nut_m12 s3101 [noise:0.5] |
| 6 | washer_over_hole | washer_m33 | step_limit | grasp_miss | wrong_kit 16, goal_missing 9 | 44 | 4301 | 2.9 | unknown (no truth row) | done 30, close 7 | flat 39, ? 5 | Ian (perception)? (no truth twin) | c68_19_over_washer_m33_bore_m16 s3100 [noise:0.5]; c66_21_over_washer_m33_bore_m30 s3100 [noise:1]; c68_21_over_washer_m33_bore_m30 s3100 [blur:0.6] |
| 7 | tray | nut_m12 | step_limit | on_edge_unflipped | dup_track 10, pos_err>25mm 6 | 36 | 3490 | 2.4 | unknown (no truth row) | done 25, approach 6 | flat 19, on_edge 12 | Ian (perception)? (no truth twin) | c68_03_tray_nut_m12 s3101 [blur:0.6]; c71_03_tray_nut_m12 s3100 [table_z:1]; c60_03_tray_nut_m12 s3101 [blur:1] |
| 8 | washer_over_hole | washer_m20 | step_limit | grasp_miss | goal_missing 12, wrong_kit 9 | 36 | 3487 | 2.3 | unknown (no truth row) | done 31, approach 2 | flat 36 | Ian (perception)? (no truth twin) | c62_38_multi2_1 s3100 [noise:0.5]; c66_23_through_bolt_m16x50_washe s3101 [noise:1]; c75_38_multi2_1 s3100 [blur:0.6] |
| 9 | washer_over_hole | washer_m20 | step_limit | none | goal_missing 32 | 32 | 3200 | 2.2 | unknown (no truth row) | done 32 | flat 25, ? 7 | planner (Ian)? (no truth twin) | c60_23_through_bolt_m16x50_washe s3101 [noise:0.5]; c66_39_multi2_2 s3101 [noise:0.5]; c69_22_over_washer_m20_bore_m16 s3101 [noise:0.5] |
| 10 | washer_over_hole | washer_m33 | step_limit | regrasp_laydown | ok 10, dup_track 6 | 32 | 3140 | 2.1 | unknown (no truth row) | close 9, descend 6 | flat 30, ? 2 | Ian (perception)? (no truth twin) | c64_24_through_bolt_m24x70_washe s3100 [noise:1]; c69_24_through_bolt_m24x70_washe s3100 [noise:1]; c65_25_through_bolt_m30x100_wash s3100 [noise:1] |

Clusters that appear ONLY under stress (absent from the base census): 31, 6541 pts lost

### Stress-only clusters

| # | goal kind | part | end_reason | key event | perception@plan (top) | n | pts lost | % of lost | truth label | last phase (top) | start pose | owner | repro (task seed) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | tray | washer_m16 | step_limit | dropped | dup_track 5, wrong_kit 2 | 9 | 885 | 0.6 | unknown (no truth row) | approach 3, done 3 | flat 9 | Ian (perception)? (no truth twin) | c68_10_tray_washer_m16 s3100 [table_z:1]; c60_47_multi2o_3 s3100 [table_z:1]; c63_10_tray_washer_m16 s3100 [table_z:1] |
| 2 | tray | nut_m12 | step_limit | none | goal_missing 7 | 7 | 700 | 0.5 | unknown (no truth row) | done 7 | ? 7 | planner (Ian)? (no truth twin) | c67_03_tray_nut_m12 s3100 [noise:0.5]; c63_03_tray_nut_m12 s3100 [noise:1]; c63_40_multi2_3 s3101 [noise:1] |
| 3 | bolt_in_hole | bolt_m16x50 | step_limit | none | goal_missing 5 | 5 | 500 | 0.3 | unknown (no truth row) | done 5 | ? 5 | planner (Ian)? (no truth twin) | c63_13_bore_bolt_m16x50 s3100 [noise:1]; c66_13_bore_bolt_m16x50 s3101 [noise:1]; c67_47_multi2o_3 s3100 [noise:1] |
| 4 | tray | washer_m16 | step_limit | none | goal_missing 5 | 5 | 500 | 0.3 | unknown (no truth row) | done 5 | ? 4, flat 1 | planner (Ian)? (no truth twin) | c60_10_tray_washer_m16 s3100 [noise:1]; c63_10_tray_washer_m16 s3101 [noise:1]; c64_46_multi2o_2 s3101 [noise:1] |
| 5 | tray | nut_m36 | step_limit | none | goal_missing 5 | 5 | 500 | 0.3 | unknown (no truth row) | done 5 | ? 4, tilted 1 | planner (Ian)? (no truth twin) | c61_46_multi2o_2 s3100 [noise:1]; c63_08_tray_nut_m36 s3100 [noise:1]; c71_08_tray_nut_m36 s3101 [noise:1] |
| 6 | tray | washer_m33 | step_limit | none | goal_missing 4 | 4 | 400 | 0.3 | unknown (no truth row) | done 4 | ? 4 | planner (Ian)? (no truth twin) | c62_12_tray_washer_m33 s3100 [noise:1]; c70_52_multi3o_0 s3101 [noise:1]; c74_12_tray_washer_m33 s3100 [blur:0.6] |
| 7 | tray | washer_m20 | step_limit | none | goal_missing 3 | 3 | 300 | 0.2 | unknown (no truth row) | done 3 | ? 2, flat 1 | planner (Ian)? (no truth twin) | c62_42_multi2_5 s3100 [noise:1]; c71_11_tray_washer_m20 s3100 [noise:1]; c60_11_tray_washer_m20 s3101 [blur:1] |
| 8 | tray | washer_m20 | step_limit | dropped | wrong_kit 1, wrong_part 1 | 2 | 200 | 0.1 | unknown (no truth row) | close 1, done 1 | flat 2 | Ian (perception)? (no truth twin) | c69_46_multi2o_2 s3101 [noise:1]; c79_11_tray_washer_m20 s3100 [table_z:1] |
| 9 | washer_on_bolt | washer_m16 | step_limit | dropped | pos_err>25mm 1, dup_track 1 | 2 | 200 | 0.1 | unknown (no truth row) | done 1, centre 1 | flat 2 | Ian (perception)? (no truth twin) | c74_26_onbolt_washer_m16_bolt_m1 s3100 [table_z:1]; c79_26_onbolt_washer_m16_bolt_m1 s3100 [table_z:1] |
| 10 | tray | nut_m30 | step_limit | regrasp_laydown | goal_missing 1, pos_err>25mm 1 | 2 | 191 | 0.1 | unknown (no truth row) | relook 1, done 1 | flat 2 | planner (Ian)? (no truth twin) | c60_52_multi3o_0 s3100 [table_z:1]; c79_47_multi2o_3 s3100 [blur:0.6] |

Rate per 100 episodes, hard vs base (top hard clusters):

| cluster | hard n/100 | base n/100 | hard lost/ep | base lost/ep |
|---|---|---|---|---|
| tray x washer_m16 x step_limit x grasp_miss | 3.77 | 4.96 | 3.68 | 4.82 |
| tray x washer_m12 x step_limit x grasp_miss | 3.52 | 4.55 | 3.46 | 4.44 |
| bolt_in_hole x bolt_m30x100 x step_limit x regrasp_laydown | 3.17 | 3.51 | 3.11 | 3.38 |
| washer_over_hole x washer_m33 x step_limit x placed_stale | 2.93 | 4.01 | 2.81 | 3.83 |
| tray x nut_m12 x step_limit x grasp_miss | 2.18 | 3.66 | 2.14 | 3.56 |
| washer_over_hole x washer_m33 x step_limit x grasp_miss | 2.18 | 1.14 | 2.13 | 1.09 |
| tray x nut_m12 x step_limit x on_edge_unflipped | 1.79 | 0.98 | 1.73 | 0.95 |
| washer_over_hole x washer_m20 x step_limit x grasp_miss | 1.79 | 1.31 | 1.73 | 1.28 |
| washer_over_hole x washer_m20 x step_limit x none | 1.59 | 0.67 | 1.59 | 0.67 |
| washer_over_hole x washer_m33 x step_limit x regrasp_laydown | 1.59 | 0.93 | 1.56 | 0.89 |

### Fine clusters (top 20: + start pose x last phase x perception@plan)

| # | signature | n | pts lost | truth label | owner | repro |
|---|---|---|---|---|---|---|
| 1 | washer_over_hole x washer x flat x step_limit x done x none x goal_missing x washer_m20 | 25 | 2500 | unknown (no truth row) | planner (Ian)? (no truth twin) | c60_23_through_bolt_m16x50_washe s3101 [noise:0.5]; c66_39_multi2_2 s3101 [noise:0.5]; c69_22_over_washer_m20_bore_m16 s3101 [noise:0.5] |
| 2 | washer_over_hole x washer x flat x step_limit x done x placed_stale x dup_track x washer_m33 | 21 | 2002 | unknown (no truth row) | Ian (perception)? (no truth twin) | c72_25_through_bolt_m30x100_wash s3100 [blur:0.6]; c62_19_over_washer_m33_bore_m16 s3100 [table_z:1]; cov_washer_over_bore_m30 s3100 [blur:0.6] |
| 3 | tray x washer x flat x step_limit x done x grasp_missx3+ x perc_ok x washer_m16 | 20 | 1951 | unknown (no truth row) | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c65_10_tray_washer_m16 s3101 [blur:0.6]; c75_10_tray_washer_m16 s3101 [blur:0.6]; c64_10_tray_washer_m16 s3101 [blur:1] |
| 4 | washer_over_hole x washer x flat x step_limit x done x placed_stale x perc_ok x washer_m33 | 20 | 1916 | unknown (no truth row) | Alex (stale-track reset) | c76_19_over_washer_m33_bore_m16 s3101 [noise:0.5]; c66_20_over_washer_m33_bore_m24 s3101 [table_z:1]; cov_washer_over_bore_m30 s3103 [table_z:1] |
| 5 | tray x washer x flat x step_limit x done x grasp_missx3+ x dup_track x washer_m16 | 19 | 1837 | unknown (no truth row) | Ian (perception)? (no truth twin) | c62_10_tray_washer_m16 s3101 [noise:0.5]; c69_10_tray_washer_m16 s3100 [noise:0.5]; c70_41_multi2_4 s3100 [noise:0.5] |
| 6 | washer_over_hole x washer x flat x step_limit x done x none x goal_missing x washer_m33 | 18 | 1800 | unknown (no truth row) | planner (Ian)? (no truth twin) | c66_19_over_washer_m33_bore_m16 s3101 [noise:0.5]; c62_19_over_washer_m33_bore_m16 s3101 [noise:1]; c65_20_over_washer_m33_bore_m24 s3100 [noise:1] |
| 7 | tray x washer x flat x step_limit x done x grasp_missx3+ x dup_track x washer_m12 | 17 | 1668 | unknown (no truth row) | Ian (perception)? (no truth twin) | c61_09_tray_washer_m12 s3101 [noise:0.5]; c63_09_tray_washer_m12 s3100 [noise:0.5]; c66_09_tray_washer_m12 s3101 [noise:0.5] |
| 8 | nut_in_pocket x nut x ? x step_limit x done x none x goal_missing x nut_m24 | 13 | 1300 | unknown (no truth row) | planner (Ian)? (no truth twin) | c61_16_hex_nut_m24 s3100 [noise:1]; c64_16_hex_nut_m24 s3101 [noise:1]; c65_32_sort_nuts s3101 [noise:1] |
| 9 | tray x washer x flat x step_limit x done x grasp_missx3+ x pos_err>25mm x washer_m16 | 13 | 1252 | unknown (no truth row) | Ian (perception)? (no truth twin) | c64_10_tray_washer_m16 s3100 [noise:0.5]; c70_43_multi2_6 s3100 [blur:0.6]; c73_43_multi2_6 s3101 [blur:0.6] |
| 10 | tray x washer x flat x step_limit x done x grasp_missx3+ x perc_ok x washer_m12 | 12 | 1173 | unknown (no truth row) | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c71_09_tray_washer_m12 s3101 [noise:0.5]; c76_09_tray_washer_m12 s3101 [noise:0.5]; c64_09_tray_washer_m12 s3101 [blur:0.6] |
| 11 | tray x washer x flat x step_limit x done x grasp_missx3+ x wrong_kit x washer_m20 | 11 | 1082 | unknown (no truth row) | Ian (perception)? (no truth twin) | c68_11_tray_washer_m20 s3101 [noise:0.5]; c70_11_tray_washer_m20 s3100 [noise:0.5]; c75_11_tray_washer_m20 s3100 [noise:0.5] |
| 12 | nut_in_pocket x nut x ? x step_limit x done x none x goal_missing x nut_m30 | 10 | 1000 | unknown (no truth row) | planner (Ian)? (no truth twin) | c60_35_size_nut s3100 [noise:1]; c60_17_hex_nut_m30 s3101 [noise:1]; c62_17_hex_nut_m30 s3100 [noise:1] |
| 13 | washer_over_hole x washer x ? x step_limit x done x none x goal_missing x washer_m33 | 9 | 900 | unknown (no truth row) | planner (Ian)? (no truth twin) | c60_21_over_washer_m33_bore_m30 s3100 [noise:0.5]; c60_20_over_washer_m33_bore_m24 s3100 [noise:1]; c63_20_over_washer_m33_bore_m24 s3101 [noise:1] |
| 14 | washer_on_bolt x washer x flat x step_limit x done x grasp_missx3+ x dup_track x washer_m33 | 9 | 889 | unknown (no truth row) | Ian (perception)? (no truth twin) | c72_28_onbolt_washer_m33_bolt_m3 s3100 [noise:0.5]; c77_28_onbolt_washer_m33_bolt_m3 s3100 [noise:0.5]; c60_28_onbolt_washer_m33_bolt_m3 s3100 [blur:0.6] |
| 15 | washer_over_hole x washer x flat x step_limit x done x placed_stale x wrong_seat x washer_m33 | 9 | 881 | unknown (no truth row) | planner (Ian)? (no truth twin) | c66_20_over_washer_m33_bore_m24 s3100 [blur:1]; c64_20_over_washer_m33_bore_m24 s3100 [noise:0.5]; c69_20_over_washer_m33_bore_m24 s3100 [noise:0.5] |
| 16 | washer_over_hole x washer x flat x step_limit x done x placed_stale x goal_missing x washer_m20 | 9 | 865 | unknown (no truth row) | planner (Ian)? (no truth twin) | c70_42_multi2_5 s3101 [noise:1]; c70_40_multi2_3 s3100 [noise:1]; c65_23_through_bolt_m16x50_washe s3100 [blur:0.6] |
| 17 | tray x nut x ? x step_limit x done x none x goal_missing x nut_m16 | 8 | 800 | unknown (no truth row) | planner (Ian)? (no truth twin) | c60_50_multi3_1 s3100 [noise:1]; c61_38_multi2_1 s3101 [noise:1]; c62_04_tray_nut_m16 s3101 [noise:1] |
| 18 | nut_in_pocket x nut x ? x step_limit x done x none x goal_missing x nut_m36 | 8 | 800 | unknown (no truth row) | planner (Ian)? (no truth twin) | c60_42_multi2_5 s3101 [noise:1]; c61_18_hex_nut_m36 s3101 [noise:1]; c63_18_hex_nut_m36 s3100 [noise:1] |
| 19 | washer_on_bolt x washer x flat x step_limit x done x none x goal_missing x washer_m20 | 8 | 800 | unknown (no truth row) | planner (Ian)? (no truth twin) | c62_27_onbolt_washer_m20_bolt_m1 s3100 [noise:1]; c67_27_onbolt_washer_m20_bolt_m1 s3100 [noise:1]; c69_27_onbolt_washer_m20_bolt_m1 s3100 [blur:0.6] |
| 20 | washer_on_bolt x washer x flat x step_limit x done x grasp_missx3+ x dup_track x washer_m16 | 8 | 799 | unknown (no truth row) | Ian (perception)? (no truth twin) | c60_26_onbolt_washer_m16_bolt_m1 s3100 [noise:0.5]; c71_26_onbolt_washer_m16_bolt_m1 s3101 [blur:0.6]; c78_26_onbolt_washer_m16_bolt_m1 s3100 [blur:0.6] |

## Reproduce

    # packs (Modal, ~3 min): fresh v4 stand-ins + v3, jobs with 3/4 public + 1/4 wide
    RC_ENGINE=<pack 60b22ac>/engine modal run tools/failure_census.py::packs --gen-seeds 30-59 \
        --ep-seeds 3000-3003 --v3-seeds 3000-3007 --out configs/census_v4
    python tools/failure_census.py split --pack configs/census_v4 --shares cpu:0.65,gpu:0.35 --truth-n 600
    # episodes (PR #55 runner; RC_MODAL_APP gives the app a distinct name)
    RC_MODAL_APP=alex-census-gpu RC_MODAL_GPU=L40S,A10G,L4 RC_MODAL_GPUS=3 RC_WEIGHTS_DIR=<det_real_v2> \
        modal run tools/eval_suite_modal.py --state perception --pack configs/census_v4_gpu --out results/census_cam_gpu.json
    modal run tools/eval_suite_modal.py --state truth --pack configs/census_v4_truth --out results/census_truth.json
    # hard scenes: worktree with PR #20 merged, packs from --gen-seeds 60-79 --ep-seeds 3100-3101 --v3-seeds 3100-3103
    #   --wide-every 0, split into 5 shards, each: --stress 1 --perturb noise:0.5|noise:1|blur:0.6|blur:1|table_z:1
    # report
    python tools/failure_census.py cluster --cam results/census_cam_*.jsonl --truth results/census_truth.jsonl --top 10
    python tools/failure_census.py cluster --cam results/census_hard_*.jsonl --base-cam results/census_cam_*.jsonl

GPU (EGL, 12 episodes per L40S) is ~5x cheaper per episode than CPU OSMesa here (1200-step camera episode: ~40 s
on a shared L40S vs ~420 s on a 2-core CPU container).
