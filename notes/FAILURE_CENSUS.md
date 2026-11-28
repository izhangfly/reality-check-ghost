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

## Summary (first report, 28 Nov ~17:20 London; runs still streaming, regenerate with the commands at the end)

Numbers are stand-in (hidden-LIKE) data, not hidden-task scores. Every number below has its n in the tables.

1. **Small parts are a hard controller hole on main.** Goals on nut_m12, washer_m12, washer_m16 (tray) and washer_m20
   (over a hole / on a bolt) are met 0-10% on the camera path AND 0-7% under truth state. The teacher loops
   `grasp missed` -> `estimate suspect at the same spot` -> `round N` until the 1200-step limit (key event
   `grasp_miss`, 3+ misses). Episodes with any such goal: camera 10.5% success, truth 6.7%. Owner: Tejas G1
   (small-part grasp; PR #43 teacher-small-parts is not in ce1f7b5) + Alex watchdog (stop looping and spend the time
   on the other goals: multi-goal tasks lose every goal queued behind a stuck small part).
2. **Without small-part goals, truth state is ~98% but the camera path is ~56%** (section A2). The remaining loss is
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
3. **Hard scenes (section C)** cut camera success from ~41% to ~28%; noise sigma 12 is the worst axis (~8% success),
   blur 2.5 px and table_z +-1 cm next. The difference is perception at plan time: the plan-time part list matches
   truth in 17% of hard episodes vs 65% of base episodes (n=624 vs 3299); `dup_track` (one part tracked twice)
   28% vs 6%, `goal_missing` 17% vs 8%, `wrong_kit` 17% vs 10%, `pos_err>25mm` 13% vs 5%. Clusters that grow most
   under stress: bolt_m16x50-in-hole grasp misses (x4.5 per episode), nut_m12 on-edge not flipped (x2.3), washer_m33
   over-hole grasp misses / goal missing (x2). Stress-only clusters are small (goal_missing on single tray goals under
   noise/blur, a few drops under table_z): the hard quarter mostly amplifies the base clusters through perception.
   Owner: Ian (perception: de-duplicate tracks, robust kit sizing under noise/blur).
4. Protective stops are rare on main ce1f7b5 (13 of 3273 camera episodes): the governor works.

## A. Base census: main ce1f7b5, camera path, hidden-like stand-ins

- camera episodes: 3304; success 1349/3304 (40.8%); mean points 41.4 [39.8, 43.0] (95% CI, n=3304)
- failures (unsuccessful or < 0.6 x reference points): 1955; points lost 189076 (57.2 per episode)
- end_reason: {'step_limit': 1942, 'success': 1349, 'protective_stop': 13}
- truth rows joined: 299 (truth success 208/299)

Factor breakdown:

| factor | n | success | mean pts |
|---|---|---|---|
| class=1goal | 664 | 56.6% | 56.9 |
| class=1goal+decoy | 1327 | 58.8% | 58.5 |
| class=2goal-ordered | 310 | 12.3% | 13.4 |
| class=2goal-ordered+decoy | 171 | 12.3% | 13.1 |
| class=2goal-unordered | 167 | 24.0% | 24.3 |
| class=2goal-unordered+decoy | 245 | 20.8% | 21.1 |
| class=3goal-ordered | 154 | 7.8% | 10.7 |
| class=3goal-ordered+decoy | 20 | 10.0% | 12.5 |
| class=3goal-unordered | 182 | 9.9% | 14.0 |
| class=3goal-unordered+decoy | 64 | 17.2% | 17.8 |
| pack=v3 | 137 | 64.2% | 60.3 |
| pack=v4 | 3167 | 39.8% | 40.5 |
| profile=eval | 1075 | 41.9% | 42.3 |
| profile=public | 2229 | 40.3% | 40.9 |
| small_part_goal=no | 2201 | 56.1% | 55.8 |
| small_part_goal=yes | 1103 | 10.4% | 12.4 |

Goal-level met rate (worst first):

| goal kind | kit | goals (camera) | met (camera) | goals (truth state) | met (truth state) |
|---|---|---|---|---|---|
| tray | nut_m12 | 233 | 0% | 49 | 0% |
| tray | washer_m12 | 242 | 0% | 47 | 0% |
| washer_over_hole | washer_m20 | 193 | 0% | 35 | 0% |
| bolt_through_washer | bolt_m24x70 | 66 | 0% | 11 | 100% |
| bolt_through_washer | bolt_m16x50 | 55 | 0% | 8 | 0% |
| washer_on_bolt | washer_m16 | 58 | 0% | 5 | 0% |
| tray | washer_m16 | 244 | 7% | 43 | 0% |
| washer_on_bolt | washer_m20 | 58 | 10% | 14 | 0% |
| bolt_in_hole | bolt_m30x100 | 296 | 14% | 54 | 98% |
| bolt_through_washer | bolt_m30x100 | 62 | 18% | 13 | 85% |
| washer_over_hole | washer_m33 | 486 | 38% | 94 | 97% |
| nut_in_pocket | nut_m24 | 255 | 42% | 51 | 100% |
| washer_on_bolt | washer_m33 | 61 | 46% | 13 | 100% |
| nut_in_pocket | nut_m30 | 272 | 50% | 47 | 100% |
| nut_in_pocket | nut_m36 | 286 | 60% | 48 | 100% |
| tray | nut_m16 | 255 | 67% | 58 | 97% |
| tray | nut_m30 | 113 | 73% | 18 | 100% |
| tray | nut_m20 | 229 | 74% | 37 | 97% |
| bolt_in_hole | bolt_m24x70 | 314 | 75% | 49 | 100% |
| tray | bolt_m24x70 | 110 | 78% | 16 | 100% |
| tray | washer_m20 | 162 | 78% | 23 | 70% |
| tray | nut_m36 | 104 | 83% | 14 | 100% |
| bolt_in_hole | bolt_m16x50 | 286 | 85% | 58 | 100% |
| tray | nut_m24 | 96 | 88% | 19 | 100% |
| tray | bolt_m30x100 | 124 | 88% | 31 | 97% |
| tray_standing | bolt_m16x50 | 65 | 89% | 18 | 100% |
| tray | bolt_m16x50 | 122 | 93% | 18 | 100% |
| tray_standing | bolt_m30x100 | 68 | 97% | 10 | 100% |
| tray | washer_m33 | 117 | 97% | 18 | 100% |
| tray_standing | bolt_m24x70 | 5 | 100% | 2 | 100% |

### Top 10 clusters by points lost (goal kind x part kit x end_reason x key event; perception@plan as a column)

| # | goal kind | part | end_reason | key event | perception@plan (top) | n | pts lost | % of lost | truth label | last phase (top) | start pose | owner | repro (task seed) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | tray | washer_m16 | step_limit | grasp_miss | ok 119, wrong_kit 11 | 153 | 14935 | 7.9 | CONTROLLER (truth fails 13/13) | done 136, relook 6 | flat 153 | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c31_10_tray_washer_m16 s3003 wide; c30_10_tray_washer_m16 s3000; c31_36_size_washer s3000 |
| 2 | tray | washer_m12 | step_limit | grasp_miss | ok 110, pos_err>25mm 13 | 150 | 14616 | 7.7 | CONTROLLER (truth fails 13/13) | done 132, close 7 | flat 149, ? 1 | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c30_09_tray_washer_m12 s3001; c31_09_tray_washer_m12 s3002; c30_47_multi2o_3 s3000 |
| 3 | washer_over_hole | washer_m33 | step_limit | placed_stale | ok 89, wrong_seat 26 | 132 | 12565 | 6.6 | PERCEPTION (truth ok 13/13) | done 131, push 1 | flat 126, ? 6 | Alex (stale-track reset) | c34_19_over_washer_m33_bore_m16 s3001; cov_washer_over_bore_m30 s3000; c31_19_over_washer_m33_bore_m16 s3000 |
| 4 | tray | nut_m12 | step_limit | grasp_miss | ok 99, pos_err>25mm 12 | 128 | 12486 | 6.6 | CONTROLLER (truth fails 14/14) | done 102, close 7 | flat 127, on_edge 1 | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c31_03_tray_nut_m12 s3000; c32_03_tray_nut_m12 s3001; c39_03_tray_nut_m12 s3003 wide |
| 5 | bolt_in_hole | bolt_m30x100 | step_limit | regrasp_laydown | ok 100, pos_err>25mm 8 | 125 | 12068 | 6.4 | PERCEPTION (truth ok 13/13) | approach 35, laydown 19 | lying 69, standing 45 | Alex (M30 lying bolt) / Ian (perception) | c35_15_bore_bolt_m30x100 s3000; c41_15_bore_bolt_m30x100 s3003 wide; c47_41_multi2_4 s3003 wide |
| 6 | washer_over_hole | washer_m20 | step_limit | placed_stale | ok 31, goal_missing 20 | 61 | 5838 | 3.1 | CONTROLLER (truth fails 4/4) | done 61 | flat 59, ? 2 | Alex (stale-track reset) | c30_22_over_washer_m20_bore_m16 s3003 wide; c33_22_over_washer_m20_bore_m16 s3003 wide; c41_22_over_washer_m20_bore_m16 s3003 wide |
| 7 | nut_in_pocket | nut_m30 | step_limit | pocket_stall | wrong_kit 48, goal_missing 5 | 60 | 5744 | 3.0 | PERCEPTION (truth ok 1/1) | done 41, approach 5 | flat 40, on_edge 20 | Ian (perception) | c37_17_hex_nut_m30 s3001; c54_34_size_nut s3001; c50_35_size_nut s3001 |
| 8 | washer_on_bolt | washer_m16 | step_limit | grasp_miss | ok 47, dup_track 5 | 56 | 5596 | 3.0 | CONTROLLER (truth fails 2/2) | done 55, close 1 | flat 55, ? 1 | Alex (washer-on-bolt) | c30_26_onbolt_washer_m16_bolt_m1 s3002; c31_26_onbolt_washer_m16_bolt_m1 s3000; c47_26_onbolt_washer_m16_bolt_m1 s3003 wide |
| 9 | nut_in_pocket | nut_m24 | step_limit | pocket_stall | ok 22, goal_missing 18 | 51 | 4817 | 2.5 | PERCEPTION (truth ok 3/3) | done 18, insert 9 | flat 47, on_edge 4 | Ian (perception) | c33_16_hex_nut_m24 s3003 wide; c43_46_multi2o_2 s3003 wide; c49_32_sort_nuts s3003 wide |
| 10 | washer_on_bolt | washer_m20 | step_limit | grasp_miss | ok 27, wrong_kit 5 | 39 | 3866 | 2.0 | CONTROLLER (truth fails 6/6) | done 37, descend 2 | flat 35, ? 4 | Alex (washer-on-bolt) | c30_27_onbolt_washer_m20_bolt_m1 s3000; c43_27_onbolt_washer_m20_bolt_m1 s3003 wide; c35_27_onbolt_washer_m20_bolt_m1 s3000 |

### Fine clusters (top 20: + start pose x last phase x perception@plan)

| # | signature | n | pts lost | truth label | owner | repro |
|---|---|---|---|---|---|---|
| 1 | tray x washer x flat x step_limit x done x grasp_missx3+ x perc_ok x washer_m16 | 106 | 10349 | CONTROLLER (truth fails 11/11) | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c31_10_tray_washer_m16 s3003 wide; c30_10_tray_washer_m16 s3000; c31_36_size_washer s3000 |
| 2 | tray x washer x flat x step_limit x done x grasp_missx3+ x perc_ok x washer_m12 | 99 | 9629 | CONTROLLER (truth fails 10/10) | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c30_09_tray_washer_m12 s3001; c31_09_tray_washer_m12 s3002; c30_47_multi2o_3 s3000 |
| 3 | washer_over_hole x washer x flat x step_limit x done x placed_stale x perc_ok x washer_m33 | 88 | 8356 | PERCEPTION (truth ok 9/9) | Alex (stale-track reset) | c34_19_over_washer_m33_bore_m16 s3001; cov_washer_over_bore_m30 s3000; c31_19_over_washer_m33_bore_m16 s3000 |
| 4 | tray x nut x flat x step_limit x done x grasp_missx3+ x perc_ok x nut_m12 | 76 | 7412 | CONTROLLER (truth fails 10/10) | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c31_03_tray_nut_m12 s3000; c32_03_tray_nut_m12 s3001; c39_03_tray_nut_m12 s3003 wide |
| 5 | washer_on_bolt x washer x flat x step_limit x done x grasp_missx3+ x perc_ok x washer_m16 | 46 | 4597 | CONTROLLER (truth fails 2/2) | Alex (washer-on-bolt) | c30_26_onbolt_washer_m16_bolt_m1 s3002; c31_26_onbolt_washer_m16_bolt_m1 s3000; c47_26_onbolt_washer_m16_bolt_m1 s3003 wide |
| 6 | washer_over_hole x washer x flat x step_limit x done x placed_stale x perc_ok x washer_m20 | 31 | 2965 | CONTROLLER (truth fails 2/2) | Alex (stale-track reset) | c30_22_over_washer_m20_bore_m16 s3003 wide; c33_22_over_washer_m20_bore_m16 s3003 wide; c41_22_over_washer_m20_bore_m16 s3003 wide |
| 7 | nut_in_pocket x nut x flat x step_limit x done x pocket_stall x wrong_kit x nut_m30 | 28 | 2685 | PERCEPTION (truth ok 1/1) | Ian (perception) | c37_17_hex_nut_m30 s3001; c54_34_size_nut s3001; c53_44_multi2o_0 s3003 wide |
| 8 | washer_over_hole x washer x flat x step_limit x done x none x goal_missing x washer_m33 | 26 | 2593 | PERCEPTION (truth ok 6/6) | planner (Ian) | c34_19_over_washer_m33_bore_m16 s3002; c44_19_over_washer_m33_bore_m16 s3001; c46_19_over_washer_m33_bore_m16 s3000 |
| 9 | washer_over_hole x washer x flat x step_limit x done x placed_stale x wrong_seat x washer_m33 | 26 | 2495 | PERCEPTION (truth ok 3/3) | planner (Ian) | c52_24_through_bolt_m24x70_washe s3002; c30_24_through_bolt_m24x70_washe s3002; c35_24_through_bolt_m24x70_washe s3002 |
| 10 | washer_on_bolt x washer x flat x step_limit x done x grasp_missx3+ x perc_ok x washer_m20 | 24 | 2377 | CONTROLLER (truth fails 2/2) | Alex (washer-on-bolt) | c30_27_onbolt_washer_m20_bolt_m1 s3000; c43_27_onbolt_washer_m20_bolt_m1 s3003 wide; c35_27_onbolt_washer_m20_bolt_m1 s3000 |
| 11 | washer_over_hole x washer x flat x step_limit x done x none x goal_missing x washer_m20 | 21 | 2100 | CONTROLLER (truth fails 4/4) | Tejas G1 (best-effort placement) | c31_22_over_washer_m20_bore_m16 s3001; c32_22_over_washer_m20_bore_m16 s3000; c43_22_over_washer_m20_bore_m16 s3003 wide |
| 12 | bolt_in_hole x bolt x lying x step_limit x approach x regrasp_laydown x perc_ok x bolt_m30x100 | 20 | 1926 | PERCEPTION (truth ok 1/1) | Alex (M30 lying bolt) / Ian (perception) | c41_15_bore_bolt_m30x100 s3003 wide; c47_41_multi2_4 s3003 wide; c59_33_size_bolt s3003 wide |
| 13 | washer_over_hole x washer x flat x step_limit x done x placed_stale x goal_missing x washer_m20 | 18 | 1741 | CONTROLLER (truth fails 1/1) | Alex (stale-track reset) | c59_23_through_bolt_m16x50_washe s3003 wide; c37_23_through_bolt_m16x50_washe s3003 wide; c54_23_through_bolt_m16x50_washe s3002 |
| 14 | washer_over_hole x washer x flat x step_limit x done x grasp_miss x perc_ok x washer_m20 | 13 | 1263 | CONTROLLER (truth fails 1/1) | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c36_22_over_washer_m20_bore_m16 s3000; c46_22_over_washer_m20_bore_m16 s3000; c42_22_over_washer_m20_bore_m16 s3001 |
| 15 | tray x nut x flat x step_limit x done x grasp_missx3+ x perc_ok x nut_m16 | 13 | 1255 | MIXED (truth ok 1/2) | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c32_35_size_nut s3003 wide; c47_34_size_nut s3002; c57_04_tray_nut_m16 s3002 |
| 16 | washer_over_hole x washer x flat x step_limit x done x no_ik x wrong_seat x washer_m33 | 13 | 1255 | PERCEPTION (truth ok 1/1) | planner (Ian) | c40_24_through_bolt_m24x70_washe s3003 wide; c56_24_through_bolt_m24x70_washe s3000; c30_24_through_bolt_m24x70_washe s3000 |
| 17 | washer_on_bolt x washer x flat x step_limit x done x grasp_missx3+ x perc_ok x washer_m33 | 12 | 1175 | unknown (no truth row) | Alex (washer-on-bolt) | c49_28_onbolt_washer_m33_bolt_m3 s3003 wide; c37_28_onbolt_washer_m33_bolt_m3 s3003 wide; c33_28_onbolt_washer_m33_bolt_m3 s3001 |
| 18 | tray x washer x flat x step_limit x done x grasp_missx3+ x pos_err>25mm x washer_m12 | 12 | 1161 | CONTROLLER (truth fails 2/2) | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c40_09_tray_washer_m12 s3003 wide; c34_09_tray_washer_m12 s3001; c49_09_tray_washer_m12 s3001 |
| 19 | tray x nut x flat x step_limit x done x on_edge_unflipped x perc_ok x nut_m12 | 12 | 1150 | CONTROLLER (truth fails 2/2) | Tejas G1 (on-edge/leaning pickup) | c30_03_tray_nut_m12 s3001; c42_03_tray_nut_m12 s3003 wide; c33_03_tray_nut_m12 s3003 wide |
| 20 | washer_over_hole x washer x flat x step_limit x done x grasp_missx3+ x wrong_kit x washer_m20 | 10 | 979 | unknown (no truth row) | Ian (perception)? (no truth twin) | c48_42_multi2_5 s3003 wide; c46_22_over_washer_m20_bore_m16 s3003 wide; c33_22_over_washer_m20_bore_m16 s3002 |

## A2. Base census WITHOUT small-part goals (nut_m12, washer_m12/m16/m20): the camera-path clusters

- camera episodes: 2202; success 1235/2202 (56.1%); mean points 55.9 [53.9, 57.8] (95% CI, n=2202)
- failures (unsuccessful or < 0.6 x reference points): 967; points lost 92823 (42.2 per episode)
- end_reason: {'success': 1235, 'step_limit': 957, 'protective_stop': 10}
- truth rows joined: 207 (truth success 202/207)

Factor breakdown:

| factor | n | success | mean pts |
|---|---|---|---|
| class=1goal | 484 | 72.1% | 72.4 |
| class=1goal+decoy | 1049 | 70.3% | 69.5 |
| class=2goal-ordered | 180 | 15.6% | 16.5 |
| class=2goal-ordered+decoy | 75 | 24.0% | 23.4 |
| class=2goal-unordered | 64 | 46.9% | 42.5 |
| class=2goal-unordered+decoy | 97 | 41.2% | 37.4 |
| class=3goal-ordered | 91 | 13.2% | 14.8 |
| class=3goal-ordered+decoy | 17 | 11.8% | 14.2 |
| class=3goal-unordered | 109 | 11.9% | 15.8 |
| class=3goal-unordered+decoy | 36 | 16.7% | 18.2 |
| pack=v3 | 137 | 64.2% | 60.3 |
| pack=v4 | 2065 | 55.5% | 55.6 |
| profile=eval | 692 | 59.4% | 59.0 |
| profile=public | 1510 | 54.6% | 54.4 |
| small_part_goal=no | 2202 | 56.1% | 55.9 |

Goal-level met rate (worst first):

| goal kind | kit | goals (camera) | met (camera) | goals (truth state) | met (truth state) |
|---|---|---|---|---|---|
| bolt_through_washer | bolt_m24x70 | 66 | 0% | 11 | 100% |
| bolt_in_hole | bolt_m30x100 | 235 | 16% | 54 | 98% |
| bolt_through_washer | bolt_m30x100 | 62 | 18% | 13 | 85% |
| washer_over_hole | washer_m33 | 424 | 39% | 94 | 97% |
| nut_in_pocket | nut_m24 | 211 | 42% | 51 | 100% |
| nut_in_pocket | nut_m30 | 210 | 45% | 47 | 100% |
| washer_on_bolt | washer_m33 | 61 | 46% | 13 | 100% |
| nut_in_pocket | nut_m36 | 226 | 60% | 48 | 100% |
| tray | nut_m16 | 184 | 61% | 58 | 97% |
| tray | nut_m30 | 100 | 72% | 18 | 100% |
| tray | nut_m20 | 158 | 75% | 37 | 97% |
| bolt_in_hole | bolt_m24x70 | 254 | 76% | 49 | 100% |
| tray | bolt_m24x70 | 94 | 79% | 16 | 100% |
| bolt_in_hole | bolt_m16x50 | 227 | 84% | 58 | 100% |
| tray | nut_m36 | 91 | 85% | 14 | 100% |
| tray | nut_m24 | 82 | 85% | 19 | 100% |
| tray | bolt_m30x100 | 101 | 86% | 31 | 97% |
| tray_standing | bolt_m16x50 | 65 | 89% | 18 | 100% |
| tray | bolt_m16x50 | 98 | 94% | 18 | 100% |
| tray_standing | bolt_m30x100 | 68 | 97% | 10 | 100% |
| tray | washer_m33 | 102 | 98% | 18 | 100% |
| tray_standing | bolt_m24x70 | 5 | 100% | 2 | 100% |

### Top 10 clusters by points lost (goal kind x part kit x end_reason x key event; perception@plan as a column)

| # | goal kind | part | end_reason | key event | perception@plan (top) | n | pts lost | % of lost | truth label | last phase (top) | start pose | owner | repro (task seed) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | washer_over_hole | washer_m33 | step_limit | placed_stale | ok 85, wrong_seat 25 | 124 | 11812 | 12.7 | PERCEPTION (truth ok 13/13) | done 123, push 1 | flat 118, ? 6 | Alex (stale-track reset) | c34_19_over_washer_m33_bore_m16 s3001; cov_washer_over_bore_m30 s3000; c31_19_over_washer_m33_bore_m16 s3000 |
| 2 | bolt_in_hole | bolt_m30x100 | step_limit | regrasp_laydown | ok 83, pos_err>25mm 7 | 101 | 9714 | 10.5 | PERCEPTION (truth ok 12/12) | approach 30, release 15 | lying 54, standing 37 | Alex (M30 lying bolt) / Ian (perception) | c35_15_bore_bolt_m30x100 s3000; c41_15_bore_bolt_m30x100 s3003 wide; c59_33_size_bolt s3003 wide |
| 3 | nut_in_pocket | nut_m30 | step_limit | pocket_stall | wrong_kit 40, goal_missing 4 | 51 | 4890 | 5.3 | PERCEPTION (truth ok 1/1) | done 36, approach 4 | flat 36, on_edge 15 | Ian (perception) | c37_17_hex_nut_m30 s3001; c54_34_size_nut s3001; c50_35_size_nut s3001 |
| 4 | nut_in_pocket | nut_m24 | step_limit | pocket_stall | ok 19, goal_missing 18 | 48 | 4525 | 4.9 | PERCEPTION (truth ok 3/3) | done 15, insert 9 | flat 44, on_edge 4 | Ian (perception) | c33_16_hex_nut_m24 s3003 wide; c43_46_multi2o_2 s3003 wide; c49_32_sort_nuts s3003 wide |
| 5 | washer_over_hole | washer_m33 | step_limit | no_ik | wrong_seat 15, ok 10 | 30 | 2870 | 3.1 | PERCEPTION (truth ok 4/4) | done 23, close 2 | flat 30 | planner (Ian) | c40_24_through_bolt_m24x70_washe s3003 wide; c56_24_through_bolt_m24x70_washe s3000; c53_24_through_bolt_m24x70_washe s3000 |
| 6 | washer_over_hole | washer_m33 | step_limit | regrasp_laydown | ok 15, wrong_seat 6 | 29 | 2830 | 3.0 | MIXED (truth ok 1/3) | approach 7, descend 6 | flat 29 | Tejas G1 (drop-regrasp) | c31_50_multi3_1 s3001; c30_24_through_bolt_m24x70_washe s3003 wide; c55_25_through_bolt_m30x100_wash s3001 |
| 7 | washer_over_hole | washer_m33 | step_limit | none | goal_missing 28 | 28 | 2793 | 3.0 | PERCEPTION (truth ok 6/6) | done 28 | flat 26, ? 2 | planner (Ian) | c34_19_over_washer_m33_bore_m16 s3002; c44_19_over_washer_m33_bore_m16 s3001; c46_19_over_washer_m33_bore_m16 s3000 |
| 8 | tray | nut_m16 | step_limit | grasp_miss | ok 15, goal_missing 3 | 23 | 2186 | 2.4 | PERCEPTION (truth ok 4/5) | done 20, relook 2 | flat 22, on_edge 1 | Ian (perception) | c32_35_size_nut s3003 wide; c47_34_size_nut s3002; c57_04_tray_nut_m16 s3002 |
| 9 | washer_on_bolt | washer_m33 | step_limit | grasp_miss | ok 12, wrong_kit 4 | 22 | 2167 | 2.3 | unknown (no truth row) | done 22 | flat 21, ? 1 | Alex (washer-on-bolt) | c49_28_onbolt_washer_m33_bolt_m3 s3003 wide; c37_28_onbolt_washer_m33_bolt_m3 s3003 wide; c33_28_onbolt_washer_m33_bolt_m3 s3001 |
| 10 | bolt_in_hole | bolt_m30x100 | step_limit | placed_stale | ok 13, wrong_part 3 | 23 | 2143 | 2.3 | PERCEPTION (truth ok 2/2) | done 23 | lying 9, standing 8 | Alex (stale-track reset) | c30_15_bore_bolt_m30x100 s3000; c56_15_bore_bolt_m30x100 s3002; c32_15_bore_bolt_m30x100 s3001 |

### Fine clusters (top 20: + start pose x last phase x perception@plan)

| # | signature | n | pts lost | truth label | owner | repro |
|---|---|---|---|---|---|---|
| 1 | washer_over_hole x washer x flat x step_limit x done x placed_stale x perc_ok x washer_m33 | 84 | 7992 | PERCEPTION (truth ok 9/9) | Alex (stale-track reset) | c34_19_over_washer_m33_bore_m16 s3001; cov_washer_over_bore_m30 s3000; c31_19_over_washer_m33_bore_m16 s3000 |
| 2 | washer_over_hole x washer x flat x step_limit x done x none x goal_missing x washer_m33 | 26 | 2593 | PERCEPTION (truth ok 6/6) | planner (Ian) | c34_19_over_washer_m33_bore_m16 s3002; c44_19_over_washer_m33_bore_m16 s3001; c46_19_over_washer_m33_bore_m16 s3000 |
| 3 | washer_over_hole x washer x flat x step_limit x done x placed_stale x wrong_seat x washer_m33 | 25 | 2406 | PERCEPTION (truth ok 3/3) | planner (Ian) | c52_24_through_bolt_m24x70_washe s3002; c30_24_through_bolt_m24x70_washe s3002; c35_24_through_bolt_m24x70_washe s3002 |
| 4 | nut_in_pocket x nut x flat x step_limit x done x pocket_stall x wrong_kit x nut_m30 | 25 | 2393 | PERCEPTION (truth ok 1/1) | Ian (perception) | c37_17_hex_nut_m30 s3001; c54_34_size_nut s3001; c34_17_hex_nut_m30 s3003 wide |
| 5 | bolt_in_hole x bolt x lying x step_limit x approach x regrasp_laydown x perc_ok x bolt_m30x100 | 17 | 1626 | PERCEPTION (truth ok 1/1) | Alex (M30 lying bolt) / Ian (perception) | c41_15_bore_bolt_m30x100 s3003 wide; c59_33_size_bolt s3003 wide; c55_41_multi2_4 s3003 wide |
| 6 | washer_over_hole x washer x flat x step_limit x done x no_ik x wrong_seat x washer_m33 | 13 | 1255 | PERCEPTION (truth ok 1/1) | planner (Ian) | c40_24_through_bolt_m24x70_washe s3003 wide; c56_24_through_bolt_m24x70_washe s3000; c30_24_through_bolt_m24x70_washe s3000 |
| 7 | washer_on_bolt x washer x flat x step_limit x done x grasp_missx3+ x perc_ok x washer_m33 | 12 | 1175 | unknown (no truth row) | Alex (washer-on-bolt) | c49_28_onbolt_washer_m33_bolt_m3 s3003 wide; c37_28_onbolt_washer_m33_bolt_m3 s3003 wide; c33_28_onbolt_washer_m33_bolt_m3 s3001 |
| 8 | tray x nut x flat x step_limit x done x grasp_missx3+ x perc_ok x nut_m16 | 12 | 1158 | PERCEPTION (truth ok 1/1) | Ian (perception) | c32_35_size_nut s3003 wide; c47_34_size_nut s3002; c57_04_tray_nut_m16 s3002 |
| 9 | nut_in_pocket x nut x flat x step_limit x done x grasp_missx3+ x perc_ok x nut_m24 | 9 | 875 | PERCEPTION (truth ok 1/1) | Ian (perception) | c41_35_size_nut s3003 wide; c58_16_hex_nut_m24 s3003 wide; c40_16_hex_nut_m24 s3000 |
| 10 | bolt_in_hole x bolt x standing x step_limit x descend x regrasp_laydown x perc_ok x bolt_m30x100 | 9 | 874 | PERCEPTION (truth ok 2/2) | Alex (M30 lying bolt) / Ian (perception) | c44_38_multi2_1 s3003 wide; c50_15_bore_bolt_m30x100 s3001; c58_15_bore_bolt_m30x100 s3002 |
| 11 | washer_over_hole x washer x flat x step_limit x done x no_ik x perc_ok x washer_m33 | 9 | 845 | PERCEPTION (truth ok 2/2) | Ian (perception) | c30_24_through_bolt_m24x70_washe s3001; c38_24_through_bolt_m24x70_washe s3000; c55_24_through_bolt_m24x70_washe s3003 wide |
| 12 | nut_in_pocket x nut x on_edge x step_limit x done x pocket_stall x wrong_kit x nut_m30 | 8 | 772 | unknown (no truth row) | Ian (perception)? (no truth twin) | c50_35_size_nut s3001; c32_42_multi2_5 s3002; c55_17_hex_nut_m30 s3002 |
| 13 | nut_in_pocket x nut x flat x step_limit x done x pocket_stall x wrong_kit x nut_m36 | 8 | 757 | PERCEPTION (truth ok 1/1) | Ian (perception) | c30_18_hex_nut_m36 s3000; c48_18_hex_nut_m36 s3001; c39_18_hex_nut_m36 s3003 wide |
| 14 | nut_in_pocket x nut x flat x step_limit x done x pocket_stall x goal_missing x nut_m24 | 8 | 755 | PERCEPTION (truth ok 2/2) | planner (Ian) | c49_32_sort_nuts s3003 wide; c43_32_sort_nuts s3002; c47_32_sort_nuts s3001 |
| 15 | tray x nut x flat x step_limit x done x on_edge_unflipped x perc_ok x nut_m16 | 7 | 690 | unknown (no truth row) | Tejas G1 (on-edge/leaning pickup) | c38_04_tray_nut_m16 s3003 wide; c32_04_tray_nut_m16 s3002; c32_35_size_nut s3000 |
| 16 | bolt_in_hole x bolt x standing x step_limit x approach x regrasp_laydown x perc_ok x bolt_m30x100 | 7 | 672 | unknown (no truth row) | Alex (M30 lying bolt) | c43_41_multi2_4 s3003 wide; c33_15_bore_bolt_m30x100 s3002; c54_15_bore_bolt_m30x100 s3003 wide |
| 17 | bolt_in_hole x bolt x lying x step_limit x laydown x regrasp_laydown x perc_ok x bolt_m30x100 | 7 | 670 | PERCEPTION (truth ok 2/2) | Alex (M30 lying bolt) / Ian (perception) | c35_15_bore_bolt_m30x100 s3000; c59_15_bore_bolt_m30x100 s3003 wide; c32_15_bore_bolt_m30x100 s3000 |
| 18 | bolt_in_hole x bolt x standing x step_limit x done x placed_stale x perc_ok x bolt_m30x100 | 7 | 634 | PERCEPTION (truth ok 1/1) | Alex (stale-track reset) | c55_15_bore_bolt_m30x100 s3001; c55_33_size_bolt s3000; c52_43_multi2_6 s3003 wide |
| 19 | tray x bolt x lying x step_limit x done x grasp_missx3+ x wrong_kit x bolt_m24x70 | 5 | 498 | unknown (no truth row) | Ian (perception)? (no truth twin) | c33_01_tray_bolt_m24x70 s3001; c45_01_tray_bolt_m24x70 s3000; c56_01_tray_bolt_m24x70 s3001 |
| 20 | bolt_in_hole x bolt x standing x step_limit x laydown x regrasp_laydown x perc_ok x bolt_m30x100 | 5 | 495 | PERCEPTION (truth ok 1/1) | Alex (M30 lying bolt) / Ian (perception) | c45_15_bore_bolt_m30x100 s3001; cov_bolt_m30_hole s3002; c34_15_bore_bolt_m30x100 s3001 |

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

- camera episodes: 657; success 180/657 (27.4%); mean points 28.2 [24.9, 31.5] (95% CI, n=657)
- failures (unsuccessful or < 0.6 x reference points): 477; points lost 46763 (71.2 per episode)
- end_reason: {'step_limit': 475, 'success': 180, 'protective_stop': 2}
- truth rows joined: 0 (truth success 0/0)

Factor breakdown:

| factor | n | success | mean pts |
|---|---|---|---|
| class=1goal | 96 | 37.5% | 38.8 |
| class=1goal+decoy | 310 | 40.6% | 40.5 |
| class=2goal-ordered | 47 | 2.1% | 4.3 |
| class=2goal-ordered+decoy | 45 | 0.0% | 3.2 |
| class=2goal-unordered | 29 | 13.8% | 15.9 |
| class=2goal-unordered+decoy | 53 | 18.9% | 17.7 |
| class=3goal-ordered | 31 | 3.2% | 5.7 |
| class=3goal-ordered+decoy | 7 | 14.3% | 13.2 |
| class=3goal-unordered | 24 | 0.0% | 4.5 |
| class=3goal-unordered+decoy | 15 | 6.7% | 9.8 |
| pack=v4 | 657 | 27.4% | 28.2 |
| perturb=blur:0.6 | 237 | 31.6% | 32.5 |
| perturb=blur:1 | 121 | 26.4% | 27.3 |
| perturb=noise:0.5 | 89 | 32.6% | 33.0 |
| perturb=noise:1 | 66 | 6.1% | 7.0 |
| perturb=table_z:1 | 144 | 27.8% | 28.8 |
| profile=public | 657 | 27.4% | 28.2 |
| small_part_goal=no | 423 | 38.3% | 38.5 |
| small_part_goal=yes | 234 | 7.7% | 9.7 |

Goal-level met rate (worst first):

| goal kind | kit | goals (camera) | met (camera) | goals (truth state) | met (truth state) |
|---|---|---|---|---|---|
| washer_over_hole | washer_m20 | 44 | 0% | 35 | 0% |
| bolt_through_washer | bolt_m16x50 | 13 | 0% | 8 | 0% |
| tray | nut_m12 | 59 | 0% | 49 | 0% |
| tray | washer_m12 | 44 | 0% | 47 | 0% |
| bolt_through_washer | bolt_m24x70 | 12 | 0% | 11 | 100% |
| bolt_through_washer | bolt_m30x100 | 11 | 0% | 13 | 85% |
| washer_on_bolt | washer_m16 | 11 | 0% | 5 | 0% |
| bolt_in_hole | bolt_m30x100 | 53 | 2% | 54 | 98% |
| tray | washer_m16 | 51 | 4% | 43 | 0% |
| washer_on_bolt | washer_m20 | 12 | 8% | 14 | 0% |
| washer_over_hole | washer_m33 | 80 | 18% | 94 | 97% |
| nut_in_pocket | nut_m30 | 61 | 26% | 47 | 100% |
| nut_in_pocket | nut_m36 | 46 | 30% | 48 | 100% |
| bolt_in_hole | bolt_m24x70 | 46 | 33% | 49 | 100% |
| nut_in_pocket | nut_m24 | 41 | 34% | 51 | 100% |
| tray | nut_m16 | 49 | 41% | 58 | 97% |
| bolt_in_hole | bolt_m16x50 | 56 | 43% | 58 | 100% |
| washer_on_bolt | washer_m33 | 12 | 50% | 13 | 100% |
| tray | nut_m36 | 23 | 57% | 14 | 100% |
| tray | nut_m20 | 56 | 57% | 37 | 97% |
| tray_standing | bolt_m30x100 | 12 | 58% | 10 | 100% |
| tray | washer_m20 | 48 | 60% | 23 | 70% |
| tray_standing | bolt_m16x50 | 13 | 62% | 18 | 100% |
| tray | nut_m30 | 21 | 62% | 18 | 100% |
| tray | bolt_m16x50 | 22 | 64% | 18 | 100% |
| tray | nut_m24 | 20 | 75% | 19 | 100% |
| tray | bolt_m30x100 | 16 | 81% | 31 | 97% |
| tray | bolt_m24x70 | 22 | 82% | 16 | 100% |
| tray | washer_m33 | 31 | 84% | 18 | 100% |

### Top 10 clusters by points lost (goal kind x part kit x end_reason x key event; perception@plan as a column)

| # | goal kind | part | end_reason | key event | perception@plan (top) | n | pts lost | % of lost | truth label | last phase (top) | start pose | owner | repro (task seed) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | tray | washer_m16 | step_limit | grasp_miss | dup_track 9, ok 8 | 26 | 2527 | 5.4 | unknown (no truth row) | done 24, approach 1 | flat 25, ? 1 | Ian (perception)? (no truth twin) | c62_10_tray_washer_m16 s3101 [noise:0.5]; c60_10_tray_washer_m16 s3101 [blur:0.6]; c61_36_size_washer s3101 [blur:0.6] |
| 2 | tray | washer_m12 | step_limit | grasp_miss | dup_track 8, pos_err>25mm 6 | 24 | 2352 | 5.0 | unknown (no truth row) | done 22, close 2 | flat 24 | Ian (perception)? (no truth twin) | c61_09_tray_washer_m12 s3101 [noise:0.5]; c63_09_tray_washer_m12 s3100 [noise:0.5]; c68_36_size_washer s3100 [blur:0.6] |
| 3 | tray | nut_m12 | step_limit | grasp_miss | pos_err>25mm 6, dup_track 4 | 20 | 1958 | 4.2 | unknown (no truth row) | done 13, close 5 | flat 14, ? 3 | Ian (perception)? (no truth twin) | c62_03_tray_nut_m12 s3100 [noise:0.5]; c65_03_tray_nut_m12 s3100 [blur:0.6]; c67_35_size_nut s3100 [blur:0.6] |
| 4 | washer_over_hole | washer_m33 | step_limit | placed_stale | dup_track 6, ok 6 | 16 | 1541 | 3.3 | unknown (no truth row) | done 16 | flat 16 | Ian (perception)? (no truth twin) | c61_25_through_bolt_m30x100_wash s3100 [blur:1]; c64_20_over_washer_m33_bore_m24 s3101 [blur:1]; c61_20_over_washer_m33_bore_m24 s3101 [table_z:1] |
| 5 | bolt_in_hole | bolt_m30x100 | step_limit | regrasp_laydown | ok 7, dup_track 5 | 15 | 1440 | 3.1 | unknown (no truth row) | release 3, descend 3 | standing 9, lying 6 | Alex (M30 lying bolt) | c65_15_bore_bolt_m30x100 s3101 [blur:0.6]; c64_15_bore_bolt_m30x100 s3101 [blur:1]; c64_33_size_bolt s3101 [table_z:1] |
| 6 | tray | nut_m12 | step_limit | on_edge_unflipped | dup_track 4, pos_err>25mm 3 | 14 | 1359 | 2.9 | unknown (no truth row) | done 10, approach 3 | flat 9, ? 3 | Ian (perception)? (no truth twin) | c68_03_tray_nut_m12 s3101 [blur:0.6]; c60_03_tray_nut_m12 s3101 [blur:1]; c61_34_size_nut s3101 [noise:0.5] |
| 7 | washer_over_hole | washer_m33 | step_limit | grasp_miss | dup_track 3, wrong_kit 3 | 13 | 1265 | 2.7 | unknown (no truth row) | done 8, approach 2 | flat 12, ? 1 | Ian (perception)? (no truth twin) | c68_21_over_washer_m33_bore_m30 s3100 [blur:0.6]; c61_21_over_washer_m33_bore_m30 s3100 [noise:1]; c62_21_over_washer_m33_bore_m30 s3100 [blur:1] |
| 8 | bolt_in_hole | bolt_m16x50 | step_limit | grasp_miss | pos_err>25mm 3, ok 3 | 12 | 1162 | 2.5 | unknown (no truth row) | done 8, relook 2 | tilted 4, lying 4 | Ian (perception)? (no truth twin) | c63_44_multi2o_0 s3100 [noise:0.5]; c64_31_sort_bolts s3100 [table_z:1]; c64_43_multi2_6 s3101 [table_z:1] |
| 9 | washer_over_hole | washer_m33 | step_limit | none | goal_missing 11 | 11 | 1100 | 2.4 | unknown (no truth row) | done 11 | flat 8, ? 3 | planner (Ian)? (no truth twin) | c62_19_over_washer_m33_bore_m16 s3101 [noise:1]; c61_19_over_washer_m33_bore_m16 s3100 [blur:0.6]; c64_19_over_washer_m33_bore_m16 s3101 [blur:0.6] |
| 10 | washer_over_hole | washer_m20 | step_limit | grasp_miss | goal_missing 4, dup_track 3 | 11 | 1074 | 2.3 | unknown (no truth row) | done 10, relook 1 | flat 11 | Ian (perception)? (no truth twin) | c62_38_multi2_1 s3100 [noise:0.5]; c62_51_multi3_2 s3100 [blur:1]; c70_40_multi2_3 s3101 [blur:0.6] |

Clusters that appear ONLY under stress (absent from the base census): 14, 1899 pts lost

### Stress-only clusters

| # | goal kind | part | end_reason | key event | perception@plan (top) | n | pts lost | % of lost | truth label | last phase (top) | start pose | owner | repro (task seed) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | tray | washer_m16 | step_limit | dropped | wrong_kit 1, pos_err>25mm 1 | 3 | 300 | 0.6 | unknown (no truth row) | approach 2, lift 1 | flat 3 | Ian (perception)? (no truth twin) | c60_47_multi2o_3 s3100 [table_z:1]; c63_10_tray_washer_m16 s3100 [table_z:1]; c64_46_multi2o_2 s3100 [table_z:1] |
| 2 | tray | nut_m12 | step_limit | none | goal_missing 2 | 2 | 200 | 0.4 | unknown (no truth row) | done 2 | ? 2 | planner (Ian)? (no truth twin) | c63_03_tray_nut_m12 s3100 [noise:1]; c63_40_multi2_3 s3100 [table_z:1] |
| 3 | tray | washer_m16 | step_limit | none | goal_missing 2 | 2 | 200 | 0.4 | unknown (no truth row) | done 2 | ? 1, flat 1 | planner (Ian)? (no truth twin) | c60_10_tray_washer_m16 s3100 [noise:1]; c61_10_tray_washer_m16 s3100 [blur:1] |
| 4 | tray | washer_m20 | step_limit | none | goal_missing 2 | 2 | 200 | 0.4 | unknown (no truth row) | done 2 | ? 1, flat 1 | planner (Ian)? (no truth twin) | c62_42_multi2_5 s3100 [noise:1]; c60_11_tray_washer_m20 s3101 [blur:1] |
| 5 | tray | bolt_m30x100 | step_limit | none | goal_missing 1 | 1 | 100 | 0.2 | unknown (no truth row) | done 1 | ? 1 | planner (Ian)? (no truth twin) | c61_02_tray_bolt_m30x100 s3100 [noise:0.5] |
| 6 | tray_standing | bolt_m30x100 | step_limit | none | goal_missing 1 | 1 | 100 | 0.2 | unknown (no truth row) | done 1 | ? 1 | planner (Ian)? (no truth twin) | c62_30_stand_bolt_m30x100 s3101 [noise:0.5] |
| 7 | tray | washer_m33 | step_limit | placed_stale | wrong_kit 1 | 1 | 100 | 0.2 | unknown (no truth row) | done 1 | flat 1 | Ian (perception)? (no truth twin) | c60_12_tray_washer_m33 s3101 [noise:1] |
| 8 | tray | nut_m36 | step_limit | none | goal_missing 1 | 1 | 100 | 0.2 | unknown (no truth row) | done 1 | ? 1 | planner (Ian)? (no truth twin) | c61_46_multi2o_2 s3100 [noise:1] |
| 9 | tray | washer_m33 | step_limit | none | goal_missing 1 | 1 | 100 | 0.2 | unknown (no truth row) | done 1 | ? 1 | planner (Ian)? (no truth twin) | c62_12_tray_washer_m33 s3100 [noise:1] |
| 10 | tray | bolt_m16x50 | step_limit | path_blocked | wrong_part 1 | 1 | 100 | 0.2 | unknown (no truth row) | done 1 | ? 1 | Ian (perception)? (no truth twin) | c62_00_tray_bolt_m16x50 s3100 [blur:0.6] |

Rate per 100 episodes, hard vs base (top hard clusters):

| cluster | hard n/100 | base n/100 | hard lost/ep | base lost/ep |
|---|---|---|---|---|
| tray x washer_m16 x step_limit x grasp_miss | 3.96 | 4.66 | 3.85 | 4.55 |
| tray x washer_m12 x step_limit x grasp_miss | 3.65 | 4.53 | 3.58 | 4.42 |
| tray x nut_m12 x step_limit x grasp_miss | 3.04 | 3.87 | 2.98 | 3.77 |
| washer_over_hole x washer_m33 x step_limit x placed_stale | 2.44 | 3.99 | 2.35 | 3.80 |
| bolt_in_hole x bolt_m30x100 x step_limit x regrasp_laydown | 2.28 | 3.78 | 2.19 | 3.65 |
| tray x nut_m12 x step_limit x on_edge_unflipped | 2.13 | 0.94 | 2.07 | 0.90 |
| washer_over_hole x washer_m33 x step_limit x grasp_miss | 1.98 | 0.91 | 1.93 | 0.87 |
| bolt_in_hole x bolt_m16x50 x step_limit x grasp_miss | 1.83 | 0.33 | 1.77 | 0.32 |
| washer_over_hole x washer_m33 x step_limit x none | 1.67 | 0.85 | 1.67 | 0.84 |
| washer_over_hole x washer_m20 x step_limit x grasp_miss | 1.67 | 1.15 | 1.63 | 1.12 |

### Fine clusters (top 20: + start pose x last phase x perception@plan)

| # | signature | n | pts lost | truth label | owner | repro |
|---|---|---|---|---|---|---|
| 1 | tray x washer x flat x step_limit x done x grasp_missx3+ x dup_track x washer_m16 | 9 | 858 | unknown (no truth row) | Ian (perception)? (no truth twin) | c62_10_tray_washer_m16 s3101 [noise:0.5]; c60_10_tray_washer_m16 s3101 [blur:0.6]; c61_36_size_washer s3101 [blur:0.6] |
| 2 | washer_over_hole x washer x flat x step_limit x done x none x goal_missing x washer_m33 | 8 | 800 | unknown (no truth row) | planner (Ian)? (no truth twin) | c62_19_over_washer_m33_bore_m16 s3101 [noise:1]; c61_19_over_washer_m33_bore_m16 s3100 [blur:0.6]; c64_19_over_washer_m33_bore_m16 s3101 [blur:0.6] |
| 3 | washer_over_hole x washer x flat x step_limit x done x none x goal_missing x washer_m20 | 7 | 700 | unknown (no truth row) | planner (Ian)? (no truth twin) | c60_23_through_bolt_m16x50_washe s3101 [noise:0.5]; c61_23_through_bolt_m16x50_washe s3101 [noise:1]; c62_22_over_washer_m20_bore_m16 s3100 [noise:1] |
| 4 | tray x washer x flat x step_limit x done x grasp_missx3+ x dup_track x washer_m12 | 7 | 685 | unknown (no truth row) | Ian (perception)? (no truth twin) | c61_09_tray_washer_m12 s3101 [noise:0.5]; c63_09_tray_washer_m12 s3100 [noise:0.5]; c68_36_size_washer s3100 [blur:0.6] |
| 5 | tray x washer x flat x step_limit x done x grasp_missx3+ x perc_ok x washer_m16 | 7 | 683 | unknown (no truth row) | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c65_10_tray_washer_m16 s3101 [blur:0.6]; c64_10_tray_washer_m16 s3101 [blur:1]; c61_10_tray_washer_m16 s3101 [table_z:1] |
| 6 | washer_over_hole x washer x flat x step_limit x done x placed_stale x dup_track x washer_m33 | 6 | 575 | unknown (no truth row) | Ian (perception)? (no truth twin) | c62_19_over_washer_m33_bore_m16 s3100 [table_z:1]; c63_21_over_washer_m33_bore_m30 s3100 [blur:0.6]; c66_19_over_washer_m33_bore_m16 s3100 [blur:0.6] |
| 7 | washer_over_hole x washer x flat x step_limit x done x placed_stale x perc_ok x washer_m33 | 6 | 575 | unknown (no truth row) | Alex (stale-track reset) | c66_20_over_washer_m33_bore_m24 s3101 [table_z:1]; c61_21_over_washer_m33_bore_m30 s3101 [blur:0.6]; c62_20_over_washer_m33_bore_m24 s3101 [noise:0.5] |
| 8 | nut_in_pocket x nut x ? x step_limit x done x none x goal_missing x nut_m30 | 5 | 500 | unknown (no truth row) | planner (Ian)? (no truth twin) | c60_35_size_nut s3100 [noise:1]; c60_17_hex_nut_m30 s3101 [noise:1]; c62_17_hex_nut_m30 s3100 [noise:1] |
| 9 | tray x washer x flat x step_limit x done x grasp_missx3+ x pos_err>25mm x washer_m12 | 5 | 492 | unknown (no truth row) | Ian (perception)? (no truth twin) | c62_09_tray_washer_m12 s3101 [noise:1]; c65_09_tray_washer_m12 s3100 [blur:1]; c60_09_tray_washer_m12 s3101 [table_z:1] |
| 10 | tray x washer x flat x step_limit x done x grasp_missx3+ x perc_ok x washer_m12 | 5 | 482 | unknown (no truth row) | Tejas G1 (small-part grasp) + Alex (watchdog: stop looping) | c64_09_tray_washer_m12 s3101 [blur:0.6]; c69_09_tray_washer_m12 s3101 [blur:0.6]; c65_09_tray_washer_m12 s3101 [table_z:1] |
| 11 | washer_on_bolt x washer x flat x step_limit x done x grasp_missx3+ x dup_track x washer_m33 | 4 | 395 | unknown (no truth row) | Ian (perception)? (no truth twin) | c60_28_onbolt_washer_m33_bolt_m3 s3100 [blur:0.6]; c70_28_onbolt_washer_m33_bolt_m3 s3100 [blur:0.6]; c61_28_onbolt_washer_m33_bolt_m3 s3100 [table_z:1] |
| 12 | tray x washer x flat x step_limit x done x grasp_missx3+ x goal_missing x washer_m12 | 4 | 394 | unknown (no truth row) | planner (Ian)? (no truth twin) | c61_44_multi2o_0 s3100 [blur:0.6]; c64_48_multi2o_4 s3101 [table_z:1]; c66_51_multi3_2 s3101 [blur:0.6] |
| 13 | tray x washer x flat x step_limit x done x grasp_missx3+ x pos_err>25mm x washer_m16 | 4 | 390 | unknown (no truth row) | Ian (perception)? (no truth twin) | c62_36_size_washer s3100 [blur:1]; c64_36_size_washer s3100 [table_z:1]; c62_52_multi3o_0 s3101 [blur:0.6] |
| 14 | washer_over_hole x washer x ? x step_limit x done x none x goal_missing x washer_m33 | 3 | 300 | unknown (no truth row) | planner (Ian)? (no truth twin) | c60_21_over_washer_m33_bore_m30 s3100 [noise:0.5]; c60_20_over_washer_m33_bore_m24 s3100 [noise:1]; c65_19_over_washer_m33_bore_m16 s3100 [blur:1] |
| 15 | tray x nut x flat x step_limit x done x grasp_missx3+ x dup_track x nut_m12 | 3 | 300 | unknown (no truth row) | Ian (perception)? (no truth twin) | c62_03_tray_nut_m12 s3100 [noise:0.5]; c65_03_tray_nut_m12 s3100 [blur:0.6]; c67_35_size_nut s3100 [blur:0.6] |
| 16 | nut_in_pocket x nut x ? x step_limit x done x none x goal_missing x nut_m24 | 3 | 300 | unknown (no truth row) | planner (Ian)? (no truth twin) | c61_16_hex_nut_m24 s3100 [noise:1]; c68_16_hex_nut_m24 s3100 [blur:0.6]; c64_16_hex_nut_m24 s3100 [table_z:1] |
| 17 | tray x nut x ? x step_limit x done x none x goal_missing x nut_m16 | 3 | 300 | unknown (no truth row) | planner (Ian)? (no truth twin) | c60_50_multi3_1 s3100 [noise:1]; c61_38_multi2_1 s3101 [noise:1]; c62_04_tray_nut_m16 s3101 [noise:1] |
| 18 | nut_in_pocket x nut x ? x step_limit x done x none x goal_missing x nut_m36 | 3 | 300 | unknown (no truth row) | planner (Ian)? (no truth twin) | c60_42_multi2_5 s3101 [noise:1]; c61_18_hex_nut_m36 s3101 [noise:1] |
| 19 | washer_on_bolt x washer x flat x step_limit x done x grasp_missx3+ x wrong_kit x washer_m16 | 3 | 300 | unknown (no truth row) | Ian (perception)? (no truth twin) | c61_26_onbolt_washer_m16_bolt_m1 s3100 [noise:1]; c66_26_onbolt_washer_m16_bolt_m1 s3101 [blur:0.6]; c62_26_onbolt_washer_m16_bolt_m1 s3100 [blur:1] |
| 20 | washer_on_bolt x washer x flat x step_limit x done x none x goal_missing x washer_m20 | 3 | 300 | unknown (no truth row) | planner (Ian)? (no truth twin) | c62_27_onbolt_washer_m20_bolt_m1 s3100 [noise:1]; c69_27_onbolt_washer_m20_bolt_m1 s3100 [blur:0.6]; c61_27_onbolt_washer_m20_bolt_m1 s3101 [blur:1] |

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
