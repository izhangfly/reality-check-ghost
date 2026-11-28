# Perception error atlas: camera path vs truth on hidden-like stand-ins (28 Nov)

**What was measured.** The judged teacher package (`submission/teacher`, `policy.teacher:TeacherPolicy`, its own
`ghost.perception`) on team main ce1f7b5 + Ian's PR #36 head ac891b7 (merged locally for the run, not in this branch),
detector det_real_v3, engine pack 60b22ac (safety box on). Tasks: configs/fastener_tasks_v3 (26) + v4 stand-ins
(54, origin/hidden-standins-v4) x FRESH seeds 1200-1211, every (task, seed) on BOTH the public and the wide scene
profile (v4 `profiles/eval.json`): **1920 camera-path episodes, each paired with a truth-state run of the same
(task, seed, profile)** (1920 more). Tool: `tools/perception_atlas.py` (eval-only hooks on the Estimator and the
Teacher, no policy change). Raw rows: `/home/deploy/team/results/atlas_r{1,2}_{cam,truth}.jsonl` (r1 = seeds
1200-1205 public / 1206-1211 wide, r2 = the other way round).

    RC_ENGINE=<pack-60b22ac>/engine RC_WEIGHTS_DIR=<det_real_v3> RC_MODAL_GPU=L40S,A100,A10G RC_MODAL_GPUS=6 \
        modal run tools/perception_atlas.py --seeds 1200-1211 --out <results>/atlas_r1            # + --profile swap -> r2
    python tools/perception_atlas.py report --cam atlas_r1_cam.jsonl atlas_r2_cam.jsonl \
        --truth atlas_r1_truth.jsonl atlas_r2_truth.jsonl --out notes/PERCEPTION_ATLAS.md

**Headline (n=1920 paired, stand-ins = training-like data, not hidden-task numbers):** truth 73.7 pts (77% success)
vs camera 51.6 pts (54%): **perception costs 22.1 pts/episode**. v3: 91.9 -> 70.9; v4: 64.9 -> 42.3. Public and wide
profiles cost about the same (20.8 vs 23.3 pts). Fixture/seat estimates are NOT the problem (fixture xy 1.3 mm median,
p90 2.5; 0/1920 episodes > 5 mm; goal-seat error has ~0 excess harm).

## Top error classes and suggested owners (points lost per episode, all 1920 episodes)

| # | error class (evidence: section) | pts/ep | suggested owner |
|---|---|---|---|
| 1 | **Lying-bolt wrist re-look along-axis bias**: after the 1st re-look a lying bolt sits +5.7 / +7.4 / +8.4 mm toward the head (M16/M24/M30; 95-99% same sign, n=161-209); the tripods alone are -3 to -6 mm. The in-hand frame inherits it (+5 to +7 mm at release). Drives "in-hand error at release: bolt_m30x100/lying" (1.49) and "grasp aim error: bolt_m24x70/lying" (0.60). `LYING_BOLT_ALONG_BIAS = -0.077` over-corrects: a value near 0 would centre the re-look (2b) | ~2.1 | Ian (perception, PR #36) |
| 2 | **Met but fewer points** (speed/precision): camera path needs 1.3-2x the steps (nut_m24 hex 870 vs 572, bolt_m16 bore 966 vs 607) and seats nuts at 1.6-1.8 mm vs 0.6-0.8 mm on truth (7b) | 3.26 | Tejas (re-look count/approach) + Ian (nut re-look precision) |
| 3 | **Size class wrong**: M24 bolt read as M30 (38/384 = 10%); nut M20 22% wrong (M24 24, M16 19), nut M30 -> M24/M36 10%; re-look resizing makes it worse (77 broke vs 21 fixed; nut outline AF reading on on-edge/flat nuts M24->M20/M36) (3) | 2.84 | Ian/Sam (detector classes, MEASURE_NUT_SIZE) |
| 4 | **Standing M30 bolt not found / > 6 cm off at step 0** (43-45% of standing M30s missed, about half of those seen > 6 cm away; 48/456 M30s missed overall): partner of washer_on_bolt goals (0.79) + own goals (0.31) (2, 3) | ~1.1 | Ian (perception: "standing bolt sometimes not found") |
| 5 | **Leaning bolts read as standing** at step 0 (134/174); leaning M30: goal met 26-30% vs 100% truth; in-hand error at release 8.3-8.6 mm median (0.76 of the ~1.4); leaning M16 re-look -5 mm toward the tip (2b) | ~1.4 | Ian (lean model / pose class) |
| 6 | **Planner on correct parts** (empty plan for over-washer tasks v4_19/v4_22, multi-goal plans missing goals, part sent to another seat): 89 goals (2.23); truth runs use the task's goals, so this is planner cost, not perception | 2.23 | Ian (planner) |
| 7 | **On-edge nuts**: flat nuts read on-edge 261/1498, on-edge read flat 142/478; on-edge M30/M36 not detected 15-17% at step 0 and aim p90 37-44 mm, axis off by 90 deg at p90 (2) | ~2.0 | Ian (on-edge nuts, his next item) |
| 8 | **Grasp loops** (3+ grasp tries with an OK aim): the strongest single harm condition (73% unmet vs 25%); mostly M12 nut / M12-M16 washers, which truth also fails (teacher-unsupported, PR #43) and the lying M16 bolt loop | 0.99 | Tejas (skills) |
| 9 | **Track management after release**: 31% of refresh checks find a tracked part > 2 cm from where it really is (stale tracks 0.48, far jumps 0.64); 2920 duplicate/new names in 1303/1920 episodes; verify re-looks after release "no match" 50-100% for placed nuts/washers (6) | ~1.1 | stale-track-reset agent + Ian |
| 10 | Safety stops on the camera path only (13 episodes, 0.51) | 0.51 | Tejas (governor) |

Caveats: the error chain attributes each unmet goal to the FIRST error found (detection -> size -> plan -> seat ->
aim -> in-hand -> loop -> stale), so co-occurring later errors are not counted; thresholds are in `TH` in the tool.
"Points lost" only counts episodes where truth scored more. Kits truth also fails (M12 nut, M12/M16 washers: truth 0%)
show up with `truth also unmet` > 0 and are not perception.

---


Episodes: 1920 camera-path (Counter({'wide': 960, 'public': 960})), 1920 truth; paired 1920. Crashed/errored camera episodes: 0.

Paired means: truth 73.7 pts (77% success) vs camera 51.6 pts (54%); perception costs 22.1 pts/episode.

- public: n=960, truth 73.5 vs camera 52.7 pts; success 77% vs 55%
- wide: n=960, truth 73.8 vs camera 50.5 pts; success 78% vs 53%

## Generated: 1. Error classes ranked by points lost

Each unmet goal of a camera episode gets the FIRST error in its chain (missed at step 0 -> size class -> plan -> seat/fixture -> grasp aim (teacher's estimate at gripper close vs truth: > 6 mm across a bolt's axis / any direction for nuts and washers, along a bolt's axis > 15 mm, or axis > 20 deg) -> in-hand at release (> 4 mm) -> stale track). Points lost = truth-run points minus camera points of the same (task, seed, profile), split over the episode's goals that truth met and the camera missed. `truth also unmet` = goals the truth run missed too (not perception).

| rank | error class | unmet goals | of which truth also unmet | public / wide | episodes | points lost (sum) | pts lost / episode (all eps) |
|---|---|---|---|---|---|---|---|
| 1 | all goals met, fewer points (precision / speed / extra moves) | 0 | 0 | 338 / 331 | 669 | 6250 | 3.26 |
| 2 | in-hand error at release: bolt_m30x100/lying | 54 | 6 | 28 / 26 | 54 | 2866 | 1.49 |
| 3 | size class wrong: bolt_m24x70 | 33 | 0 | 12 / 21 | 33 | 2435 | 1.27 |
| 4 | partner part missed/mislocated at step 0: bolt_m30x100/standing (goal washer_m33) | 19 | 3 | 10 / 9 | 19 | 1514 | 0.79 |
| 5 | in-hand error at release: bolt_m30x100/leaning | 20 | 0 | 10 / 10 | 20 | 1468 | 0.76 |
| 6 | in-hand error at release: washer_m20/lying | 46 | 33 | 24 / 22 | 46 | 1413 | 0.74 |
| 7 | planner (step-0 parts right): goal absent from plan | 27 | 9 | 12 / 15 | 27 | 1339 | 0.70 |
| 8 | planner (step-0 parts right): part planned to another destination | 27 | 7 | 15 / 12 | 24 | 1285 | 0.67 |
| 9 | track jumped to a far detection (> 10 cm) | 68 | 39 | 36 / 32 | 68 | 1228 | 0.64 |
| 10 | planner (step-0 parts right): empty plan | 21 | 8 | 11 / 10 | 21 | 1179 | 0.61 |
| 11 | grasp aim error: bolt_m24x70/lying | 20 | 0 | 13 / 7 | 20 | 1145 | 0.60 |
| 12 | seat/fixture error | 21 | 0 | 7 / 14 | 19 | 1091 | 0.57 |
| 13 | size class wrong: nut_m24 | 19 | 0 | 7 / 12 | 19 | 1020 | 0.53 |
| 14 | safety stop | 29 | 1 | 15 / 14 | 13 | 978 | 0.51 |
| 15 | stale track (2-10 cm) | 22 | 0 | 11 / 11 | 20 | 924 | 0.48 |
| 16 | grasp aim error: bolt_m16x50/standing | 18 | 0 | 11 / 7 | 18 | 849 | 0.44 |
| 17 | size class wrong: nut_m30 | 15 | 1 | 7 / 8 | 15 | 844 | 0.44 |
| 18 | not detected at step 0: nut_m30/on_edge | 8 | 0 | 4 / 4 | 8 | 807 | 0.42 |
| 19 | grasp aim error: nut_m30/on_edge | 10 | 0 | 7 / 3 | 10 | 804 | 0.42 |
| 20 | grasp aim error: nut_m36/on_edge | 13 | 0 | 6 / 7 | 13 | 797 | 0.42 |
| 21 | not detected at step 0: nut_m36/on_edge | 15 | 0 | 6 / 9 | 15 | 701 | 0.37 |
| 22 | in-hand error at release: bolt_m30x100/standing | 10 | 0 | 6 / 4 | 10 | 686 | 0.36 |
| 23 | not detected at step 0: bolt_m16x50/lying | 7 | 0 | 4 / 3 | 7 | 684 | 0.36 |
| 24 | in-hand error at release: bolt_m16x50/lying | 19 | 11 | 10 / 9 | 19 | 675 | 0.35 |
| 25 | grasp aim error: nut_m16/on_edge | 9 | 1 | 4 / 5 | 9 | 619 | 0.32 |
| 26 | grasp aim error: nut_m30/lying | 8 | 0 | 4 / 4 | 8 | 610 | 0.32 |
| 27 | not detected at step 0: bolt_m30x100/standing | 10 | 0 | 5 / 5 | 10 | 592 | 0.31 |
| 28 | size class wrong: nut_m36 | 10 | 1 | 4 / 6 | 10 | 527 | 0.27 |
| 29 | grasp aim error: washer_m33/lying | 7 | 0 | 2 / 5 | 7 | 476 | 0.25 |
| 30 | planner (step-0 parts right): destination planned for another part | 14 | 4 | 8 / 6 | 14 | 474 | 0.25 |
| 31 | not detected at step 0: bolt_m16x50/standing | 5 | 0 | 2 / 3 | 5 | 442 | 0.23 |
| 32 | grasp aim error: nut_m24/lying | 9 | 0 | 3 / 6 | 9 | 436 | 0.23 |
| 33 | in-hand error at release: nut_m16/lying | 5 | 0 | 2 / 3 | 5 | 426 | 0.22 |
| 34 | not detected at step 0: nut_m24/on_edge | 6 | 0 | 2 / 4 | 6 | 392 | 0.20 |
| 35 | grasp loop (3+ grasp tries, aim ok): bolt_m16x50/lying | 8 | 2 | 3 / 5 | 8 | 374 | 0.19 |
| 36 | mislocated > 6 cm at step 0: nut_m30/on_edge | 5 | 0 | 1 / 4 | 5 | 373 | 0.19 |
| 37 | in-hand error at release: bolt_m16x50/standing | 14 | 0 | 6 / 8 | 14 | 360 | 0.19 |
| 38 | in-hand error at release: bolt_m24x70/lying | 6 | 0 | 4 / 2 | 6 | 313 | 0.16 |
| 39 | grasp aim error: bolt_m30x100/lying | 4 | 0 | 1 / 3 | 4 | 280 | 0.15 |
| 40 | grasp aim error: nut_m24/on_edge | 4 | 0 | 1 / 3 | 4 | 274 | 0.14 |
| 41 | grasp aim error: bolt_m24x70/leaning | 5 | 0 | 0 / 5 | 5 | 253 | 0.13 |
| 42 | grasp aim error: nut_m20/on_edge | 10 | 0 | 6 / 4 | 10 | 244 | 0.13 |
| 43 | grasp aim error: bolt_m16x50/lying | 4 | 1 | 2 / 2 | 4 | 242 | 0.13 |
| 44 | grasp loop (3+ grasp tries, aim ok): bolt_m16x50/standing | 4 | 0 | 1 / 3 | 4 | 238 | 0.12 |
| 45 | grasp aim error: bolt_m30x100/leaning | 4 | 0 | 2 / 2 | 4 | 232 | 0.12 |
| 46 | size class wrong: nut_m20 | 20 | 1 | 9 / 11 | 20 | 228 | 0.12 |
| 47 | grasp loop (3+ grasp tries, aim ok): bolt_m24x70/lying | 2 | 0 | 1 / 1 | 2 | 212 | 0.11 |
| 48 | grasp aim error: nut_m36/lying | 6 | 0 | 3 / 3 | 6 | 208 | 0.11 |
| 49 | size class wrong: bolt_m16x50 | 3 | 0 | 1 / 2 | 3 | 205 | 0.11 |
| 50 | no perception error found (controller): nut_m30/lying | 3 | 0 | 1 / 2 | 3 | 200 | 0.10 |
| 51 | not detected at step 0: nut_m24/lying | 2 | 0 | 2 / 0 | 2 | 198 | 0.10 |
| 52 | in-hand error at release: nut_m20/lying | 3 | 0 | 3 / 0 | 3 | 197 | 0.10 |
| 53 | in-hand error at release: bolt_m24x70/leaning | 5 | 0 | 5 / 0 | 5 | 193 | 0.10 |
| 54 | mislocated > 6 cm at step 0: bolt_m24x70/lying | 2 | 0 | 0 / 2 | 2 | 177 | 0.09 |
| 55 | in-hand error at release: bolt_m16x50/leaning | 2 | 0 | 1 / 1 | 2 | 177 | 0.09 |
| 56 | never grasped (no perception error found): nut_m20/lying | 3 | 0 | 3 / 0 | 3 | 176 | 0.09 |
| 57 | never grasped (no perception error found): bolt_m30x100/lying | 4 | 0 | 3 / 1 | 4 | 171 | 0.09 |
| 58 | grasp loop (3+ grasp tries, aim ok): bolt_m30x100/leaning | 2 | 0 | 1 / 1 | 2 | 152 | 0.08 |
| 59 | grasp loop (3+ grasp tries, aim ok): washer_m33/lying | 3 | 1 | 0 / 3 | 3 | 148 | 0.08 |
| 60 | plan targets a phantom | 4 | 0 | 0 / 4 | 4 | 142 | 0.07 |
| 61 | not detected at step 0: bolt_m30x100/lying | 2 | 0 | 1 / 1 | 2 | 141 | 0.07 |
| 62 | grasp loop (3+ grasp tries, aim ok): nut_m24/on_edge | 3 | 0 | 1 / 2 | 3 | 134 | 0.07 |
| 63 | in-hand error at release: nut_m36/lying | 2 | 0 | 2 / 0 | 2 | 113 | 0.06 |
| 64 | size class wrong: washer_m20 | 2 | 1 | 0 / 2 | 2 | 111 | 0.06 |
| 65 | grasp loop (3+ grasp tries, aim ok): nut_m36/on_edge | 2 | 0 | 1 / 1 | 2 | 108 | 0.06 |
| 66 | mislocated > 6 cm at step 0: bolt_m16x50/standing | 1 | 0 | 0 / 1 | 1 | 102 | 0.05 |
| 67 | mislocated > 6 cm at step 0: nut_m36/lying | 1 | 0 | 0 / 1 | 1 | 102 | 0.05 |
| 68 | mislocated > 6 cm at step 0: nut_m24/lying | 1 | 0 | 0 / 1 | 1 | 101 | 0.05 |
| 69 | grasp aim error: bolt_m16x50/leaning | 2 | 0 | 1 / 1 | 2 | 100 | 0.05 |
| 70 | grasp loop (3+ grasp tries, aim ok): nut_m30/on_edge | 2 | 0 | 1 / 1 | 2 | 98 | 0.05 |
| 71 | no perception error found (controller): bolt_m16x50/lying | 1 | 0 | 0 / 1 | 1 | 97 | 0.05 |
| 72 | grasp loop (3+ grasp tries, aim ok): bolt_m30x100/lying | 1 | 0 | 0 / 1 | 1 | 95 | 0.05 |
| 73 | grasp loop (3+ grasp tries, aim ok): nut_m16/lying | 1 | 0 | 0 / 1 | 1 | 91 | 0.05 |
| 74 | not detected at step 0: washer_m33/lying | 1 | 0 | 0 / 1 | 1 | 85 | 0.04 |
| 75 | grasp loop (3+ grasp tries, aim ok): bolt_m24x70/leaning | 1 | 0 | 1 / 0 | 1 | 84 | 0.04 |
| 76 | grasp loop (3+ grasp tries, aim ok): nut_m36/lying | 2 | 0 | 1 / 1 | 2 | 82 | 0.04 |
| 77 | grasp aim error: nut_m16/lying | 1 | 0 | 0 / 1 | 1 | 79 | 0.04 |
| 78 | step-0 error, never grasped: bolt_m30x100/lying | 4 | 1 | 3 / 1 | 4 | 77 | 0.04 |
| 79 | mislocated > 6 cm at step 0: bolt_m30x100/lying | 1 | 0 | 0 / 1 | 1 | 75 | 0.04 |
| 80 | grasp loop (3+ grasp tries, aim ok): nut_m24/lying | 1 | 0 | 0 / 1 | 1 | 73 | 0.04 |
| 81 | mislocated > 6 cm at step 0: bolt_m30x100/standing | 1 | 0 | 0 / 1 | 1 | 70 | 0.04 |
| 82 | no perception error found (controller): nut_m30/on_edge | 1 | 0 | 0 / 1 | 1 | 68 | 0.04 |
| 83 | never grasped (no perception error found): bolt_m24x70/lying | 2 | 0 | 2 / 0 | 2 | 50 | 0.03 |
| 84 | size class wrong: nut_m16 | 2 | 0 | 2 / 0 | 2 | 47 | 0.02 |
| 85 | no perception error found (controller): bolt_m16x50/standing | 1 | 0 | 1 / 0 | 1 | 45 | 0.02 |
| 86 | mislocated > 6 cm at step 0: nut_m36/on_edge | 2 | 0 | 0 / 2 | 2 | 44 | 0.02 |
| 87 | grasp aim error: nut_m20/lying | 1 | 0 | 0 / 1 | 1 | 43 | 0.02 |
| 88 | never grasped (no perception error found): nut_m24/lying | 1 | 0 | 1 / 0 | 1 | 39 | 0.02 |
| 89 | never grasped (no perception error found): nut_m30/lying | 1 | 0 | 1 / 0 | 1 | 39 | 0.02 |
| 90 | no perception error found (controller): nut_m36/on_edge | 1 | 0 | 1 / 0 | 1 | 38 | 0.02 |
| 91 | no perception error found (controller): bolt_m30x100/lying | 1 | 0 | 1 / 0 | 1 | 34 | 0.02 |
| 92 | never grasped (no perception error found): nut_m36/lying | 1 | 0 | 0 / 1 | 1 | 27 | 0.01 |
| 93 | mislocated > 6 cm at step 0: bolt_m30x100/leaning | 1 | 0 | 0 / 1 | 1 | 27 | 0.01 |
| 94 | no perception error found (controller): washer_m33/lying | 1 | 0 | 0 / 1 | 1 | 27 | 0.01 |
| 95 | never grasped (no perception error found): washer_m33/lying | 1 | 0 | 0 / 1 | 1 | 26 | 0.01 |
| 96 | size class wrong: bolt_m30x100 | 2 | 1 | 0 / 2 | 2 | 24 | 0.01 |
| 97 | not detected at step 0: nut_m20/on_edge | 7 | 0 | 3 / 4 | 7 | 15 | 0.01 |
| 98 | mislocated > 6 cm at step 0: nut_m20/on_edge | 2 | 0 | 0 / 2 | 2 | 14 | 0.01 |
| 99 | not detected at step 0: nut_m36/lying | 1 | 0 | 0 / 1 | 1 | 8 | 0.00 |
| 100 | not detected at step 0: nut_m20/lying | 8 | 0 | 4 / 4 | 8 | 4 | 0.00 |
| 101 | grasp loop (3+ grasp tries, aim ok): washer_m20/lying | 1 | 1 | 0 / 1 | 1 | 3 | 0.00 |
| 102 | size class wrong: nut_m12 | 14 | 14 | 10 / 4 | 14 | 3 | 0.00 |
| 103 | grasp aim error: washer_m20/lying | 48 | 48 | 27 / 21 | 48 | 2 | 0.00 |
| 104 | grasp loop (3+ grasp tries, aim ok): nut_m12/lying | 31 | 31 | 14 / 17 | 31 | 1 | 0.00 |
| 105 | mislocated > 6 cm at step 0: nut_m20/lying | 1 | 0 | 0 / 1 | 1 | 1 | 0.00 |
| 106 | grasp aim error: nut_m12/lying | 5 | 5 | 4 / 1 | 5 | 1 | 0.00 |
| 107 | not detected at step 0: nut_m12/lying | 1 | 1 | 0 / 1 | 1 | 1 | 0.00 |
| 108 | mislocated > 6 cm at step 0: nut_m12/lying | 2 | 2 | 0 / 2 | 2 | 1 | 0.00 |
| 109 | mislocated > 6 cm at step 0: washer_m20/lying | 1 | 1 | 0 / 1 | 1 | 0 | 0.00 |
| 110 | grasp loop (3+ grasp tries, aim ok): nut_m12/on_edge | 1 | 1 | 0 / 1 | 1 | 0 | 0.00 |
| 111 | grasp loop (3+ grasp tries, aim ok): washer_m16/lying | 141 | 141 | 71 / 70 | 141 | 0 | 0.00 |
| 112 | grasp loop (3+ grasp tries, aim ok): washer_m12/lying | 39 | 39 | 21 / 18 | 39 | 0 | 0.00 |
| 113 | grasp aim error: nut_m12/on_edge | 14 | 14 | 7 / 7 | 14 | 0 | 0.00 |
| 114 | size class wrong: washer_m12 | 4 | 4 | 1 / 3 | 4 | 0 | 0.00 |
| 115 | not detected at step 0: washer_m12/lying | 2 | 2 | 1 / 1 | 2 | 0 | 0.00 |
| 116 | step-0 error, never grasped: nut_m12/on_edge | 2 | 2 | 0 / 2 | 2 | 0 | 0.00 |
| 117 | mislocated > 6 cm at step 0: washer_m12/lying | 2 | 2 | 0 / 2 | 2 | 0 | 0.00 |
| 118 | grasp aim error: washer_m16/lying | 1 | 1 | 0 / 1 | 1 | 0 | 0.00 |
| 119 | grasp aim error: bolt_m24x70/standing | 1 | 1 | 0 / 1 | 1 | 0 | 0.00 |
| 120 | grasp aim error: washer_m12/lying | 1 | 1 | 1 / 0 | 1 | 0 | 0.00 |
| 121 | in-hand error at release: washer_m16/lying | 1 | 1 | 1 / 0 | 1 | 0 | 0.00 |
| 122 | mislocated > 6 cm at step 0: washer_m16/lying | 1 | 1 | 0 / 1 | 1 | 0 | 0.00 |
| 123 | mislocated > 6 cm at step 0: nut_m12/on_edge | 1 | 1 | 0 / 1 | 1 | 0 | 0.00 |
| 124 | never grasped (no perception error found): nut_m12/on_edge | 1 | 1 | 1 / 0 | 1 | 0 | 0.00 |

Goals: 2928, met 1786 (61%); truth run met 2414.

### Roll-up by error family

| family | unmet goals | points lost | pts lost / episode |
|---|---|---|---|
| in-hand error at release | 187 | 8887 | 4.63 |
| grasp aim error | 205 | 7695 | 4.01 |
| all goals met, fewer points (precision / speed / extra moves) | 0 | 6250 | 3.26 |
| size class wrong | 124 | 5445 | 2.84 |
| planner (step-0 parts right) | 89 | 4276 | 2.23 |
| not detected at step 0 | 75 | 4068 | 2.12 |
| grasp loop (3+ grasp tries, aim ok) | 245 | 1893 | 0.99 |
| partner part missed/mislocated at step 0 | 19 | 1514 | 0.79 |
| track jumped to a far detection (> 10 cm) | 68 | 1228 | 0.64 |
| seat/fixture error | 21 | 1091 | 0.57 |
| mislocated > 6 cm at step 0 | 25 | 1087 | 0.57 |
| safety stop | 29 | 978 | 0.51 |
| stale track (2-10 cm) | 22 | 924 | 0.48 |
| never grasped (no perception error found) | 14 | 528 | 0.27 |
| no perception error found (controller) | 9 | 509 | 0.26 |
| plan targets a phantom | 4 | 142 | 0.07 |
| step-0 error, never grasped | 6 | 77 | 0.04 |

By goal part kind/pose (perception classes only): bolt_m30x100/lying 3739; bolt_m30x100/standing 2861; nut_m30/on_edge 2150; bolt_m16x50/lying 2071; bolt_m16x50/standing 2036; bolt_m24x70/lying 1897; bolt_m30x100/leaning 1879; nut_m36/on_edge 1688; washer_m20/lying 1419; nut_m30/lying 849; nut_m24/lying 846; nut_m24/on_edge 801; washer_m33/lying 762; nut_m16/on_edge 619

## Generated: 2. Per part kind x start pose x profile (all true parts at step 0; goal-part rows for outcome)

Errors are median / p90 of |value|; xy in mm; axis = bolt tip->head direction error in deg (lying/standing/leaning), yaw = flat-nut yaw mod 60 deg or lying-bolt yaw mod 180. `relook` = error after a wrist re-look (#1 = first, last = the last one before the grasp); `aim` = teacher's estimate at gripper close; `release` = in-hand estimate (palm x grasp frame) when the part is let go. Rates over the step-0 instances of that bucket.

| kit | pose | profile | n | miss | size conf | pose conf | step-0 xy | step-0 across/along (bolts) | step-0 axis/yaw | relook #1 xy | relook last xy | aim xy | aim across/along (bolts) | aim axis/yaw | release xy | release axis/yaw | goals | goal met | truth met (paired) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bolt_m16x50 | leaning | public | 27 | 0% (0 misloc) | 0% | 100% | 1.9 / 3.4 | 0.0 / 0.9 ; 3.3 / 6.7 | 1.8 / 3.5 | 5.3 / 6.6 | 5.6 / 5.9 | 5.7 / 5.9 | 0.0 / 2.2 ; 5.7 / 6.9 | 1.6 / 2.9 | 3.2 / 6.0 | 4.2 / 7.0 | 27 | 89% | 93% |
| bolt_m16x50 | leaning | wide | 27 | 0% (0 misloc) | 0% | 96% | 1.7 / 3.2 | 0.6 / 1.3 ; 1.7 / 5.1 | 2.3 / 3.1 | 5.5 / 6.6 | 5.5 / 6.1 | 5.5 / 6.1 | 3.0 / 5.1 ; 3.3 / 7.3 | 1.6 / 2.9 | 2.9 / 4.2 | 3.6 / 6.2 | 27 | 93% | 100% |
| bolt_m16x50 | lying | public | 114 | 4% (4 misloc) | 0% | 5% | 3.4 / 6.0 | 1.2 / 3.6 ; 3.3 / 4.7 | 1.9 / 10.8 | 5.8 / 6.5 | 5.3 / 6.1 | 5.3 / 6.1 | 0.0 / 0.0 ; 5.4 / 6.2 | 4.6 / 4.8 | 2.6 / 5.4 | 4.2 / 5.0 | 90 | 76% | 87% |
| bolt_m16x50 | lying | wide | 114 | 3% (3 misloc) | 0% | 4% | 4.2 / 10.9 | 2.4 / 9.0 ; 3.3 / 8.6 | 2.2 / 11.2 | 5.7 / 9.2 | 5.4 / 8.1 | 5.4 / 8.0 | 0.0 / 0.0 ; 5.5 / 8.1 | 4.6 / 25.3 | 2.9 / 5.1 | 4.3 / 6.6 | 90 | 71% | 87% |
| bolt_m16x50 | standing | public | 111 | 3% (2 misloc) | 3% | 3% | 3.0 / 8.0 | 0.0 / 7.4 ; 2.8 / 6.7 | 2.2 / 6.4 | 2.1 / 10.4 | 4.7 / 8.5 | 4.7 / 9.4 | 0.0 / 5.7 ; 4.9 / 9.7 | 4.7 / 33.7 | 3.2 / 15.1 | 4.2 / 23.5 | 75 | 68% | 100% |
| bolt_m16x50 | standing | wide | 111 | 5% (2 misloc) | 1% | 10% | 4.5 / 18.2 | 0.7 / 16.7 ; 4.2 / 19.4 | 2.9 / 59.6 | 1.8 / 5.4 | 4.7 / 9.0 | 4.7 / 9.0 | 0.0 / 4.4 ; 5.1 / 19.2 | 4.7 / 52.2 | 3.6 / 15.2 | 4.3 / 21.8 | 75 | 68% | 100% |
| bolt_m24x70 | leaning | public | 25 | 0% (0 misloc) | 0% | 84% | 2.5 / 4.0 | 0.0 / 3.2 ; 2.7 / 6.9 | 1.9 / 2.4 | 1.9 / 16.4 | 1.6 / 9.6 | 1.6 / 11.2 | 1.4 / 4.4 ; 0.4 / 15.2 | 1.6 / 57.9 | 4.9 / 11.8 | 4.4 / 42.6 | 25 | 68% | 100% |
| bolt_m24x70 | leaning | wide | 25 | 0% (0 misloc) | 0% | 84% | 2.3 / 4.1 | 0.0 / 1.5 ; 3.2 / 7.7 | 1.5 / 3.9 | 4.5 / 19.6 | 4.2 / 11.8 | 4.3 / 13.2 | 1.4 / 3.5 ; 5.3 / 18.7 | 1.9 / 59.0 | 6.1 / 21.6 | 4.5 / 57.4 | 25 | 60% | 100% |
| bolt_m24x70 | lying | public | 141 | 1% (0 misloc) | 16% | 1% | 5.2 / 16.9 | 1.3 / 11.2 ; 5.0 / 12.6 | 1.3 / 11.2 | 7.5 / 8.5 | 7.9 / 8.5 | 7.9 / 8.5 | 0.0 / 0.0 ; 8.1 / 8.7 | 4.9 / 5.1 | 2.6 / 8.3 | 4.2 / 5.1 | 93 | 65% | 100% |
| bolt_m24x70 | lying | wide | 141 | 4% (4 misloc) | 12% | 1% | 5.6 / 16.1 | 2.4 / 11.6 ; 4.5 / 11.5 | 1.4 / 15.4 | 7.5 / 8.6 | 7.9 / 8.7 | 8.0 / 8.8 | 0.0 / 0.0 ; 8.1 / 8.9 | 4.9 / 5.1 | 3.0 / 7.4 | 4.3 / 9.1 | 93 | 66% | 99% |
| bolt_m24x70 | standing | public | 26 | 0% (0 misloc) | 0% | 4% | 2.0 / 6.7 | 0.0 / 2.8 ; 4.0 / 9.7 | 1.4 / 2.5 | 2.5 / 4.5 | 6.5 / 8.0 | 6.5 / 8.1 | 0.0 / 0.0 ; 7.0 / 8.4 | 4.9 / 5.3 | 2.8 / 5.6 | 3.5 / 17.7 | 26 | 85% | 100% |
| bolt_m24x70 | standing | wide | 26 | 0% (0 misloc) | 0% | 8% | 2.2 / 9.9 | 0.0 / 2.7 ; 4.6 / 14.5 | 1.8 / 3.7 | 2.7 / 7.9 | 7.2 / 13.4 | 7.2 / 13.4 | 0.0 / 5.1 ; 7.3 / 20.8 | 4.9 / 90.0 | 4.1 / 7.0 | 4.1 / 90.2 | 26 | 62% | 96% |
| bolt_m30x100 | leaning | public | 35 | 0% (0 misloc) | 0% | 66% | 3.0 / 4.9 | 1.5 / 4.9 ; 1.6 / 6.7 | 1.1 / 1.8 | 2.9 / 28.1 | 2.7 / 15.4 | 2.7 / 44.0 | 2.2 / 20.6 ; 1.1 / 34.0 | 1.1 / 72.3 | 8.6 / 10.5 | 4.5 / 5.8 | 27 | 30% | 100% |
| bolt_m30x100 | leaning | wide | 35 | 3% (1 misloc) | 0% | 47% | 3.8 / 6.3 | 2.5 / 5.8 ; 1.2 / 5.4 | 1.2 / 2.1 | 4.3 / 61.9 | 3.9 / 61.3 | 3.9 / 61.8 | 2.4 / 50.6 ; 2.8 / 37.7 | 1.4 / 82.1 | 8.3 / 11.8 | 4.5 / 5.5 | 27 | 26% | 100% |
| bolt_m30x100 | lying | public | 146 | 1% (1 misloc) | 1% | 0% | 7.2 / 14.2 | 2.0 / 8.8 ; 6.3 / 12.1 | 2.3 / 8.1 | 8.8 / 10.6 | 8.8 / 11.2 | 8.8 / 11.2 | 0.0 / 1.2 ; 9.0 / 11.4 | 4.7 / 4.9 | 4.8 / 10.8 | 4.5 / 19.2 | 103 | 59% | 96% |
| bolt_m30x100 | lying | wide | 146 | 3% (5 misloc) | 1% | 0% | 7.6 / 23.1 | 3.5 / 18.6 ; 6.7 / 15.7 | 2.4 / 12.9 | 8.6 / 10.9 | 8.6 / 11.8 | 8.6 / 12.0 | 0.0 / 1.6 ; 8.8 / 12.1 | 4.7 / 5.0 | 5.0 / 10.5 | 4.5 / 16.7 | 103 | 60% | 93% |
| bolt_m30x100 | standing | public | 47 | 43% (13 misloc) | 0% | 0% | 2.4 / 8.0 | 0.0 / 7.9 ; 4.4 / 6.3 | 1.7 / 3.4 | 6.1 / 12.2 | 7.2 / 10.7 | 5.6 / 10.8 | 0.0 / 1.4 ; 8.3 / 11.1 | 2.6 / 5.1 | 8.7 / 11.3 | 4.3 / 4.6 | 14 | 21% | 100% |
| bolt_m30x100 | standing | wide | 47 | 45% (14 misloc) | 0% | 0% | 5.8 / 14.6 | 0.0 / 10.8 ; 5.9 / 21.1 | 1.7 / 4.5 | 5.7 / 17.5 | 7.8 / 10.8 | 7.8 / 11.0 | 0.0 / 2.6 ; 9.6 / 19.1 | 4.6 / 4.9 | 9.0 / 11.7 | 4.5 / 21.6 | 14 | 29% | 100% |
| nut_m12 | lying | public | 85 | 6% (0 misloc) | 1% | 24% | 4.3 / 10.0 | - | 13.9 / 27.6 | 2.1 / 2.4 | 2.0 / 2.4 | 2.0 / 2.4 | - | 1.4 / 6.6 | - | - | 21 | 0% | 0% |
| nut_m12 | lying | wide | 114 | 13% (5 misloc) | 3% | 26% | 7.5 / 21.7 | - | 10.9 / 25.2 | 1.9 / 2.4 | 1.9 / 2.3 | 1.9 / 2.4 | - | 2.1 / 11.5 | - | - | 21 | 0% | 0% |
| nut_m12 | on_edge | public | 15 | 0% (0 misloc) | 20% | 67% | 5.6 / 15.0 | - | 90.0 / 90.0 | 2.2 / 3.2 | 2.4 / 3.0 | 2.4 / 3.0 | - | 90.0 / 90.0 | - | - | 15 | 0% | 0% |
| nut_m12 | on_edge | wide | 15 | 7% (1 misloc) | 14% | 50% | 11.7 / 24.5 | - | 86.2 / 90.0 | 1.8 / 4.4 | 2.7 / 3.6 | 2.7 / 14.1 | - | 90.0 / 90.0 | - | - | 15 | 0% | 0% |
| nut_m16 | lying | public | 97 | 6% (0 misloc) | 0% | 19% | 3.2 / 8.0 | - | 14.4 / 25.0 | 1.9 / 2.7 | 2.0 / 2.8 | 2.0 / 2.9 | - | 3.7 / 7.1 | 1.0 / 7.6 | 1.9 / 2.4 | 37 | 89% | 100% |
| nut_m16 | lying | wide | 127 | 7% (5 misloc) | 7% | 32% | 4.8 / 19.8 | - | 10.9 / 25.2 | 2.0 / 2.8 | 2.0 / 2.7 | 2.0 / 2.8 | - | 4.1 / 20.3 | 1.3 / 113.6 | 2.0 / 75.5 | 37 | 78% | 100% |
| nut_m16 | on_edge | public | 14 | 0% (0 misloc) | 21% | 43% | 4.5 / 7.8 | - | 39.2 / 90.0 | 2.2 / 2.6 | 2.7 / 3.5 | 3.1 / 6.6 | - | 82.4 / 90.0 | 7.9 / 8.9 | 1.0 / 2.0 | 11 | 27% | 91% |
| nut_m16 | on_edge | wide | 14 | 0% (0 misloc) | 14% | 50% | 3.2 / 12.1 | - | 82.4 / 90.0 | 2.2 / 2.8 | 2.6 / 3.4 | 3.0 / 5.3 | - | 90.0 / 90.0 | 6.4 / 11.8 | 1.9 / 2.1 | 11 | 36% | 91% |
| nut_m20 | lying | public | 115 | 3% (0 misloc) | 5% | 23% | 3.6 / 8.6 | - | 14.0 / 26.9 | 2.1 / 2.8 | 2.0 / 2.9 | 2.0 / 2.9 | - | 1.8 / 9.6 | 1.1 / 5.4 | 0.5 / 3.7 | 54 | 78% | 100% |
| nut_m20 | lying | wide | 141 | 8% (6 misloc) | 8% | 26% | 5.1 / 24.5 | - | 11.3 / 25.6 | 2.1 / 2.9 | 2.2 / 3.0 | 2.3 / 3.1 | - | 1.6 / 9.1 | 0.9 / 5.1 | 0.6 / 45.3 | 54 | 85% | 100% |
| nut_m20 | on_edge | public | 30 | 10% (3 misloc) | 59% | 63% | 4.5 / 19.4 | - | 90.0 / 90.0 | 2.3 / 3.9 | 2.5 / 4.0 | 2.6 / 4.1 | - | 90.0 / 90.0 | 2.1 / 13.9 | 1.1 / 90.0 | 30 | 40% | 97% |
| nut_m20 | on_edge | wide | 30 | 20% (6 misloc) | 54% | 50% | 7.2 / 24.4 | - | 84.5 / 90.0 | 2.1 / 3.6 | 2.1 / 3.8 | 2.1 / 3.8 | - | 29.9 / 90.0 | 2.1 / 3.7 | 0.4 / 88.4 | 30 | 30% | 97% |
| nut_m24 | lying | public | 176 | 1% (0 misloc) | 1% | 11% | 3.8 / 10.3 | - | 9.6 / 24.2 | 2.2 / 3.4 | 2.3 / 3.7 | 2.4 / 3.8 | - | 1.0 / 4.1 | 0.4 / 0.9 | 0.0 / 0.0 | 88 | 89% | 99% |
| nut_m24 | lying | wide | 205 | 5% (9 misloc) | 4% | 23% | 5.3 / 21.6 | - | 11.1 / 24.8 | 2.5 / 4.2 | 2.3 / 4.5 | 2.3 / 4.5 | - | 1.6 / 19.9 | 0.3 / 1.2 | 0.0 / 0.1 | 88 | 82% | 99% |
| nut_m24 | on_edge | public | 39 | 5% (1 misloc) | 3% | 27% | 6.0 / 20.8 | - | 18.3 / 90.0 | 1.6 / 4.0 | 2.4 / 4.4 | 2.6 / 24.9 | - | 20.5 / 90.0 | 0.6 / 2.3 | 0.1 / 0.3 | 32 | 66% | 100% |
| nut_m24 | on_edge | wide | 39 | 13% (2 misloc) | 15% | 59% | 10.9 / 32.6 | - | 90.0 / 90.0 | 1.8 / 3.7 | 2.9 / 5.5 | 3.7 / 28.0 | - | 15.6 / 90.0 | 0.5 / 8.2 | 0.1 / 89.2 | 32 | 47% | 100% |
| nut_m30 | lying | public | 92 | 0% (0 misloc) | 4% | 3% | 4.3 / 12.1 | - | 7.0 / 21.4 | 2.1 / 3.4 | 2.6 / 3.6 | 2.6 / 3.6 | - | 1.1 / 3.1 | 0.3 / 0.8 | 0.0 / 0.0 | 68 | 91% | 100% |
| nut_m30 | lying | wide | 92 | 3% (3 misloc) | 1% | 15% | 6.0 / 19.6 | - | 9.4 / 21.1 | 2.0 / 3.8 | 2.5 / 4.5 | 2.5 / 4.5 | - | 1.2 / 13.8 | 0.4 / 1.3 | 0.0 / 0.1 | 68 | 88% | 99% |
| nut_m30 | on_edge | public | 64 | 11% (5 misloc) | 25% | 25% | 5.9 / 30.3 | - | 16.7 / 90.0 | 1.6 / 3.3 | 2.5 / 4.2 | 3.6 / 38.0 | - | 2.0 / 90.0 | 0.4 / 2.2 | 0.0 / 0.0 | 52 | 60% | 98% |
| nut_m30 | on_edge | wide | 64 | 17% (9 misloc) | 23% | 23% | 8.1 / 23.8 | - | 28.3 / 90.0 | 2.1 / 5.1 | 3.0 / 5.4 | 4.0 / 36.6 | - | 28.5 / 90.0 | 0.6 / 2.0 | 0.0 / 14.0 | 52 | 52% | 100% |
| nut_m36 | lying | public | 127 | 0% (0 misloc) | 1% | 3% | 4.6 / 10.9 | - | 6.3 / 20.2 | 2.2 / 4.0 | 2.5 / 4.8 | 2.5 / 4.8 | - | 0.9 / 3.0 | 0.8 / 3.2 | 0.0 / 0.0 | 107 | 91% | 99% |
| nut_m36 | lying | wide | 127 | 2% (2 misloc) | 2% | 14% | 6.6 / 19.7 | - | 9.7 / 22.7 | 2.2 / 4.8 | 2.7 / 5.0 | 2.7 / 5.2 | - | 1.1 / 6.9 | 0.8 / 3.9 | 0.0 / 0.0 | 107 | 89% | 100% |
| nut_m36 | on_edge | public | 77 | 13% (10 misloc) | 6% | 15% | 5.1 / 10.7 | - | 12.3 / 90.0 | 2.2 / 4.6 | 3.1 / 5.2 | 4.9 / 43.6 | - | 1.5 / 90.0 | 0.7 / 2.7 | 0.0 / 15.6 | 61 | 61% | 97% |
| nut_m36 | on_edge | wide | 77 | 16% (12 misloc) | 6% | 26% | 5.6 / 14.5 | - | 16.6 / 90.0 | 3.0 / 5.3 | 3.5 / 6.1 | 4.6 / 42.3 | - | 18.6 / 90.0 | 0.6 / 3.2 | 0.0 / 24.0 | 61 | 54% | 100% |
| washer_m12 | lying | public | 150 | 6% (1 misloc) | 1% | 0% | 5.3 / 12.5 | - | - | 4.3 / 4.6 | 4.4 / 4.9 | 4.4 / 4.9 | - | - | 408.8 / 408.8 | - | 24 | 0% | 0% |
| washer_m12 | lying | wide | 200 | 14% (12 misloc) | 3% | 0% | 6.2 / 22.5 | - | - | 4.1 / 4.5 | 4.4 / 4.7 | 4.4 / 4.7 | - | - | - | - | 24 | 0% | 0% |
| washer_m16 | lying | public | 209 | 3% (0 misloc) | 3% | 0% | 3.2 / 8.1 | - | - | 4.3 / 5.1 | 4.0 / 4.7 | 4.0 / 4.7 | - | - | 195.5 / 195.5 | - | 72 | 0% | 0% |
| washer_m16 | lying | wide | 271 | 8% (9 misloc) | 8% | 0% | 5.1 / 18.8 | - | - | 4.3 / 5.0 | 4.1 / 4.8 | 4.1 / 4.8 | - | - | - | - | 72 | 0% | 0% |
| washer_m20 | lying | public | 233 | 2% (0 misloc) | 1% | 0% | 3.3 / 10.3 | - | - | 4.0 / 4.9 | 4.2 / 4.9 | 4.2 / 4.9 | - | - | 2.1 / 168.9 | - | 108 | 21% | 9% |
| washer_m20 | lying | wide | 273 | 5% (11 misloc) | 2% | 0% | 4.6 / 21.4 | - | - | 3.9 / 4.8 | 4.0 / 4.8 | 4.0 / 4.8 | - | - | 1.8 / 135.0 | - | 108 | 29% | 11% |
| washer_m33 | lying | public | 228 | 0% (0 misloc) | 0% | 0% | 1.9 / 7.6 | - | - | 3.9 / 5.1 | 4.1 / 5.2 | 4.1 / 5.2 | - | - | 0.9 / 4.7 | - | 204 | 76% | 99% |
| washer_m33 | lying | wide | 228 | 1% (2 misloc) | 0% | 0% | 2.8 / 11.7 | - | - | 3.9 / 5.2 | 4.0 / 5.1 | 4.0 / 5.1 | - | - | 0.8 / 4.7 | - | 204 | 74% | 99% |

## Generated: 2b. Signed bolt error along its axis (mm, + = toward the head; median, share > 0, n)

First value of each part per episode. A consistent sign is a calibration bias, not noise.

| kit | start pose | step 0 | 1st wrist re-look | aim (close) | in-hand at 1st release |
|---|---|---|---|---|---|
| bolt_m16x50 | leaning | -2.8 (22%, 54) | -5.2 (2%, 54) | -4.9 (0%, 54) | -4.9 (2%, 53) |
| bolt_m16x50 | lying | -3.1 (15%, 221) | +5.7 (95%, 171) | +5.4 (95%, 171) | +1.8 (64%, 161) |
| bolt_m16x50 | standing | -1.5 (31%, 213) | -2.2 (30%, 172) | +4.4 (63%, 146) | +0.9 (58%, 144) |
| bolt_m24x70 | leaning | -2.5 (24%, 50) | +0.3 (61%, 49) | +0.3 (61%, 49) | +0.4 (67%, 45) |
| bolt_m24x70 | lying | -4.5 (12%, 276) | +7.4 (99%, 161) | +8.1 (99%, 160) | +5.0 (69%, 154) |
| bolt_m24x70 | standing | -3.8 (21%, 52) | -3.5 (30%, 50) | +7.2 (82%, 49) | +3.9 (64%, 45) |
| bolt_m30x100 | leaning | -1.3 (41%, 69) | +0.6 (69%, 52) | +0.7 (76%, 50) | +0.5 (68%, 44) |
| bolt_m30x100 | lying | -6.2 (9%, 286) | +8.4 (99%, 209) | +8.8 (99%, 207) | +7.1 (69%, 204) |
| bolt_m30x100 | standing | -4.6 (8%, 53) | -6.9 (7%, 57) | -3.0 (46%, 24) | -3.0 (46%, 24) |

## Generated: 3. Size-class confusion at step 0 (true kit -> perceived kit, matched parts)

- bolt_m16x50 (n=504): correct 96%; MISSED 16, bolt_m24x70 4
- bolt_m24x70 (n=384): correct 89%; bolt_m30x100 38, MISSED 6
- bolt_m30x100 (n=456): correct 89%; MISSED 48, bolt_m24x70 2
- nut_m12 (n=229): correct 87%; MISSED 21, nut_m16 7, nut_m20 2
- nut_m16 (n=252): correct 89%; MISSED 15, nut_m20 11, nut_m12 2
- nut_m20 (n=316): correct 78%; MISSED 24, nut_m24 24, nut_m16 19, nut_m12 1
- nut_m24 (n=459): correct 93%; MISSED 19, nut_m30 11, nut_m20 2, nut_m36 1
- nut_m30 (n=312): correct 83%; MISSED 21, nut_m24 17, nut_m36 14
- nut_m36 (n=408): correct 91%; MISSED 25, nut_m30 12
- washer_m12 (n=350): correct 88%; MISSED 37, washer_m16 6
- washer_m16 (n=480): correct 88%; MISSED 29, washer_m12 21, washer_m20 6
- washer_m20 (n=506): correct 95%; MISSED 19, washer_m16 6, washer_m12 1
- washer_m33 (n=456): correct 99%; MISSED 3

Re-look resizes: {'broke': 77, 'changed, still wrong': 16, 'fixed': 21} (fixed = wrong at step 0, right after; broke = right at step 0, wrong after). Most common (true kit, start pose, step-0 kit -> final kit): nut_m24/on_edge nut_m24->nut_m20 11, nut_m24/lying nut_m24->nut_m36 10, nut_m20/on_edge nut_m24->nut_m16 8, nut_m20/on_edge nut_m24->nut_m20 7, nut_m30/on_edge nut_m30->nut_m36 6, nut_m20/on_edge nut_m16->nut_m20 6, bolt_m24x70/lying bolt_m24x70->bolt_m16x50 5, nut_m20/on_edge nut_m20->nut_m16 5

Pose-class confusion at step 0 (shape, true pose -> perceived pose): nut lying->on_edge 261/1498, nut on_edge->lying 142/478, bolt leaning->standing 134/174, bolt standing->lying 16/368, bolt lying->leaning 10/802, bolt lying->standing 3/802, bolt standing->leaning 1/368

## Generated: 4. Phantoms (perceived at step 0, no true part of that shape within 6 cm)

- public: 124 phantoms in 960 episodes (0.13/ep); by perceived kit/pose: bolt_m30x100/lying 42, bolt_m24x70/lying 22, bolt_m16x50/lying 10, nut_m36/lying 10, nut_m30/lying 10, nut_m24/lying 5, nut_m20/lying 5, bolt_m30x100/leaning 5; {'near a true bolt': 42, 'near a true nothing (>12 cm)': 17, 'near a true nut': 58, 'near a true washer': 7}
- wide: 253 phantoms in 960 episodes (0.26/ep); by perceived kit/pose: bolt_m30x100/lying 52, washer_m20/lying 26, nut_m24/lying 25, bolt_m24x70/lying 18, washer_m16/lying 17, nut_m20/lying 16, nut_m16/lying 16, bolt_m16x50/lying 14; {'near a true bolt': 46, 'near a true nut': 112, 'near a true nothing (>12 cm)': 38, 'near a true washer': 57}

Goals whose plan targeted a phantom: 35. Names first created at a later tripod refresh that match no unclaimed true part (duplicate tracks of a moved/placed part, or phantoms): 2920 unique names, 1303/1920 episodes have one.

## Generated: 5. Fixture and seat error at step 0 (mm, deg)

| profile | n | fixture xy | fixture yaw | tray | bore_m16 | bore_m24 | bore_m30 | hex_m24 | hex_m30 | hex_m36 |
|---|---|---|---|---|---|---|---|---|---|---|
| public | 960 | 1.4 / 2.2 | 0.6 / 1.4 | 2.0 / 3.4 | 1.3 / 2.1 | 1.7 / 2.9 | 1.6 / 3.0 | 1.5 / 3.0 | 1.3 / 2.9 | 1.2 / 2.0 |
| wide | 960 | 1.2 / 2.5 | 0.6 / 2.0 | 1.4 / 3.9 | 1.2 / 2.4 | 1.6 / 4.0 | 1.4 / 3.1 | 1.6 / 3.8 | 1.7 / 4.7 | 1.2 / 2.7 |

Episodes with fixture xy error > 5 mm: 0/1920.

## Generated: 6. Wrist re-looks and stale tracks

Context: `before 1st grasp` (hover/follow-up looks that aim the grasp), `after a grasp try` (re-approach after a missed or dropped grasp), `after release` (verify looks on a placed part). `?` pose = a part first named after step 0. Errors vs the true part the name was matched to; a huge `before` with `no match` is a track pointing at the wrong place (stale or swapped).

| kit | pose | context | re-look # (3 = 3+) | n | no match | xy before | xy after | made > 5 mm worse |
|---|---|---|---|---|---|---|---|---|
| bolt_m16x50 | ? | before 1st grasp | 1 | 2 | 50% | - | - | - |
| bolt_m16x50 | ? | before 1st grasp | 2 | 2 | 50% | - | - | - |
| bolt_m16x50 | ? | before 1st grasp | 3 | 1 | 100% | - | - | - |
| bolt_m16x50 | ? | after a grasp try | 3 | 79 | 87% | - | - | - |
| bolt_m16x50 | ? | after release | 3 | 11 | 0% | - | - | - |
| bolt_m16x50 | leaning | before 1st grasp | 1 | 54 | 0% | 2.4 / 4.2 | 5.4 / 6.6 | 4% |
| bolt_m16x50 | leaning | before 1st grasp | 2 | 54 | 0% | 5.4 / 6.6 | 5.5 / 6.1 | 0% |
| bolt_m16x50 | leaning | after a grasp try | 3 | 6 | 0% | 3.1 / 8.2 | 5.0 / 9.0 | 17% |
| bolt_m16x50 | leaning | after release | 3 | 259 | 16% | 4.9 / 60.9 | 5.2 / 57.6 | 20% |
| bolt_m16x50 | lying | before 1st grasp | 1 | 170 | 3% | 4.0 / 8.6 | 5.7 / 6.7 | 5% |
| bolt_m16x50 | lying | before 1st grasp | 2 | 170 | 3% | 5.7 / 6.7 | 5.3 / 6.5 | 1% |
| bolt_m16x50 | lying | before 1st grasp | 3 | 9 | 56% | 20.6 / 137.5 | 20.6 / 137.5 | 11% |
| bolt_m16x50 | lying | after a grasp try | 1 | 1 | 0% | 1.9 / 1.9 | 5.8 / 5.8 | 0% |
| bolt_m16x50 | lying | after a grasp try | 2 | 1 | 0% | 5.8 / 5.8 | 5.9 / 5.9 | 0% |
| bolt_m16x50 | lying | after a grasp try | 3 | 287 | 4% | 5.8 / 12.3 | 5.7 / 8.6 | 5% |
| bolt_m16x50 | lying | after release | 3 | 480 | 8% | 6.1 / 34.5 | 6.4 / 42.3 | 24% |
| bolt_m16x50 | standing | before 1st grasp | 1 | 172 | 1% | 2.5 / 8.8 | 1.9 / 8.3 | 6% |
| bolt_m16x50 | standing | before 1st grasp | 2 | 172 | 2% | 1.9 / 8.3 | 2.2 / 7.9 | 2% |
| bolt_m16x50 | standing | before 1st grasp | 3 | 399 | 5% | 4.9 / 15.8 | 5.0 / 12.9 | 6% |
| bolt_m16x50 | standing | after a grasp try | 3 | 179 | 3% | 4.5 / 14.0 | 4.2 / 11.3 | 6% |
| bolt_m16x50 | standing | after release | 3 | 446 | 12% | 8.6 / 54.1 | 19.4 / 57.1 | 32% |
| bolt_m24x70 | ? | before 1st grasp | 1 | 12 | 17% | - | - | - |
| bolt_m24x70 | ? | before 1st grasp | 2 | 12 | 17% | - | - | - |
| bolt_m24x70 | ? | before 1st grasp | 3 | 3 | 67% | - | - | - |
| bolt_m24x70 | ? | after a grasp try | 3 | 30 | 20% | - | - | - |
| bolt_m24x70 | ? | after release | 3 | 99 | 70% | - | - | - |
| bolt_m24x70 | leaning | before 1st grasp | 1 | 49 | 0% | 27.2 / 33.9 | 2.9 / 18.5 | 0% |
| bolt_m24x70 | leaning | before 1st grasp | 2 | 49 | 0% | 3.0 / 19.4 | 3.0 / 11.7 | 0% |
| bolt_m24x70 | leaning | after a grasp try | 3 | 80 | 0% | 7.3 / 19.2 | 7.5 / 12.0 | 8% |
| bolt_m24x70 | leaning | after release | 3 | 252 | 25% | 37.0 / 277.7 | 36.7 / 277.7 | 10% |
| bolt_m24x70 | lying | before 1st grasp | 1 | 160 | 0% | 5.0 / 10.6 | 7.5 / 8.5 | 12% |
| bolt_m24x70 | lying | before 1st grasp | 2 | 160 | 0% | 7.5 / 8.5 | 7.9 / 8.5 | 0% |
| bolt_m24x70 | lying | after a grasp try | 1 | 1 | 0% | 23.5 / 23.5 | 10.0 / 10.0 | 0% |
| bolt_m24x70 | lying | after a grasp try | 2 | 1 | 0% | 10.0 / 10.0 | 6.8 / 6.8 | 0% |
| bolt_m24x70 | lying | after a grasp try | 3 | 107 | 2% | 6.3 / 22.1 | 5.8 / 8.3 | 0% |
| bolt_m24x70 | lying | after release | 3 | 1536 | 85% | 263.7 / 388.2 | 263.7 / 388.2 | 5% |
| bolt_m24x70 | standing | before 1st grasp | 1 | 50 | 2% | 2.7 / 13.2 | 2.5 / 4.9 | 2% |
| bolt_m24x70 | standing | before 1st grasp | 2 | 50 | 2% | 2.5 / 4.9 | 3.0 / 5.3 | 2% |
| bolt_m24x70 | standing | before 1st grasp | 3 | 107 | 1% | 6.6 / 9.0 | 7.0 / 9.0 | 7% |
| bolt_m24x70 | standing | after a grasp try | 3 | 18 | 0% | 3.5 / 9.6 | 6.6 / 9.6 | 6% |
| bolt_m24x70 | standing | after release | 3 | 92 | 43% | 52.4 / 435.9 | 54.5 / 435.9 | 23% |
| bolt_m30x100 | ? | before 1st grasp | 1 | 9 | 89% | - | - | - |
| bolt_m30x100 | ? | before 1st grasp | 2 | 9 | 89% | - | - | - |
| bolt_m30x100 | ? | before 1st grasp | 3 | 19 | 42% | - | - | - |
| bolt_m30x100 | ? | after a grasp try | 3 | 2 | 0% | - | - | - |
| bolt_m30x100 | ? | after release | 3 | 10 | 0% | - | - | - |
| bolt_m30x100 | leaning | before 1st grasp | 1 | 52 | 8% | 12.0 / 60.9 | 3.1 / 60.8 | 2% |
| bolt_m30x100 | leaning | before 1st grasp | 2 | 52 | 8% | 3.1 / 54.3 | 3.6 / 54.3 | 0% |
| bolt_m30x100 | leaning | before 1st grasp | 3 | 4 | 100% | 61.8 / 63.6 | 61.8 / 63.6 | 0% |
| bolt_m30x100 | leaning | after a grasp try | 3 | 78 | 1% | 9.1 / 23.8 | 10.1 / 14.5 | 14% |
| bolt_m30x100 | leaning | after release | 3 | 617 | 12% | 8.2 / 31.5 | 9.5 / 31.1 | 20% |
| bolt_m30x100 | lying | before 1st grasp | 1 | 209 | 1% | 8.6 / 13.6 | 8.8 / 10.8 | 11% |
| bolt_m30x100 | lying | before 1st grasp | 2 | 209 | 1% | 8.8 / 10.8 | 8.7 / 11.2 | 2% |
| bolt_m30x100 | lying | before 1st grasp | 3 | 3 | 100% | 101.1 / 299.9 | 101.1 / 299.9 | 0% |
| bolt_m30x100 | lying | after a grasp try | 3 | 33 | 82% | 349.6 / 349.6 | 349.6 / 349.6 | 0% |
| bolt_m30x100 | lying | after release | 3 | 1005 | 21% | 9.4 / 35.6 | 9.7 / 30.8 | 14% |
| bolt_m30x100 | standing | before 1st grasp | 1 | 56 | 4% | 4.0 / 14.6 | 6.0 / 12.8 | 27% |
| bolt_m30x100 | standing | before 1st grasp | 2 | 56 | 4% | 6.0 / 12.8 | 6.1 / 16.4 | 7% |
| bolt_m30x100 | standing | before 1st grasp | 3 | 46 | 30% | 10.1 / 168.5 | 10.0 / 168.5 | 7% |
| bolt_m30x100 | standing | after a grasp try | 3 | 23 | 4% | 6.1 / 13.8 | 3.6 / 10.7 | 0% |
| bolt_m30x100 | standing | after release | 3 | 186 | 25% | 9.5 / 38.2 | 9.9 / 37.2 | 20% |
| nut_m12 | lying | before 1st grasp | 1 | 42 | 0% | 2.3 / 5.8 | 2.0 / 2.4 | 0% |
| nut_m12 | lying | before 1st grasp | 2 | 42 | 0% | 2.0 / 2.4 | 1.9 / 2.4 | 0% |
| nut_m12 | lying | before 1st grasp | 3 | 2 | 0% | 2.5 / 2.6 | 2.2 / 2.5 | 0% |
| nut_m12 | lying | after a grasp try | 3 | 1613 | 11% | 2.1 / 88.4 | 2.0 / 87.3 | 0% |
| nut_m12 | on_edge | before 1st grasp | 1 | 27 | 4% | 2.0 / 18.3 | 2.1 / 3.7 | 0% |
| nut_m12 | on_edge | before 1st grasp | 2 | 27 | 4% | 2.1 / 3.7 | 2.3 / 3.1 | 0% |
| nut_m12 | on_edge | before 1st grasp | 3 | 36 | 17% | 3.0 / 74.6 | 2.8 / 63.1 | 3% |
| nut_m12 | on_edge | after a grasp try | 3 | 1037 | 65% | 41.2 / 422.2 | 37.2 / 422.2 | 0% |
| nut_m16 | lying | before 1st grasp | 1 | 70 | 0% | 2.8 / 11.3 | 2.0 / 2.7 | 0% |
| nut_m16 | lying | before 1st grasp | 2 | 70 | 0% | 2.0 / 2.7 | 2.0 / 2.7 | 0% |
| nut_m16 | lying | before 1st grasp | 3 | 38 | 0% | 2.3 / 10.5 | 2.2 / 2.8 | 0% |
| nut_m16 | lying | after a grasp try | 3 | 112 | 50% | 5.2 / 96.4 | 3.0 / 96.4 | 0% |
| nut_m16 | lying | after release | 3 | 21 | 86% | 342.6 / 370.5 | 342.6 / 370.5 | 0% |
| nut_m16 | on_edge | before 1st grasp | 1 | 17 | 0% | 2.2 / 11.0 | 2.2 / 2.8 | 0% |
| nut_m16 | on_edge | before 1st grasp | 2 | 17 | 0% | 2.2 / 2.8 | 2.6 / 3.5 | 0% |
| nut_m16 | on_edge | before 1st grasp | 3 | 24 | 4% | 2.6 / 5.1 | 2.2 / 3.4 | 0% |
| nut_m16 | on_edge | after a grasp try | 3 | 452 | 64% | 7.2 / 375.8 | 4.7 / 375.8 | 0% |
| nut_m16 | on_edge | after release | 3 | 7 | 86% | 309.1 / 490.4 | 309.1 / 490.4 | 0% |
| nut_m20 | ? | after a grasp try | 3 | 1 | 0% | - | - | - |
| nut_m20 | lying | before 1st grasp | 1 | 94 | 0% | 3.3 / 10.1 | 2.1 / 2.9 | 0% |
| nut_m20 | lying | before 1st grasp | 2 | 94 | 0% | 2.1 / 2.9 | 2.0 / 2.9 | 0% |
| nut_m20 | lying | before 1st grasp | 3 | 46 | 0% | 2.8 / 6.2 | 2.6 / 3.8 | 0% |
| nut_m20 | lying | after a grasp try | 3 | 43 | 21% | 2.4 / 4.9 | 2.3 / 3.1 | 0% |
| nut_m20 | lying | after release | 3 | 55 | 84% | 358.4 / 600.3 | 358.4 / 600.3 | 0% |
| nut_m20 | on_edge | before 1st grasp | 1 | 52 | 0% | 2.2 / 12.7 | 2.2 / 3.8 | 0% |
| nut_m20 | on_edge | before 1st grasp | 2 | 52 | 4% | 2.2 / 3.8 | 2.5 / 3.9 | 0% |
| nut_m20 | on_edge | before 1st grasp | 3 | 46 | 13% | 2.6 / 11.4 | 2.4 / 5.7 | 0% |
| nut_m20 | on_edge | after a grasp try | 3 | 1140 | 49% | 11.5 / 308.8 | 5.4 / 308.8 | 0% |
| nut_m20 | on_edge | after release | 3 | 20 | 85% | 329.4 / 377.1 | 329.4 / 377.1 | 0% |
| nut_m24 | ? | before 1st grasp | 1 | 3 | 33% | - | - | - |
| nut_m24 | ? | before 1st grasp | 2 | 6 | 0% | - | - | - |
| nut_m24 | ? | before 1st grasp | 3 | 7 | 0% | - | - | - |
| nut_m24 | ? | after a grasp try | 3 | 188 | 38% | - | - | - |
| nut_m24 | lying | before 1st grasp | 1 | 169 | 1% | 3.4 / 13.3 | 2.2 / 3.8 | 0% |
| nut_m24 | lying | before 1st grasp | 2 | 169 | 1% | 2.2 / 3.8 | 2.3 / 4.1 | 0% |
| nut_m24 | lying | before 1st grasp | 3 | 68 | 12% | 3.7 / 12.3 | 3.1 / 4.7 | 0% |
| nut_m24 | lying | after a grasp try | 3 | 384 | 0% | 2.9 / 9.1 | 2.6 / 4.3 | 0% |
| nut_m24 | lying | after release | 3 | 240 | 51% | 35.5 / 437.6 | 39.5 / 437.6 | 20% |
| nut_m24 | on_edge | before 1st grasp | 1 | 56 | 0% | 2.7 / 17.4 | 1.6 / 4.0 | 0% |
| nut_m24 | on_edge | before 1st grasp | 2 | 56 | 2% | 1.6 / 4.0 | 1.6 / 4.3 | 0% |
| nut_m24 | on_edge | before 1st grasp | 3 | 98 | 0% | 2.8 / 5.8 | 2.5 / 5.0 | 1% |
| nut_m24 | on_edge | after a grasp try | 3 | 643 | 24% | 4.0 / 262.8 | 3.4 / 262.8 | 0% |
| nut_m24 | on_edge | after release | 3 | 17 | 76% | 330.0 / 394.4 | 330.0 / 394.4 | 12% |
| nut_m30 | ? | before 1st grasp | 1 | 4 | 25% | - | - | - |
| nut_m30 | ? | before 1st grasp | 2 | 3 | 33% | - | - | - |
| nut_m30 | ? | before 1st grasp | 3 | 8 | 12% | - | - | - |
| nut_m30 | ? | after a grasp try | 3 | 60 | 18% | - | - | - |
| nut_m30 | ? | after release | 3 | 3 | 0% | - | - | - |
| nut_m30 | lying | before 1st grasp | 1 | 133 | 0% | 2.4 / 7.0 | 2.1 / 3.6 | 0% |
| nut_m30 | lying | before 1st grasp | 2 | 133 | 0% | 2.1 / 3.6 | 2.5 / 4.1 | 0% |
| nut_m30 | lying | before 1st grasp | 3 | 38 | 0% | 4.6 / 9.6 | 4.2 / 5.6 | 0% |
| nut_m30 | lying | after a grasp try | 3 | 100 | 0% | 4.5 / 6.8 | 3.8 / 5.1 | 0% |
| nut_m30 | lying | after release | 3 | 116 | 19% | 31.6 / 396.4 | 33.4 / 396.4 | 34% |
| nut_m30 | on_edge | before 1st grasp | 1 | 84 | 0% | 2.9 / 9.0 | 1.8 / 4.5 | 1% |
| nut_m30 | on_edge | before 1st grasp | 2 | 84 | 2% | 1.8 / 4.5 | 1.9 / 4.5 | 0% |
| nut_m30 | on_edge | before 1st grasp | 3 | 179 | 2% | 2.9 / 8.7 | 2.8 / 5.2 | 0% |
| nut_m30 | on_edge | after a grasp try | 3 | 772 | 3% | 3.1 / 6.3 | 2.9 / 4.9 | 0% |
| nut_m30 | on_edge | after release | 3 | 79 | 9% | 31.5 / 68.8 | 32.6 / 65.0 | 35% |
| nut_m36 | ? | before 1st grasp | 1 | 14 | 21% | - | - | - |
| nut_m36 | ? | before 1st grasp | 2 | 12 | 25% | - | - | - |
| nut_m36 | ? | before 1st grasp | 3 | 22 | 41% | - | - | - |
| nut_m36 | ? | after a grasp try | 3 | 111 | 52% | - | - | - |
| nut_m36 | ? | after release | 3 | 4 | 100% | - | - | - |
| nut_m36 | lying | before 1st grasp | 1 | 210 | 1% | 5.8 / 17.7 | 2.2 / 4.2 | 0% |
| nut_m36 | lying | before 1st grasp | 2 | 210 | 1% | 2.2 / 4.2 | 2.6 / 5.1 | 0% |
| nut_m36 | lying | before 1st grasp | 3 | 24 | 17% | 5.0 / 94.3 | 4.0 / 94.3 | 0% |
| nut_m36 | lying | after a grasp try | 3 | 231 | 6% | 2.6 / 15.0 | 2.2 / 5.7 | 0% |
| nut_m36 | lying | after release | 3 | 104 | 96% | 364.1 / 571.9 | 364.1 / 571.9 | 1% |
| nut_m36 | on_edge | before 1st grasp | 1 | 99 | 2% | 4.8 / 19.1 | 2.3 / 4.8 | 0% |
| nut_m36 | on_edge | before 1st grasp | 2 | 99 | 2% | 2.3 / 4.8 | 2.2 / 5.8 | 1% |
| nut_m36 | on_edge | before 1st grasp | 3 | 247 | 4% | 3.8 / 16.5 | 3.1 / 5.6 | 0% |
| nut_m36 | on_edge | after a grasp try | 3 | 677 | 7% | 3.6 / 209.1 | 2.9 / 209.1 | 0% |
| nut_m36 | on_edge | after release | 3 | 105 | 97% | 318.2 / 343.8 | 318.2 / 343.8 | 1% |
| washer_m12 | ? | before 1st grasp | 1 | 1 | 0% | - | - | - |
| washer_m12 | ? | before 1st grasp | 2 | 1 | 0% | - | - | - |
| washer_m12 | ? | after a grasp try | 3 | 35 | 6% | - | - | - |
| washer_m12 | lying | before 1st grasp | 1 | 44 | 2% | 3.0 / 10.8 | 4.2 / 4.6 | 2% |
| washer_m12 | lying | before 1st grasp | 2 | 44 | 5% | 4.2 / 4.6 | 4.4 / 4.9 | 0% |
| washer_m12 | lying | before 1st grasp | 3 | 1 | 0% | 3.9 / 3.9 | 4.3 / 4.3 | 0% |
| washer_m12 | lying | after a grasp try | 3 | 1200 | 2% | 4.1 / 5.0 | 4.2 / 4.8 | 0% |
| washer_m12 | lying | after release | 3 | 1 | 100% | 18.4 / 18.4 | 18.4 / 18.4 | 0% |
| washer_m16 | ? | before 1st grasp | 1 | 1 | 0% | - | - | - |
| washer_m16 | ? | before 1st grasp | 2 | 1 | 0% | - | - | - |
| washer_m16 | ? | after a grasp try | 3 | 21 | 43% | - | - | - |
| washer_m16 | lying | before 1st grasp | 1 | 144 | 1% | 2.6 / 9.3 | 4.3 / 5.0 | 1% |
| washer_m16 | lying | before 1st grasp | 2 | 144 | 1% | 4.3 / 5.0 | 4.0 / 4.8 | 0% |
| washer_m16 | lying | before 1st grasp | 3 | 1 | 100% | 94.3 / 94.3 | 94.3 / 94.3 | 0% |
| washer_m16 | lying | after a grasp try | 3 | 3802 | 1% | 4.0 / 5.2 | 4.1 / 5.0 | 0% |
| washer_m16 | lying | after release | 3 | 28 | 0% | 4.0 / 4.5 | 4.0 / 4.7 | 0% |
| washer_m20 | lying | before 1st grasp | 1 | 194 | 0% | 2.6 / 7.6 | 3.9 / 4.8 | 0% |
| washer_m20 | lying | before 1st grasp | 2 | 194 | 0% | 3.9 / 4.8 | 4.1 / 4.8 | 0% |
| washer_m20 | lying | after a grasp try | 3 | 40 | 0% | 4.7 / 14.9 | 4.8 / 5.9 | 0% |
| washer_m20 | lying | after release | 3 | 1671 | 71% | 92.7 / 262.3 | 92.7 / 262.3 | 13% |
| washer_m33 | lying | before 1st grasp | 1 | 371 | 0% | 2.5 / 6.4 | 3.9 / 5.1 | 1% |
| washer_m33 | lying | before 1st grasp | 2 | 371 | 0% | 3.9 / 5.1 | 4.1 / 5.1 | 0% |
| washer_m33 | lying | after a grasp try | 3 | 201 | 8% | 4.7 / 15.2 | 4.3 / 8.5 | 2% |
| washer_m33 | lying | after release | 3 | 875 | 88% | 206.8 / 330.7 | 206.8 / 330.7 | 3% |

Stale tracks at tripod refreshes: 22226 of 71496 part checks (> 20 mm off); episodes with one: 1299/1920. Unmet goals whose part had a stale track: 702.

## Generated: 7. How much each error condition costs a goal (goal parts only)

P(goal unmet | condition) vs P(goal unmet | not); `excess` = how many unmet goals the condition explains beyond the base rate.

| condition | goals with it | unmet with | unmet without | excess unmet |
|---|---|---|---|---|
| 3+ grasp tries | 853 | 73% | 25% | 404.0 |
| aim across-axis/xy > 3 mm | 1289 | 46% | 33% | 166.6 |
| never grasped (no close phase) | 251 | 96% | 34% | 156.5 |
| stale track (2-10 cm) | 507 | 63% | 34% | 145.4 |
| aim error (chain threshold) | 538 | 59% | 35% | 128.8 |
| release in-hand xy > 4 mm | 544 | 52% | 36% | 84.5 |
| a re-look found nothing | 1065 | 43% | 37% | 73.3 |
| size class wrong after re-looks | 170 | 77% | 37% | 68.7 |
| missed at step 0 | 116 | 86% | 37% | 57.0 |
| step-0 xy > 8 mm | 685 | 44% | 37% | 46.8 |
| size class wrong at step 0 | 107 | 79% | 37% | 44.9 |
| aim axis > 20 deg (bolts) | 269 | 52% | 38% | 37.5 |
| aim along bolt axis > 10 mm | 170 | 56% | 38% | 30.5 |
| pose class wrong at step 0 | 347 | 40% | 39% | 5.3 |
| goal seat xy > 2 mm | 499 | 40% | 39% | 4.1 |
| head/tip flipped at aim | 3 | 100% | 39% | 1.8 |
| goal seat xy > 4 mm | 68 | 41% | 39% | 1.5 |
| release in-hand xy > 2 mm | 983 | 33% | 42% | -89.4 |
| track jumped > 10 cm | 1203 | 32% | 44% | -144.6 |

## Generated: 7b. Final placement distance of met goals, camera vs truth run (mm, median / p90)

| kit | seat kind | n met (cam) | camera | truth (same jobs, met) | steps cam / truth (median) |
|---|---|---|---|---|---|
| bolt_m16x50 | tray | 82 | 0.0 / 18.0 | 0.0 / 18.0 | 146 / 145 |
| bolt_m16x50 | bore | 201 | 0.8 / 1.0 | 0.3 / 0.6 | 966 / 607 |
| bolt_m24x70 | bore | 146 | 0.9 / 1.8 | 0.6 / 1.3 | 494 / 412 |
| bolt_m24x70 | tray | 45 | 0.0 / 24.5 | 0.0 / 24.5 | 178 / 181 |
| bolt_m30x100 | tray | 71 | 0.0 / 36.3 | 0.0 / 36.3 | 198 / 194 |
| bolt_m30x100 | bore | 74 | 1.7 / 2.4 | 1.5 / 2.4 | 520 / 398 |
| nut_m16 | tray | 69 | 0.0 / 19.2 | 0.0 / 18.1 | 470 / 297 |
| nut_m20 | tray | 109 | 0.0 / 6.0 | 0.0 / 0.1 | 1067 / 462 |
| nut_m24 | hex | 168 | 1.6 / 2.4 | 0.8 / 1.4 | 870 / 572 |
| nut_m24 | tray | 18 | 0.0 / 7.6 | 0.0 / 0.0 | 276 / 200 |
| nut_m30 | hex | 169 | 1.8 / 2.6 | 0.8 / 1.4 | 363 / 251 |
| nut_m30 | tray | 11 | 0.0 / 0.0 | 0.0 / 0.0 | 255 / 196 |
| nut_m36 | hex | 153 | 1.6 / 2.4 | 0.6 / 1.0 | 559 / 419 |
| nut_m36 | tray | 109 | 0.0 / 17.6 | 0.0 / 17.6 | 634 / 469 |
| washer_m20 | tray | 18 | 5.2 / 6.4 | 5.0 / 21.6 | 112 / 1200 |
| washer_m20 | bore | 30 | 1.9 / 3.9 | - | 1200 / 1200 |
| washer_m20 | on bolt | 6 | 2.5 / 2.7 | - | 313 / 1200 |
| washer_m33 | tray | 108 | 0.0 / 31.0 | 0.0 / 31.0 | 518 / 482 |
| washer_m33 | bore | 174 | 1.9 / 3.5 | 0.9 / 2.5 | 168 / 164 |
| washer_m33 | on bolt | 25 | 1.2 / 1.9 | 0.6 / 1.2 | 199 / 185 |

## Generated: 8. Per pack and profile

- v3 public: n=312, camera 73.7 pts (80% success), truth 91.8 pts (n=312)
- v3 wide: n=312, camera 68.1 pts (74% success), truth 91.9 pts (n=312)
- v4 public: n=648, camera 42.6 pts (43% success), truth 64.7 pts (n=648)
- v4 wide: n=648, camera 42.0 pts (43% success), truth 65.1 pts (n=648)

