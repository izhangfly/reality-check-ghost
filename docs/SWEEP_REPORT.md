# Random failure sweep (camera path)

Continuous sweep: every batch runs fresh random scenes on the current best build with cameras (perception path), then
`tools/sweep_classify.py` puts every failed or low-scoring episode into one failure mode, ranked by points lost.
Eval only: no policy code is changed here.

## How a batch is built and run

- Scenes (only from the public rules and the parts kit):
  - `tools/gen_standins.py --seed S` (54 v4 stand-in task forms: every kit part, every seat type, 1-3 goals, ordered,
    decoys, size-only phrasings, start poses lying / standing / leaning / on edge, clutter), our wide profile;
  - `tools/gen_fastener_stress.py --seed S --tasks 45` (G2 stress axes: far edges, near the fixture, adjacent decoys,
    dense, forced poses, extreme yaw), our wide profile;
  - the same stand-in pack under the champion-gate eval-like profile
    (`configs/champion_gate/standins/profiles/eval.json`: fixture +-6 cm / +-35 deg, tripods +-3 cm / +-3 deg, up to 4
    touching clutter parts), about a third of the batch.
- Run: `tools/modal_stress.py --pack PACK --seeds SEED --profile wide` (camera path, official step limits, engine
  a4979fc), one fresh episode seed per batch.
- Classify: `python tools/sweep_classify.py RUN.json ... --md REPORT.md --json FAILS.json`.
- Repro video: `python tools/record_fail.py REPO perception TASK SEED OUT.mp4 PACK wide`.

## Batch 1 (28 Nov, ~19:05-19:25), build-sub5b b73ce61 + det_real_v3

Packs `configs/sweep/b1_standins` (seed 31005), `configs/sweep/b1_stress` (seed 31003), `configs/sweep/b1_evalprof`
(seed 31004). 153 camera episodes: **78 succeeded (51%), mean 48.9 points**. Eval-like profile 29/54 (50.2), wide
49/99 (48.2): the eval-like profile is not worse than our wide profile on these scenes.

Points lost per episode, grouped by root cause (all 153 episodes in the denominator):

| root cause | eps | pts lost / ep | how it shows up | example (task, seed, pack) |
|---|---|---|---|---|
| **On-edge nut misread** | 28 | **17.8** | the on-edge goal nut is read as flat (11), missed at step 0 (~9), or read one size up/down with 24-31 mm xy error (4); then wrong grasp / goal skipped / false done. **Only 8 of 39 episodes with an on-edge goal nut succeed (21%), vs 16 of 25 for other nut goals** | v4_34_size_nut s31004 (b1_evalprof), v4_07_tray_nut_m30 s31004, v4_35_size_nut s31005 (b1_standins) |
| Grasp-miss loop on flat small parts | 11 | 6.6 | 6-8 grasp misses at the same spot on flat washers / M12-M20 nuts, all with close-phase xy error > 8 mm (step-0 xy error often only 1-4 mm) | v4_03_tray_nut_m12 s31005, v4_10_tray_washer_m16 s31005 (b1_standins) |
| **Lying M24x70 bolt read as M30x100** | 9 | 5.6 | the M24 is sized as an M30 (phantom M30 + M24 'missed', or est kit M30 at 5-23 mm); the plan then picks the wrong bolt or none | v4_01_tray_bolt_m24x70 s31005 (b1_standins) and s31004 (b1_evalprof), b1_019_edge_front s31003 |
| Whole scene unseen (far-edge spawn) | 7 | 4.0 | no part at all is detected when the task part is at the far +x / reach spawn bound (G2 edge axes) | b1_003_edge_reach s31003, b1_037_edge_front s31003 |
| Stale track | 5 | 2.8 | goal part fine at step 0 (< 4 mm) but lost or > 15 mm off at the end (mostly bolts after a push/release) | v4_50_multi3_1 s31005 |
| False done | 3 | 1.7 | 'placed (own estimate; perception stale)', the engine says not met | v4_26_onbolt_washer_m16_bolt_m16 s31004 |
| Low precision (success) | 14 | 1.9 | washer-on-bolt tilt (q 0.15-0.3) and position | v4_27_onbolt_washer_m20_bolt_m16 s31005 |
| other (planner, standing/tilted bolt pose, touch reject) | 13 | 6.4 | single episodes each | |

The per-mode table straight from the classifier is in the batch report (`b1_report.md` next to the run JSONs).

Videos (Tejas's store, `videos/sweep/`): `onedge_v4_34_size_nut_s31004.mp4` (eval-like profile; nut_m12 on edge read
as flat; the policy tries 4 parts, pushes one, then reports done at step 538 with nothing placed, 0 pts) and
`m24asm30_v4_01_s31005.mp4` (M24 read as M30, the plan targets the wrong bolt, 400-step approaches, 0 pts).

### Batch 1 re-run on sub6 (build-sub6 d69c030 + det_alex_v1; same 153 (task, seed) jobs)

Branch `random-sweep-sub6` (= build-sub6 + these tools). **92/153 succeeded (60%), mean 56.6 points** (sub5b: 78, 48.9).

| slice | sub5b | sub6 + det_alex_v1 | diff / ep | better / worse (> 5 pts) |
|---|---|---|---|---|
| stand-ins, wide (seed 31005) | 48.9 | 66.4 | **+17.5** | 16 / 5 |
| G2 stress, wide (seed 31003) | 47.3 | 59.2 | **+11.9** | 15 / 3 |
| stand-ins, eval-like (seed 31004) | 50.2 | 44.6 | -5.6 | 7 / 16 |

**Caveat on the eval-like row.** The engine draws the scene variation (camera jitter, fixture pose, light) from the
episode seed, so all 54 tasks of one seed share ONE camera/fixture draw (every tray seat error in that slice is the
same 1.99 / -1.87 mm). That row is one scene draw, not 54 independent samples: treat it as "watch", not as a
regression. The losses there are mostly small washer/nut position losses plus a few single failures. From batch 2 on,
every task gets its own seed (`modal_stress.py --seed-per-task BASE --reps N`).

Root causes on sub6 (points lost per episode, all 153 episodes):

| root cause | sub5b | sub6 | note |
|---|---|---|---|
| **On-edge nut misread** | 18.3 (29 eps) | **17.4 (29 eps)** | unchanged. Goal nut on edge: 10/39 succeed. Step 0 reads it as flat 15, misses it 10, on edge (right) 4. Then: grasp misses at the same spot 13-14, touch reject 10 (-> goal skipped 6), 'placed (own estimate)' 6, still on edge after pushes 5. By kit: M12 1/3, M16 2/13, M20 2/6, M24 3/8, M30 1/7, M36 1/10 |
| Goal part at the far spawn edge unseen | 3.9 | 4.6 | G2 edge_reach / edge_front axes |
| Other goal part missed / mis-located > 6 cm / mis-sized | 5.0 | 3.6 | flat small washers and nuts in clutter; several are detected but placed > 6 cm off (a same-kit phantom exists) |
| Bolt pose wrong (tilted read as lying / standing) | 2.4 | 2.8 | |
| Low precision on successes | 2.0 | 2.6 | washer position under the eval-like draw |
| **Lying M24 read as M30** | 5.6 | 2.4 | mostly fixed by det_alex_v1 (M24-goal episodes 14/31 -> 18/31) |
| Grasp-miss loop, flat small parts | 6.1 | 2.4 | mostly fixed (on a non-on-edge part) |
| False done | 1.7 | 1.4 | |

## Batch 2 (28 Nov, ~21:35), build-sub7b e8b4f3a + det_alex_v1, packed L40S

513 camera episodes, one distinct seed per task (packs `configs/sweep/b2_standins` x4 reps, `b2_stress` x3, `b2_evalprof` x3),
`tools/sweep_packed.py --eval-fast --deterministic`: 11 minutes, about $3.4 on Tejas's Modal. **375/513 ok (73%), 67.7 pts**;
0 crashes, 1 protective stop (speed:tcp 0.613 m/s, b2_025_pose s42115), 4 episodes with an /act call > 3 s.

| slice | eps | ok | mean pts |
|---|---|---|---|
| stand-ins, wide | 216 | 181 | 77.8 |
| G2 stress, wide | 135 | 72 | 48.8 |
| stand-ins, eval-like profile | 162 | 122 | 69.9 |

Eval-like is not worse than wide stand-ins' neighbours once each task has its own seed (batch 1's -5.6 was one scene draw).

**On-edge nuts: 75/123 (61%) goal-nut episodes succeed, from 10/39 (26%) on sub6** (different scenes; by kit M12 10/19, M16 6/15, M20 7/11, M24 14/21, M30 23/41, M36 19/29). #128 touch_onedge etc. work. Still the weakest nut case (M16 40%).

Top modes now (pts lost / ep, 513 eps):

| mode | eps | pts/ep | note |
|---|---|---|---|
| goal part at far spawn edge never seen | 30 | 5.6 | G2 edge_reach / edge_front / edge_right axes (21 of 30); lying M24/M30 bolts to tray, M30 nuts. Stress-only geometry; check it is inside the judged spawn box before spending effort |
| grasp-miss loop | 31 | 5.5 | washer over M16/M20 bore (6), washer on M16 bolt (6), M16 bolt into bore (5), flat washers to tray (3), M36 nut to hex (3); 23/31 are small parts, 27/31 have close-phase xy error > 8 mm |
| goal part missed at step 0 (seen later) / mis-located > 6 cm | 30 | 5.0 | multi-goal scenes with clutter |
| low precision on successes, washer position | 50 | 2.1 | washer position error 4-5 mm vs 5 mm tolerance |
| on-edge nut read as flat | 10 | 1.8 | |
| false done ("placed (own estimate)") | 7 | 1.2 | small washers |
| order violated | 6 | 0.9 | ordered tasks with washers, goal 2 before goal 1 |

## Batch 3 (28 Nov, ~22:30), build-sub8 6f606e7 + det_alex_v1, packed L40S

`random-sweep-sub8` @d4e5991, 651 episodes in 7.5 min (about $3 on Tejas's Modal): 513 fresh random scenes (packs `b3_*`, a distinct seed per
task) plus a re-run (`--repro`) of every episode that FAILED in batch 2 (138). 0 crashes, 1 protective stop (the same b2_025_pose s42115), 4 /act > 3 s.

| slice | eps | ok | mean pts |
|---|---|---|---|
| fresh: stand-ins, wide | 216 | 180 (83%) | 77.2 |
| fresh: G2 stress | 135 | 78 (58%) | 52.9 |
| fresh: eval-like | 162 | 127 (78%) | 72.9 |
| **fresh total** | 513 | 385 (75%) | **69.4** (sub7b batch 2: 67.7, different scenes) |
| batch-2 failures re-run on sub8 | 138 | 21 (15%) | 15.0 (was 3.5) |

On-edge goal nut: 83/119 (70%). Top modes on fresh scenes (pts/ep): grasp-miss loop 7.3 (40 eps; 31 are washers, and in 20 of
the 31 flat-washer cases the step-0 position error is <= 8 mm, so it is the pickup, not perception: thin washer not lifted, then
'estimate suspect at the same spot' x35), goal part never seen 5.8 (far-edge stress axes), missed at step 0 1.7, mis-sized 1.6,
mis-located > 6 cm 1.5, washer position precision 1.5, on-edge nut read flat 1.3, order violated 0.9, decoy placed 0.8.

## Batch 4 (28 Nov, ~23:00), build-sub9 bdd9413 (sub8 + #145 state head + #146 onedge_abort) + det_alex_v1 + statehead weights

Branch `random-sweep-sub9` @acb3f84; 641 episodes, 4.3 min, about $3.5 on Tejas's Modal: 513 fresh scenes (`b4_*`) + re-run of the 128 batch-3 failures.
0 crashes, **0 protective stops, 0 /act calls > 3 s**.

| slice | eps | ok | mean pts |
|---|---|---|---|
| fresh: stand-ins, wide | 216 | 172 (80%) | 74.3 |
| fresh: G2 stress | 135 | 95 (70%) | 63.8 |
| fresh: eval-like | 162 | 126 (78%) | 71.9 |
| **fresh total** | 513 | 393 (77%) | **70.8** (sub8 batch 3: 69.4; different scenes) |
| batch-3 failures re-run on sub9 | 128 | 39 (30%) | 29.3 (was 3.3) |

On-edge goal nut 76/128 (59%; sub8 70%, different scenes: no visible gain from the state head here). Top modes (pts/ep): grasp-miss loop 6.5
(37), missed at step 0 but seen later 4.0, never seen 3.3, mis-sized 3.2 (up from 1.6: e.g. s6_01_tray_bolt_m24x70 s61001, M24 read as M16), false done 1.4, washer position precision 1.4, order violated 0.6.

## Batch 5 (28 Nov, ~23:50), build-sub9.5 cacb762 (sub9 + #135 onedge_reacquire + #137 servo guard) + det_alex_v1 + statehead weights

Branch `random-sweep-sub95` @6a69c21; 633 episodes, 6.6 min, about $1.2-3 on Tejas's Modal: 513 fresh scenes (`b5_*`) + re-run of the 120 batch-4 failures.
0 crashes, 0 protective stops, 2 /act calls > 3 s.

| slice | eps | ok | mean pts |
|---|---|---|---|
| fresh: stand-ins, wide | 216 | 179 (83%) | 78.3 |
| fresh: G2 stress | 135 | 97 (72%) | 66.3 |
| fresh: eval-like | 162 | 132 (81%) | 76.6 |
| **fresh total** | 513 | 408 (80%) | **74.6** (sub9 batch 4: 70.8; different scenes) |
| batch-4 failures re-run | 120 | 6 (5%) | 7.0 (was 3.1) |

On-edge goal nut 107/149 (72%). Top modes (pts/ep): never seen 4.4 (edge stress), missed at step 0 but seen later 3.9, grasp-miss loop 3.9 (batch 4: 6.5),
mis-sized 1.6, mis-located 1.3, washer position precision 1.2, stale track 0.7, planner wrong size 0.6.

## Batch 6 (29 Nov, ~00:10), build-sub9p5 cacb762 again (same build as batch 5, fresh scenes = a noise estimate)

`random-sweep-sub95` @5ecd668; 618 episodes, 5.4 min, about $1.5. Fresh 513: **422 ok (82%), 76.5 pts** (stand-ins 83.8, eval-like 79.7, G2 stress 61.0); batch 5 on the same build: 74.6, so
scene-to-scene noise between 513-episode batches is about +-2 pts. 0 crashes, 0 stops, 5 /act > 3 s. On-edge goal nuts 90/121 (74%). Batch-5 failures re-run: 2/105 pass (the leftovers are stubborn or in the stress-only far-edge bucket).
Top modes (pts/ep): never seen 4.8 (edge stress), grasp-miss 3.5, missed at step 0 3.2, washer position 1.2, mis-sized 0.9, false done 0.8, order violated 0.7. Rows: docs/sweep_runs/b6_fresh.json.gz.

## Batch 7 (29 Nov, ~00:40), build-sub9p5 cacb762, 1539 fresh episodes (3 independent pack sets b7a/b7b/b7c)

Branch `random-sweep-sub95` @0548930; 10.9 min on 12 L40S, about $3.2 on Tejas's Modal. **1217/1539 ok (79%), 73.9 pts**: stand-ins 541/648 (78.0), eval-like 400/486 (77.3), G2 stress 276/405 (63.1). 0 crashes, 0 protective stops, 5 /act > 3 s. On-edge goal nuts 287/401 (72%).
Rows: docs/sweep_runs/b7_sub95.json.gz. Rarer modes visible at this size (pts/ep): never seen 5.4, grasp-miss 5.1 (nut->tray 21, washer->M16/M20 bore 21, washer->bolt 16, washer->tray 13), missed at step 0 3.0, washer position 1.7,
mis-located 1.0, mis-sized 0.9, false done 0.8, order violated 0.75 (15), washer tilt 0.5, stale track 0.5.
**Planner modes (0.5 pts/ep, 16 eps; owners Ian / Alex #45):** (a) 'washer onto / over a BOLT' read as 'washer to tray' (3: 'Drop the 33 mm washer over the 30 mm bolt' e9b_28 s98028, 'Put the 33 mm washer onto the 30 mm bolt, around its shank' e9c_28 s101136, 'Thread the washer onto the M16x50 bolt so it rests on the head' s9c_27 s99027);
(b) 'put the washer over the hole and push the bolt through' plans the washer goal TWICE (e9a_25 s95133, e9c_24 s101132); (c) size reference resolved to the wrong part, 5 eps ('Put the medium nut in the tray' -> M24 instead of M20, e9b_35_size_nut s98035; 'First put the smaller nut ..., then carry the 20 mm nut' -> M24, s9b_45 s96207; 'the smaller of the two bolts' -> M24, s9c_29 s99191); (d) swapped washer sizes for two-hole tasks (s9a_45_multi2o_1 s93045).
