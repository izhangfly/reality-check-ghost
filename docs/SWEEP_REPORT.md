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
