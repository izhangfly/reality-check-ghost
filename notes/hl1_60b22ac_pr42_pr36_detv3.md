# Hidden-like camera-path eval: taxonomy (2026-11-28 16:31 UTC)

Pack `/home/deploy/team/wt-evalsuite/configs/fastener_tasks_hl1`: 156 tasks, 305 jobs, bands {'public_level': 21, 'extreme': 15, 'bit_harder': 92, 'easier': 28}, profiles {'eval': 76, 'public': 229}. Points are engine-v2 per rep. Weighted = likelihood-weighted mean (bands {'easier': 0.4, 'public_level': 0.7, 'bit_harder': 1.0, 'much_harder': 0.5, 'extreme': 0.15}).

## Headline

| path | n | success | mean points [95% CI] | weighted | exceptions |
|---|---|---|---|---|---|
| truth (engine goals, true state) | 305 | 299/305 (98%) | 88.6 [86.8, 90.3] | 86.9 | 0 |
| truth-pplan (true state, judged planner adapter) | 305 | 295/305 (97%) | 87.5 [85.2, 89.5] | 86.1 | 0 |
| perception (camera path, judged-like) | 305 | 191/305 (63%) | 57.3 [52.7, 62.0] | 53.0 | 0 |
| perception, profile public | 229 | 146/229 (64%) | 58.3 [52.9, 63.6] | 53.7 | 0 |
| truth, profile public | 229 | 223/229 (97%) | 87.6 [85.3, 89.6] | 86.0 | 0 |
| perception, profile eval | 76 | 45/76 (59%) | 54.4 [45.0, 63.6] | 51.1 | 0 |
| truth, profile eval | 76 | 76/76 (100%) | 91.6 [89.2, 94.0] | 89.8 | 0 |

End reasons per path:

- truth: {'success': 299, 'step_limit': 6}
- truth-pplan: {'success': 295, 'step_limit': 10}
- perception: {'success': 191, 'step_limit': 114}

## Failure taxonomy (perception path; failed, low-scoring (< 0.8 x truth points), crashed or over the 60 s /act budget)

121 of 305 camera-path reps classified. Points lost = paired truth-run points minus camera points (truth success), else the family's median truth-success points minus camera points. Weighted lost = sum of lost x likelihood weight; per-rep share = weighted lost / sum of all weights (= points the weighted mean would gain if the class were fixed).

| class | reps | share of reps | mean pts lost | total lost | weighted lost | gain on weighted mean |
|---|---|---|---|---|---|---|
| perception | 109 | 35.7% | 76.4 | 8330 | 7379 | +29.99 |
| planner | 8 | 2.6% | 79.0 | 632 | 461 | +1.87 |
| controller | 4 | 1.3% | 80.8 | 323 | 323 | +1.31 |

### Subclasses

| class | subclass | reps | mean pts lost | weighted lost | gain on weighted mean | example reps (task seed profile) |
|---|---|---|---|---|---|---|
| perception | pose_error_8_50mm | 33 | 74.7 | 2267 | +9.21 | tr004_bolt_bore 1047000 public, tr010_bolt_bore 1107000 public, tr021_bolt_bore 1217000 public |
| perception | pose_ok | 19 | 81.4 | 1491 | +6.06 | tr006_bolt_bore 1067000 public, tr012_bolt_bore 1127000 public, tr014_bolt_bore 1147001 public |
| perception | decoy_picked | 10 | 89.0 | 727 | +2.95 | tr017_bolt_bore 1177001 public, tr033_nut_pocket 1337000 eval, tr036_nut_pocket 1367000 eval |
| perception | target_kit_absent | 9 | 87.1 | 598 | +2.43 | tr019_bolt_bore 1197001 eval, tr034_nut_pocket 1347000 eval, tr053_washer_hole 1537000 public |
| perception | plan_on_bad_detections | 6 | 84.9 | 447 | +1.82 | tr079_washer_on_bolt 1797000 public, tr081_washer_on_bolt 1817001 public, tr104_bolt_stand_tray 2047000 public |
| perception | near_miss_seat_offset | 6 | 74.8 | 392 | +1.59 | tr037_nut_pocket 1377000 public, tr056_washer_hole 1567001 eval, tr061_bolt_through 1617002 public |
| perception | wrong_size_id | 5 | 75.9 | 380 | +1.54 | tr022_nut_pocket 1227001 public, tr045_washer_hole 1457000 public, tr146_public_like 2467001 public |
| perception | phantom_or_wrong_instance | 5 | 72.5 | 363 | +1.47 | tr021_bolt_bore 1217001 public, tr029_nut_pocket 1297000 public, tr059_bolt_through 1597000 public |
| perception | goal_part_not_detected | 4 | 79.8 | 292 | +1.18 | tr034_nut_pocket 1347001 public, tr062_bolt_through 1627000 public, tr064_bolt_through 1647001 eval |
| perception | bolt_axis_error | 5 | 83.9 | 278 | +1.13 | tr017_bolt_bore 1177000 eval, tr020_bolt_bore 1207000 public, tr120_sort_mixed 2207001 eval |
| planner | wrong_seat | 5 | 82.6 | 242 | +0.99 | tr018_bolt_bore 1187000 public, tr110_part_tray 2107000 eval, tr110_part_tray 2107001 public |
| planner | decoy_picked+n_goals 3 vs 2 | 3 | 72.9 | 219 | +0.89 | tr063_bolt_through 1637000 public, tr063_bolt_through 1637001 public, tr073_bolt_through 1737001 public |
| controller | truth:grasp_miss | 2 | 82.1 | 164 | +0.67 | tr010_bolt_bore 1107001 public, tr068_bolt_through 1687001 public |
| controller | truth:repeated_attempts | 2 | 79.5 | 159 | +0.65 | tr072_bolt_through 1727000 public, tr108_part_tray 2087001 public |
| perception | low_quality | 6 | 22.1 | 73 | +0.30 | tr003_bolt_bore 1037001 eval, tr008_bolt_bore 1087001 eval, tr013_bolt_bore 1137001 eval |
| perception | kit_confusion | 1 | 73.2 | 73 | +0.30 | tr079_washer_on_bolt 1797001 public |

## Per-factor table (camera path vs truth, mean points per rep; n = camera reps)

**band**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| bit_harder | 192 | 98/192 | 46.2 [40.3, 52.1] | 188/192 | 84.7 | 83.7 | 38.5 |
| easier | 56 | 49/56 | 83.4 [74.3, 91.0] | 55/56 | 96.6 | 93.5 | 13.2 |
| public_level | 42 | 35/42 | 74.6 [63.3, 84.2] | 41/42 | 93.8 | 95.8 | 19.3 |
| extreme | 15 | 9/15 | 54.0 [31.1, 76.2] | 15/15 | 94.9 | 89.5 | 40.9 |

**family**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| bolt_bore | 42 | 29/42 | 59.6 [47.9, 71.2] | 41/42 | 92.7 | 90.7 | 33.2 |
| nut_pocket | 41 | 31/41 | 68.1 [55.8, 79.1] | 41/41 | 96.5 | 96.5 | 28.4 |
| bolt_through | 39 | 6/39 | 18.1 [10.6, 27.3] | 37/39 | 74.9 | 74.7 | 56.8 |
| sort_mixed | 34 | 21/34 | 53.2 [40.8, 65.5] | 34/34 | 85.2 | 84.9 | 32.0 |
| washer_on_bolt | 33 | 22/33 | 54.9 [41.2, 68.1] | 33/33 | 86.0 | 86.4 | 31.1 |
| public_like | 28 | 8/28 | 25.5 [13.6, 38.9] | 28/28 | 81.5 | 81.2 | 56.0 |
| washer_hole | 26 | 22/26 | 78.5 [65.6, 90.2] | 25/26 | 89.8 | 89.9 | 11.3 |
| bolt_stand_tray | 25 | 24/25 | 95.5 [86.8, 101.1] | 24/25 | 97.0 | 100.3 | 1.4 |
| part_tray | 20 | 15/20 | 76.2 [57.1, 93.1] | 19/20 | 94.2 | 77.6 | 18.1 |
| variants | 17 | 13/17 | 70.2 [50.1, 87.7] | 17/17 | 93.6 | 93.6 | 23.4 |

**n_goals**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| 1 | 172 | 136/172 | 72.5 [66.5, 78.1] | 170/172 | 94.8 | 94.3 | 22.3 |
| 2 | 117 | 47/117 | 36.8 [30.0, 44.0] | 113/117 | 80.4 | 79.6 | 43.6 |
| 3 | 16 | 8/16 | 44.2 [27.1, 61.6] | 16/16 | 82.1 | 72.0 | 38.0 |

**stack**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| none | 233 | 163/233 | 64.2 [59.0, 69.3] | 229/233 | 91.3 | 89.8 | 27.0 |
| bolt_through | 39 | 6/39 | 18.1 [10.6, 27.3] | 37/39 | 74.9 | 74.7 | 56.8 |
| washer_on_bolt | 33 | 22/33 | 54.9 [41.2, 68.1] | 33/33 | 86.0 | 86.4 | 31.1 |

**ordered**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| unordered | 268 | 178/268 | 60.6 [55.5, 65.4] | 264/268 | 90.3 | 89.0 | 29.8 |
| ordered | 37 | 13/37 | 33.8 [21.8, 46.3] | 35/37 | 76.0 | 76.2 | 42.2 |

**decoy**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| none | 190 | 122/190 | 58.3 [52.5, 63.9] | 186/190 | 87.9 | 86.5 | 29.6 |
| same_shape | 96 | 56/96 | 54.2 [45.7, 63.0] | 95/96 | 89.4 | 88.5 | 35.2 |
| other_shape | 12 | 9/12 | 71.4 [47.8, 93.2] | 11/12 | 88.2 | 88.2 | 16.8 |
| same_size | 7 | 4/7 | 49.0 [23.0, 77.1] | 7/7 | 97.3 | 97.3 | 48.3 |

**ref**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| shape | 192 | 124/192 | 59.0 [53.0, 64.7] | 187/192 | 88.0 | 86.6 | 29.0 |
| size | 106 | 63/106 | 54.8 [46.7, 62.8] | 105/106 | 89.2 | 88.4 | 34.3 |
| material->plain | 7 | 4/7 | 49.0 [23.0, 77.1] | 7/7 | 97.3 | 97.3 | 48.3 |

**goal_poses**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| lying | 99 | 76/99 | 73.2 [65.4, 80.3] | 98/99 | 92.5 | 92.2 | 19.2 |
| lying+standing | 68 | 38/68 | 51.4 [41.3, 61.7] | 65/68 | 84.2 | 85.4 | 32.7 |
| leaning+lying | 34 | 21/34 | 52.9 [39.5, 65.7] | 33/34 | 89.3 | 84.3 | 36.4 |
| lying+on_edge | 27 | 20/27 | 65.5 [51.1, 78.4] | 27/27 | 94.0 | 94.0 | 28.5 |
| leaning+lying+standing | 27 | 15/27 | 47.8 [33.0, 63.4] | 27/27 | 88.6 | 85.6 | 40.9 |
| leaning+lying+on_edge | 16 | 4/16 | 24.0 [8.8, 41.7] | 16/16 | 81.4 | 70.6 | 57.4 |
| lying+on_edge+standing | 12 | 7/12 | 48.6 [26.8, 69.0] | 12/12 | 85.3 | 86.9 | 36.8 |
| leaning+lying+on_edge+standing | 10 | 3/10 | 29.4 [7.8, 52.3] | 9/10 | 76.8 | 76.9 | 47.5 |
| leaning | 4 | 3/4 | 62.4 [20.5, 84.7] | 4/4 | 89.3 | 89.3 | 26.9 |
| on_edge | 3 | 1/3 | 26.7 [0.2, 77.9] | 3/3 | 92.5 | 92.6 | 65.7 |
| standing | 3 | 3/3 | 94.3 [86.5, 98.5] | 3/3 | 101.2 | 101.2 | 6.8 |
| leaning+on_edge | 2 | 0/2 | 3.8 [0.0, 7.5] | 2/2 | 74.2 | 74.2 | 70.5 |

**start_pose**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| lying | 99 | 76/99 | 73.2 [65.4, 80.3] | 98/99 | 92.5 | 92.2 | 19.2 |
| standing | 71 | 41/71 | 53.3 [43.2, 63.3] | 68/71 | 84.9 | 86.1 | 31.7 |
| leaning | 38 | 24/38 | 53.9 [41.5, 66.0] | 37/38 | 89.3 | 84.8 | 35.4 |
| on_edge | 30 | 21/30 | 61.6 [46.4, 75.7] | 30/30 | 93.8 | 93.9 | 32.2 |
| leaning+standing | 27 | 15/27 | 47.8 [33.0, 63.4] | 27/27 | 88.6 | 85.6 | 40.9 |
| leaning+on_edge | 18 | 4/18 | 21.7 [8.2, 38.6] | 18/18 | 80.6 | 71.0 | 58.9 |
| on_edge+standing | 12 | 7/12 | 48.6 [26.8, 69.0] | 12/12 | 85.3 | 86.9 | 36.8 |
| leaning+on_edge+standing | 10 | 3/10 | 29.4 [7.8, 52.3] | 9/10 | 76.8 | 76.9 | 47.5 |

**clutter**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| nut | 97 | 60/97 | 56.2 [47.8, 64.1] | 93/97 | 84.7 | 83.9 | 28.5 |
| washer | 86 | 55/86 | 58.5 [49.5, 67.3] | 86/86 | 92.3 | 92.3 | 33.8 |
| none | 81 | 42/81 | 47.6 [38.6, 56.7] | 79/81 | 85.1 | 82.8 | 37.5 |
| nut+washer | 41 | 34/41 | 76.7 [64.8, 86.7] | 41/41 | 97.0 | 95.0 | 20.3 |

**unused_seat**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| yes | 176 | 91/176 | 47.2 [41.0, 53.3] | 172/176 | 84.9 | 84.3 | 37.7 |
| no | 129 | 100/129 | 71.1 [64.8, 77.6] | 127/129 | 93.7 | 91.8 | 22.5 |

**nearest_ref**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| no | 213 | 136/213 | 58.4 [52.8, 63.8] | 208/213 | 88.0 | 86.4 | 29.5 |
| yes | 92 | 55/92 | 54.7 [45.9, 63.1] | 91/92 | 90.1 | 90.0 | 35.3 |

**goal_shapes**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| bolt | 78 | 60/78 | 71.2 [62.3, 79.5] | 77/78 | 95.3 | 94.3 | 24.1 |
| washer | 51 | 40/51 | 69.9 [59.5, 80.2] | 50/51 | 89.4 | 89.4 | 19.5 |
| bolt+nut | 50 | 20/50 | 35.6 [25.1, 45.7] | 49/50 | 82.4 | 82.3 | 46.8 |
| nut | 49 | 39/49 | 73.5 [62.6, 83.6] | 49/49 | 97.8 | 97.9 | 24.3 |
| bolt+washer | 45 | 13/45 | 29.3 [18.4, 40.4] | 42/45 | 75.9 | 73.9 | 46.5 |
| nut+washer | 16 | 11/16 | 59.5 [39.6, 77.2] | 16/16 | 86.5 | 86.5 | 27.0 |
| bolt+nut+washer | 16 | 8/16 | 44.2 [27.1, 61.6] | 16/16 | 82.1 | 72.0 | 38.0 |

**scene profile**

| profile | n | camera success | camera pts [95% CI] | truth success | truth pts | gap |
|---|---|---|---|---|---|---|
| public | 229 | 146/229 | 58.3 [52.9, 63.6] | 223/229 | 87.6 | 29.3 |
| eval | 76 | 45/76 | 54.4 [45.0, 63.6] | 76/76 | 91.6 | 37.2 |

/act wall time per rep (camera path, Modal containers, NOT the judged GPU): median 8.5 s, p90 33.3 s, max 58.4 s; reps over 60 s: 0.

## Every classified rep

| task | seed | profile | class | subclass | camera pts | truth pts | planner pts | steps | weight |
|---|---|---|---|---|---|---|---|---|---|
| tr010_bolt_bore | 1107001 | public | controller | truth:grasp_miss | 3.036 | 3.272 | 3.272 | 1200 | 1.0 |
| tr068_bolt_through | 1687001 | public | controller | truth:grasp_miss | 7.548 | 3.308 | 3.308 | 1200 | 1.0 |
| tr072_bolt_through | 1727000 | public | controller | truth:repeated_attempts | 7.623 | 3.427 | 3.427 | 1200 | 1.0 |
| tr108_part_tray | 2087001 | public | controller | truth:repeated_attempts | 8.818 | 8.676 | 8.676 | 1200 | 1.0 |
| tr020_bolt_bore | 1207000 | public | perception | bolt_axis_error|step_limit:grasp_miss | 0.0 | 105.893 | 105.893 | 1200 | 0.4 |
| tr157_public_like | 2577000 | public | perception | bolt_axis_error|step_limit:grasp_miss | 2.003 | 78.208 | 78.142 | 1200 | 1.0 |
| tr017_bolt_bore | 1177000 | eval | perception | bolt_axis_error|step_limit:push_loop | 0.736 | 79.761 | 79.761 | 1200 | 1.0 |
| tr120_sort_mixed | 2207001 | eval | perception | bolt_axis_error|step_limit:push_loop | 7.5 | 74.089 | 74.089 | 1200 | 1.0 |
| tr141_variants | 2417000 | public | perception | bolt_axis_error|step_limit:push_loop | 0.0 | 91.935 | 91.935 | 1200 | 0.15 |
| tr017_bolt_bore | 1177001 | public | perception | decoy_picked | 0.0 | 101.819 | 101.819 | 1200 | 1.0 |
| tr033_nut_pocket | 1337000 | eval | perception | decoy_picked | 0.0 | 96.072 | 96.072 | 1200 | 0.15 |
| tr036_nut_pocket | 1367000 | eval | perception | decoy_picked | 0.0 | 101.215 | 101.215 | 1200 | 1.0 |
| tr038_nut_pocket | 1387000 | eval | perception | decoy_picked | 0.0 | 95.944 | 95.944 | 1200 | 0.15 |
| tr120_sort_mixed | 2207000 | public | perception | decoy_picked | 7.5 | 73.893 | 73.893 | 1200 | 1.0 |
| tr126_sort_mixed | 2267000 | public | perception | decoy_picked | 0.0 | 92.29 | 92.776 | 1200 | 1.0 |
| tr145_public_like | 2457001 | public | perception | decoy_picked | 0.0 | 83.811 | 83.811 | 1200 | 1.0 |
| tr154_public_like | 2547000 | eval | perception | decoy_picked | 1.982 | 88.288 | 88.288 | 1200 | 1.0 |
| tr158_public_like | 2587001 | eval | perception | decoy_picked | 0.0 | 87.855 | 87.855 | 1200 | 1.0 |
| tr159_public_like | 2597001 | public | perception | decoy_picked | 0.0 | 78.41 | 78.41 | 1200 | 1.0 |
| tr062_bolt_through | 1627000 | public | perception | goal_part_not_detected|step_limit:grasp_miss | 7.5 | 80.368 | 80.943 | 1200 | 1.0 |
| tr064_bolt_through | 1647001 | eval | perception | goal_part_not_detected|step_limit:grasp_miss | 3.908 | 81.351 | 81.351 | 1200 | 1.0 |
| tr155_public_like | 2557001 | public | perception | goal_part_not_detected|step_limit:insert_place_fail | 2.069 | 78.936 | 78.936 | 1200 | 1.0 |
| tr034_nut_pocket | 1347001 | public | perception | goal_part_not_detected|step_limit:push_loop | 1.972 | 93.891 | 93.891 | 1200 | 0.7 |
| tr079_washer_on_bolt | 1797001 | public | perception | kit_confusion|step_limit:push_loop | 1.896 | 75.101 | 83.373 | 1200 | 1.0 |
| tr008_bolt_bore | 1087001 | eval | perception | low_quality|low:grasp_miss | 82.37 | 103.11 | 103.11 | 223 | 0.7 |
| tr003_bolt_bore | 1037001 | eval | perception | low_quality|low:placed_out_of_tolerance | 81.079 | 104.827 | 104.827 | 157 | 1.0 |
| tr039_nut_pocket | 1397000 | public | perception | low_quality|low:placed_out_of_tolerance | 79.654 | 102.053 | 102.053 | 183 | 0.4 |
| tr041_nut_pocket | 1417000 | public | perception | low_quality|low:placed_out_of_tolerance | 79.02 | 102.053 | 102.053 | 186 | 0.4 |
| tr048_washer_hole | 1487000 | eval | perception | low_quality|low:placed_out_of_tolerance | 73.64 | 95.884 | 96.272 | 170 | 0.4 |
| tr013_bolt_bore | 1137001 | eval | perception | low_quality|low:repeated_attempts | 80.605 | 100.995 | 100.995 | 317 | 0.4 |
| tr061_bolt_through | 1617002 | public | perception | near_miss_seat_offset|step_limit:grasp_miss | 11.364 | 71.718 | 71.718 | 1200 | 1.0 |
| tr082_washer_on_bolt | 1827001 | eval | perception | near_miss_seat_offset|step_limit:grasp_miss | 9.617 | 82.809 | 82.809 | 1200 | 1.0 |
| tr037_nut_pocket | 1377000 | public | perception | near_miss_seat_offset|step_limit:push_loop | 9.59 | 85.6 | 85.6 | 1200 | 1.0 |
| tr056_washer_hole | 1567001 | eval | perception | near_miss_seat_offset|step_limit:slow_step_limit | 4.23 | 99.739 | 99.739 | 1200 | 0.4 |
| tr132_sort_mixed | 2327002 | public | perception | near_miss_seat_offset|step_limit:slow_step_limit | 11.409 | 85.172 | 85.172 | 1200 | 1.0 |
| tr132_sort_mixed | 2327003 | public | perception | near_miss_seat_offset|step_limit:slow_step_limit | 11.411 | 81.655 | 81.655 | 1200 | 1.0 |
| tr021_bolt_bore | 1217001 | public | perception | phantom_or_wrong_instance|step_limit:grasp_miss | 0.079 | 75.469 | 75.469 | 1200 | 1.0 |
| tr029_nut_pocket | 1297000 | public | perception | phantom_or_wrong_instance|step_limit:grasp_miss | 7.5 | 88.253 | 88.253 | 1200 | 1.0 |
| tr059_bolt_through | 1597000 | public | perception | phantom_or_wrong_instance|step_limit:grasp_miss | 9.257 | 74.512 | 74.512 | 1200 | 1.0 |
| tr061_bolt_through | 1617001 | eval | perception | phantom_or_wrong_instance|step_limit:grasp_miss | 10.0 | 76.785 | 76.785 | 1200 | 1.0 |
| tr151_public_like | 2517001 | public | perception | phantom_or_wrong_instance|step_limit:grasp_miss | 7.5 | 82.035 | 82.035 | 1200 | 1.0 |
| tr079_washer_on_bolt | 1797000 | public | perception | plan_on_bad_detections | 2.031 | 77.588 | 86.904 | 1200 | 1.0 |
| tr081_washer_on_bolt | 1817001 | public | perception | plan_on_bad_detections | 0.0 | 96.722 | 96.722 | 1200 | 1.0 |
| tr104_bolt_stand_tray | 2047000 | public | perception | plan_on_bad_detections | 0.0 | 103.979 | 103.979 | 1200 | 0.4 |
| tr121_sort_mixed | 2217000 | public | perception | plan_on_bad_detections | 1.429 | 77.151 | 77.151 | 1200 | 1.0 |
| tr131_sort_mixed | 2317001 | eval | perception | plan_on_bad_detections | 7.5 | 92.053 | 92.053 | 1200 | 1.0 |
| tr148_public_like | 2487000 | public | perception | plan_on_bad_detections | 0.0 | 72.693 | 72.693 | 1200 | 1.0 |
| tr109_part_tray | 2097000 | public | perception | pose_error_8_50mm|low:push_loop | 77.078 | 104.809 | 104.809 | 1039 | 0.4 |
| tr004_bolt_bore | 1047000 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 0.0 | 87.954 | 87.954 | 1200 | 0.4 |
| tr010_bolt_bore | 1107000 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 0.0 | 90.264 | 90.264 | 1200 | 1.0 |
| tr031_nut_pocket | 1317000 | eval | perception | pose_error_8_50mm|step_limit:grasp_miss | 0.151 | 95.982 | 96.219 | 1200 | 0.4 |
| tr032_nut_pocket | 1327000 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 0.075 | 91.902 | 91.902 | 1200 | 0.7 |
| tr058_bolt_through | 1587000 | eval | perception | pose_error_8_50mm|step_limit:grasp_miss | 7.5 | 81.773 | 81.773 | 1200 | 1.0 |
| tr060_bolt_through | 1607000 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 7.763 | 80.793 | 80.793 | 1200 | 1.0 |
| tr060_bolt_through | 1607001 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 3.568 | 89.818 | 75.488 | 1200 | 1.0 |
| tr061_bolt_through | 1617000 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 10.0 | 80.604 | 80.604 | 1200 | 1.0 |
| tr064_bolt_through | 1647000 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 7.5 | 74.003 | 89.179 | 1200 | 1.0 |
| tr065_bolt_through | 1657000 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 7.819 | 72.725 | 72.725 | 1200 | 1.0 |
| tr065_bolt_through | 1657001 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 7.533 | 78.587 | 78.587 | 1200 | 1.0 |
| tr066_bolt_through | 1667000 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 7.5 | 75.202 | 75.202 | 1200 | 1.0 |
| tr067_bolt_through | 1677000 | eval | perception | pose_error_8_50mm|step_limit:grasp_miss | 7.663 | 75.223 | 75.223 | 1200 | 1.0 |
| tr067_bolt_through | 1677001 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 7.5 | 74.513 | 74.513 | 1200 | 1.0 |
| tr068_bolt_through | 1687000 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 7.584 | 75.223 | 75.223 | 1200 | 1.0 |
| tr070_bolt_through | 1707001 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 8.115 | 88.393 | 88.393 | 1200 | 1.0 |
| tr071_bolt_through | 1717001 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 7.712 | 74.031 | 74.031 | 1200 | 1.0 |
| tr074_bolt_through | 1747001 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 7.5 | 78.821 | 78.821 | 1200 | 1.0 |
| tr075_bolt_through | 1757000 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 7.953 | 75.115 | 75.115 | 1200 | 1.0 |
| tr121_sort_mixed | 2217001 | eval | perception | pose_error_8_50mm|step_limit:grasp_miss | 0.0 | 85.689 | 85.664 | 1200 | 1.0 |
| tr127_sort_mixed | 2277001 | eval | perception | pose_error_8_50mm|step_limit:grasp_miss | 9.088 | 75.312 | 75.312 | 1200 | 1.0 |
| tr137_variants | 2377001 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 0.0 | 70.229 | 70.229 | 1200 | 0.7 |
| tr152_public_like | 2527000 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 3.679 | 74.415 | 73.137 | 1200 | 1.0 |
| tr155_public_like | 2557000 | eval | perception | pose_error_8_50mm|step_limit:grasp_miss | 0.0 | 89.122 | 89.122 | 1200 | 1.0 |
| tr157_public_like | 2577001 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 7.5 | 82.849 | 82.849 | 1200 | 1.0 |
| tr130_sort_mixed | 2307000 | public | perception | pose_error_8_50mm|step_limit:insert_place_fail | 7.5 | 91.59 | 92.41 | 1200 | 1.0 |
| tr145_public_like | 2457000 | public | perception | pose_error_8_50mm|step_limit:insert_place_fail | 2.143 | 82.483 | 82.483 | 1200 | 1.0 |
| tr151_public_like | 2517000 | eval | perception | pose_error_8_50mm|step_limit:insert_place_fail | 7.5 | 83.652 | 83.652 | 1200 | 1.0 |
| tr072_bolt_through | 1727001 | public | perception | pose_error_8_50mm|step_limit:push_loop | 7.5 | 79.036 | 79.036 | 1200 | 1.0 |
| tr152_public_like | 2527001 | public | perception | pose_error_8_50mm|step_limit:push_loop | 0.155 | 75.439 | 75.439 | 1200 | 1.0 |
| tr021_bolt_bore | 1217000 | public | perception | pose_error_8_50mm|step_limit:slow_step_limit | 3.319 | 92.41 | 92.427 | 1200 | 1.0 |
| tr138_variants | 2387000 | eval | perception | pose_error_8_50mm|step_limit:slow_step_limit | 3.232 | 79.018 | 79.018 | 1200 | 0.7 |
| tr006_bolt_bore | 1067000 | public | perception | pose_ok|step_limit:grasp_miss | 0.0 | 92.603 | 92.603 | 1200 | 1.0 |
| tr012_bolt_bore | 1127000 | public | perception | pose_ok|step_limit:grasp_miss | 0.0 | 106.203 | 106.203 | 1200 | 0.7 |
| tr014_bolt_bore | 1147001 | public | perception | pose_ok|step_limit:grasp_miss | 0.0 | 89.518 | 89.518 | 1200 | 1.0 |
| tr057_bolt_through | 1577001 | public | perception | pose_ok|step_limit:grasp_miss | 7.95 | 89.806 | 89.806 | 1200 | 1.0 |
| tr058_bolt_through | 1587001 | public | perception | pose_ok|step_limit:grasp_miss | 8.144 | 78.699 | 78.699 | 1200 | 1.0 |
| tr059_bolt_through | 1597001 | public | perception | pose_ok|step_limit:grasp_miss | 8.088 | 77.728 | 77.728 | 1200 | 1.0 |
| tr061_bolt_through | 1617003 | eval | perception | pose_ok|step_limit:grasp_miss | 10.241 | 76.488 | 76.351 | 1200 | 1.0 |
| tr074_bolt_through | 1747000 | public | perception | pose_ok|step_limit:grasp_miss | 7.5 | 84.165 | 84.165 | 1200 | 1.0 |
| tr076_washer_on_bolt | 1767000 | eval | perception | pose_ok|step_limit:grasp_miss | 3.679 | 88.411 | 88.411 | 1200 | 1.0 |
| tr083_washer_on_bolt | 1837000 | public | perception | pose_ok|step_limit:grasp_miss | 3.046 | 92.393 | 92.22 | 1200 | 1.0 |
| tr088_washer_on_bolt | 1887000 | public | perception | pose_ok|step_limit:grasp_miss | 0.0 | 93.713 | 93.713 | 1200 | 1.0 |
| tr090_washer_on_bolt | 1907001 | public | perception | pose_ok|step_limit:grasp_miss | 0.0 | 86.452 | 86.452 | 1200 | 1.0 |
| tr092_washer_on_bolt | 1927001 | public | perception | pose_ok|step_limit:grasp_miss | 3.195 | 94.132 | 94.132 | 1200 | 1.0 |
| tr127_sort_mixed | 2277000 | public | perception | pose_ok|step_limit:grasp_miss | 8.832 | 82.293 | 82.293 | 1200 | 1.0 |
| tr144_variants | 2447001 | public | perception | pose_ok|step_limit:grasp_miss | 0.0 | 75.835 | 75.835 | 1200 | 0.7 |
| tr149_public_like | 2497000 | public | perception | pose_ok|step_limit:grasp_miss | 7.5 | 82.113 | 74.073 | 1200 | 1.0 |
| tr159_public_like | 2597000 | public | perception | pose_ok|step_limit:grasp_miss | 7.5 | 79.364 | 79.364 | 1200 | 1.0 |
| tr066_bolt_through | 1667001 | eval | perception | pose_ok|step_limit:push_loop | 2.109 | 73.111 | 73.111 | 1200 | 1.0 |
| tr119_sort_mixed | 2197000 | eval | perception | pose_ok|step_limit:push_loop | 3.419 | 84.023 | 84.023 | 1200 | 1.0 |
| tr019_bolt_bore | 1197001 | eval | perception | target_kit_absent|step_limit:grasp_miss | 0.0 | 73.708 | 73.708 | 1200 | 1.0 |
| tr034_nut_pocket | 1347000 | eval | perception | target_kit_absent|step_limit:grasp_miss | 0.205 | 87.94 | 88.428 | 1200 | 0.7 |
| tr053_washer_hole | 1537000 | public | perception | target_kit_absent|step_limit:grasp_miss | 0.034 | 95.51 | 95.51 | 1200 | 1.0 |
| tr053_washer_hole | 1537001 | eval | perception | target_kit_absent|step_limit:grasp_miss | 0.022 | 102.214 | 102.214 | 1200 | 1.0 |
| tr073_bolt_through | 1737000 | public | perception | target_kit_absent|step_limit:grasp_miss | 0.774 | 79.365 | 79.021 | 1200 | 1.0 |
| tr087_washer_on_bolt | 1877000 | public | perception | target_kit_absent|step_limit:grasp_miss | 0.0 | 96.504 | 96.504 | 1200 | 0.15 |
| tr094_washer_on_bolt | 1947000 | public | perception | target_kit_absent|step_limit:grasp_miss | 0.0 | 91.974 | 91.974 | 1200 | 0.15 |
| tr150_public_like | 2507001 | eval | perception | target_kit_absent|step_limit:grasp_miss | 7.5 | 82.938 | 82.999 | 1200 | 1.0 |
| tr123_sort_mixed | 2237000 | public | perception | target_kit_absent|step_limit:push_loop | 7.521 | 89.941 | 89.941 | 1200 | 1.0 |
| tr022_nut_pocket | 1227001 | public | perception | wrong_size_id | 7.5 | 88.28 | 88.28 | 1200 | 1.0 |
| tr045_washer_hole | 1457000 | public | perception | wrong_size_id | 2.143 | 83.86 | 83.86 | 1200 | 1.0 |
| tr146_public_like | 2467001 | public | perception | wrong_size_id | 9.141 | 80.86 | 80.86 | 1200 | 1.0 |
| tr148_public_like | 2487001 | eval | perception | wrong_size_id | 7.5 | 75.716 | 75.716 | 1200 | 1.0 |
| tr153_public_like | 2537001 | public | perception | wrong_size_id | 7.5 | 84.65 | 84.65 | 1200 | 1.0 |
| tr063_bolt_through | 1637000 | public | planner | decoy_picked+n_goals 3 vs 2 | 7.777 | 81.715 | 81.715 | 1200 | 1.0 |
| tr063_bolt_through | 1637001 | public | planner | decoy_picked+n_goals 3 vs 2 | 3.047 | 75.107 | 80.799 | 1200 | 1.0 |
| tr073_bolt_through | 1737001 | public | planner | decoy_picked+n_goals 3 vs 2 | 0.0 | 72.772 | 72.772 | 1200 | 1.0 |
| tr018_bolt_bore | 1187000 | public | planner | wrong_seat | 0.0 | 81.73 | 0.0 | 1200 | 0.15 |
| tr110_part_tray | 2107000 | eval | planner | wrong_seat | 8.799 | 97.515 | 7.5 | 1200 | 0.4 |
| tr110_part_tray | 2107001 | public | planner | wrong_seat | 7.5 | 87.63 | 7.5 | 1200 | 0.4 |
| tr113_part_tray | 2137000 | public | planner | wrong_seat | 6.001 | 84.069 | 6.003 | 1200 | 1.0 |
| tr113_part_tray | 2137003 | eval | planner | wrong_seat | 6.061 | 90.635 | 6.063 | 1200 | 1.0 |

