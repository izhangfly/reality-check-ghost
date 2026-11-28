# Hidden-like camera-path eval: taxonomy (2026-11-28 15:50 UTC)

Pack `/home/deploy/team/wt-evalsuite/configs/fastener_tasks_hl1`: 156 tasks, 305 jobs, bands {'public_level': 21, 'extreme': 15, 'bit_harder': 92, 'easier': 28}, profiles {'eval': 76, 'public': 229}. Points are engine-v2 per rep. Weighted = likelihood-weighted mean (bands {'easier': 0.4, 'public_level': 0.7, 'bit_harder': 1.0, 'much_harder': 0.5, 'extreme': 0.15}).

## Headline

| path | n | success | mean points [95% CI] | weighted | exceptions |
|---|---|---|---|---|---|
| truth (engine goals, true state) | 305 | 157/305 (51%) | 48.9 [43.8, 54.1] | 46.0 | 0 |
| truth-pplan (true state, judged planner adapter) | 305 | 157/305 (51%) | 48.7 [43.8, 53.7] | 46.0 | 0 |
| perception (camera path, judged-like) | 305 | 78/305 (26%) | 24.7 [20.4, 29.4] | 21.6 | 0 |
| perception, profile public | 229 | 61/229 (27%) | 25.6 [20.5, 30.8] | 21.9 | 0 |
| truth, profile public | 229 | 115/229 (50%) | 47.6 [41.5, 53.5] | 44.4 | 0 |
| perception, profile eval | 76 | 17/76 (22%) | 22.1 [13.9, 30.4] | 20.7 | 0 |
| truth, profile eval | 76 | 42/76 (55%) | 53.0 [42.4, 63.2] | 50.6 | 0 |

End reasons per path:

- truth: {'success': 157, 'protective_stop': 147, 'step_limit': 1}; protective stops by limit {'plane:left': 7, 'speed:tcp': 132, 'plane:front': 8}
- truth-pplan: {'success': 157, 'protective_stop': 145, 'step_limit': 3}; protective stops by limit {'speed:tcp': 128, 'plane:left': 9, 'plane:front': 8}
- perception: {'protective_stop': 160, 'success': 78, 'step_limit': 67}; protective stops by limit {'speed:tcp': 133, 'plane:front': 11, 'plane:left': 10, 'plane:right': 6}

## Failure taxonomy (perception path; failed, low-scoring (< 0.8 x truth points), crashed or over the 60 s /act budget)

231 of 305 camera-path reps classified. Points lost = paired truth-run points minus camera points (truth success), else the family's median truth-success points minus camera points. Weighted lost = sum of lost x likelihood weight; per-rep share = weighted lost / sum of all weights (= points the weighted mean would gain if the class were fixed).

| class | reps | share of reps | mean pts lost | total lost | weighted lost | gain on weighted mean |
|---|---|---|---|---|---|---|
| protective_stop | 160 | 52.5% | 88.0 | 14077 | 11505 | +46.76 |
| perception | 65 | 21.3% | 82.4 | 5357 | 4600 | +18.70 |
| controller | 3 | 1.0% | 90.5 | 271 | 242 | +0.98 |
| planner | 3 | 1.0% | 92.4 | 277 | 144 | +0.58 |

### Subclasses

| class | subclass | reps | mean pts lost | weighted lost | gain on weighted mean | example reps (task seed profile) |
|---|---|---|---|---|---|---|
| protective_stop | speed (truth run too) | 106 | 87.5 | 7965 | +32.37 | tr022_nut_pocket 1227001 public, tr023_nut_pocket 1237000 public, tr023_nut_pocket 1237001 public |
| protective_stop | speed (camera only) | 27 | 82.2 | 1754 | +7.13 | tr004_bolt_bore 1047000 public, tr004_bolt_bore 1047001 public, tr010_bolt_bore 1107000 public |
| perception | step_limit:grasp_miss | 14 | 86.2 | 1097 | +4.46 | tr006_bolt_bore 1067000 public, tr021_bolt_bore 1217001 public, tr024_nut_pocket 1247000 public |
| protective_stop | plane (truth run too) | 15 | 96.5 | 1042 | +4.24 | tr010_bolt_bore 1107001 public, tr029_nut_pocket 1297001 public, tr072_bolt_through 1727001 public |
| perception | plan_on_bad_detections | 13 | 85.8 | 1022 | +4.15 | tr029_nut_pocket 1297000 public, tr032_nut_pocket 1327001 public, tr037_nut_pocket 1377001 eval |
| perception | decoy_picked | 11 | 92.4 | 871 | +3.54 | tr000_bolt_bore 1007001 public, tr003_bolt_bore 1037000 eval, tr017_bolt_bore 1177001 public |
| protective_stop | plane (camera only) | 12 | 94.0 | 745 | +3.03 | tr007_bolt_bore 1077000 public, tr017_bolt_bore 1177000 eval, tr070_bolt_through 1707000 public |
| perception | step_limit:insert_place_fail | 6 | 77.3 | 464 | +1.89 | tr022_nut_pocket 1227000 public, tr045_washer_hole 1457000 public, tr045_washer_hole 1457001 eval |
| perception | wrong_size_id | 6 | 81.3 | 431 | +1.75 | tr031_nut_pocket 1317000 eval, tr040_nut_pocket 1407000 public, tr040_nut_pocket 1407001 eval |
| perception | step_limit:slow_step_limit | 7 | 92.0 | 420 | +1.71 | tr021_bolt_bore 1217000 public, tr046_washer_hole 1467000 public, tr046_washer_hole 1467001 public |
| perception | step_limit:push_loop | 4 | 78.5 | 233 | +0.95 | tr030_nut_pocket 1307000 public, tr066_bolt_through 1667001 eval, tr120_sort_mixed 2207001 eval |
| controller | truth:placed_out_of_tolerance | 2 | 97.4 | 165 | +0.67 | tr019_bolt_bore 1197001 eval, tr138_variants 2387000 eval |
| planner | decoy_picked+n_goals 3 vs 2 | 1 | 89.0 | 89 | +0.36 | tr073_bolt_through 1737001 public |
| controller | truth:grasp_miss | 1 | 76.7 | 77 | +0.31 | tr123_sort_mixed 2237001 public |
| perception | pose_error | 4 | 27.4 | 61 | +0.25 | tr027_nut_pocket 1277001 eval, tr041_nut_pocket 1417000 public, tr042_nut_pocket 1427000 eval |
| planner | wrong_seat | 2 | 94.1 | 55 | +0.22 | tr018_bolt_bore 1187000 public, tr110_part_tray 2107001 public |

## Per-factor table (camera path vs truth, mean points per rep; n = camera reps)

**band**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-planner pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| bit_harder | 192 | 32/192 | 16.4 [12.1, 20.9] | 87/192 | 41.2 | 41.4 | 24.8 |
| easier | 56 | 24/56 | 41.4 [29.6, 53.6] | 31/56 | 57.1 | 56.9 | 15.7 |
| public_level | 42 | 18/42 | 40.2 [27.7, 54.7] | 29/42 | 67.2 | 67.0 | 27.0 |
| extreme | 15 | 4/15 | 25.6 [6.4, 47.4] | 10/15 | 66.7 | 61.2 | 41.0 |

**family**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-planner pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| bolt_bore | 42 | 26/42 | 56.0 [42.7, 68.9] | 40/42 | 91.5 | 89.5 | 35.5 |
| nut_pocket | 41 | 10/41 | 23.1 [12.5, 35.0] | 25/41 | 60.3 | 60.3 | 37.2 |
| bolt_through | 39 | 1/39 | 3.5 [1.0, 8.1] | 14/39 | 29.4 | 29.3 | 25.9 |
| sort_mixed | 34 | 4/34 | 12.5 [5.0, 21.3] | 13/34 | 34.6 | 36.5 | 22.2 |
| washer_on_bolt | 33 | 4/33 | 10.6 [2.9, 20.8] | 10/33 | 27.1 | 26.2 | 16.5 |
| public_like | 28 | 5/28 | 17.8 [8.0, 29.0] | 14/28 | 44.5 | 44.2 | 26.7 |
| washer_hole | 26 | 2/26 | 8.5 [1.7, 18.2] | 10/26 | 36.6 | 36.6 | 28.2 |
| bolt_stand_tray | 25 | 13/25 | 54.1 [34.3, 73.6] | 13/25 | 55.9 | 55.9 | 1.9 |
| part_tray | 20 | 7/20 | 36.5 [15.7, 57.5] | 5/20 | 27.5 | 27.4 | -9.0 |
| variants | 17 | 6/17 | 31.0 [11.6, 50.7] | 13/17 | 73.3 | 73.3 | 42.3 |

**n_goals**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-planner pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| 1 | 172 | 65/172 | 35.5 [29.3, 42.2] | 109/172 | 62.1 | 61.5 | 26.6 |
| 2 | 117 | 11/117 | 10.6 [6.7, 15.0] | 45/117 | 34.1 | 34.3 | 23.5 |
| 3 | 16 | 2/16 | 11.7 [1.4, 25.1] | 3/16 | 16.1 | 16.5 | 4.5 |

**stack**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-planner pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| none | 233 | 73/233 | 30.3 [25.0, 35.5] | 133/233 | 55.3 | 55.2 | 25.0 |
| bolt_through | 39 | 1/39 | 3.5 [1.0, 8.1] | 14/39 | 29.4 | 29.3 | 25.9 |
| washer_on_bolt | 33 | 4/33 | 10.6 [2.9, 20.8] | 10/33 | 27.1 | 26.2 | 16.5 |

**ordered**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-planner pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| unordered | 268 | 74/268 | 26.6 [21.9, 31.3] | 139/268 | 50.1 | 49.8 | 23.5 |
| ordered | 37 | 4/37 | 11.0 [4.2, 20.1] | 18/37 | 40.5 | 40.6 | 29.5 |

**decoy**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-planner pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| none | 190 | 39/190 | 20.1 [15.3, 25.4] | 83/190 | 41.6 | 41.4 | 21.5 |
| same_shape | 96 | 35/96 | 34.7 [25.6, 43.1] | 67/96 | 66.1 | 65.9 | 31.4 |
| other_shape | 12 | 3/12 | 25.0 [2.1, 48.7] | 3/12 | 23.8 | 23.8 | -1.2 |
| same_size | 7 | 1/7 | 13.0 [0.0, 38.9] | 4/7 | 55.2 | 55.2 | 42.2 |

**ref**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-planner pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| shape | 192 | 42/192 | 21.2 [16.2, 26.3] | 83/192 | 41.2 | 41.0 | 20.0 |
| size | 106 | 35/106 | 31.8 [23.5, 39.7] | 70/106 | 62.5 | 62.3 | 30.7 |
| material->plain | 7 | 1/7 | 13.0 [0.0, 38.9] | 4/7 | 55.2 | 55.2 | 42.2 |

**goal_poses**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-planner pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| lying | 99 | 25/99 | 24.6 [17.0, 32.8] | 46/99 | 44.9 | 44.9 | 20.3 |
| lying+standing | 68 | 13/68 | 18.6 [10.6, 28.2] | 26/68 | 36.1 | 35.7 | 17.4 |
| leaning+lying | 34 | 16/34 | 43.5 [29.3, 57.9] | 23/34 | 65.0 | 64.7 | 21.5 |
| lying+on_edge | 27 | 6/27 | 22.6 [9.3, 36.7] | 16/27 | 57.9 | 57.7 | 35.3 |
| leaning+lying+standing | 27 | 9/27 | 29.8 [14.4, 46.0] | 21/27 | 73.1 | 70.1 | 43.3 |
| leaning+lying+on_edge | 16 | 1/16 | 9.6 [3.6, 20.0] | 6/16 | 33.1 | 33.1 | 23.5 |
| lying+on_edge+standing | 12 | 2/12 | 15.4 [1.4, 35.1] | 4/12 | 32.2 | 38.1 | 16.7 |
| leaning+lying+on_edge+standing | 10 | 1/10 | 15.2 [4.7, 33.5] | 4/10 | 36.0 | 35.2 | 20.8 |
| leaning | 4 | 3/4 | 60.9 [19.8, 83.4] | 4/4 | 89.7 | 89.7 | 28.8 |
| standing | 3 | 2/3 | 63.3 [0.0, 99.6] | 3/3 | 94.5 | 94.5 | 31.2 |
| on_edge | 3 | 0/3 | 1.4 [0.0, 4.2] | 3/3 | 92.9 | 92.9 | 91.4 |
| leaning+on_edge | 2 | 0/2 | 7.5 [7.5, 7.5] | 1/2 | 41.5 | 41.5 | 34.0 |

**start_pose**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-planner pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| lying | 99 | 25/99 | 24.6 [17.0, 32.8] | 46/99 | 44.9 | 44.9 | 20.3 |
| standing | 71 | 15/71 | 20.5 [12.1, 29.6] | 29/71 | 38.6 | 38.1 | 18.0 |
| leaning | 38 | 19/38 | 45.3 [31.5, 58.9] | 27/38 | 67.6 | 67.3 | 22.3 |
| on_edge | 30 | 6/30 | 20.5 [8.1, 33.6] | 19/30 | 61.4 | 61.2 | 41.0 |
| leaning+standing | 27 | 9/27 | 29.8 [14.4, 46.0] | 21/27 | 73.1 | 70.1 | 43.3 |
| leaning+on_edge | 18 | 1/18 | 9.4 [4.1, 18.2] | 7/18 | 34.1 | 34.0 | 24.7 |
| on_edge+standing | 12 | 2/12 | 15.4 [1.4, 35.1] | 4/12 | 32.2 | 38.1 | 16.7 |
| leaning+on_edge+standing | 10 | 1/10 | 15.2 [4.7, 33.5] | 4/10 | 36.0 | 35.2 | 20.8 |

**clutter**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-planner pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| nut | 97 | 17/97 | 16.8 [10.3, 24.3] | 38/97 | 36.2 | 35.9 | 19.5 |
| washer | 86 | 22/86 | 25.1 [17.3, 33.6] | 52/86 | 58.5 | 58.3 | 33.4 |
| none | 81 | 12/81 | 15.1 [8.9, 21.9] | 31/81 | 35.4 | 36.3 | 20.2 |
| nut+washer | 41 | 27/41 | 61.5 [47.8, 75.0] | 36/41 | 85.6 | 83.6 | 24.1 |

**unused_seat**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-planner pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| yes | 176 | 31/176 | 16.8 [12.4, 21.4] | 94/176 | 48.7 | 48.1 | 31.8 |
| no | 129 | 47/129 | 35.5 [28.2, 43.1] | 63/129 | 49.3 | 49.6 | 13.8 |

**nearest_ref**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-planner pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| no | 213 | 47/213 | 21.4 [16.3, 26.2] | 93/213 | 41.6 | 41.0 | 20.2 |
| yes | 92 | 31/92 | 32.5 [24.1, 40.8] | 64/92 | 65.9 | 66.7 | 33.4 |

**goal_shapes**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-planner pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| bolt | 78 | 44/78 | 53.9 [43.3, 63.8] | 64/78 | 80.6 | 79.5 | 26.7 |
| washer | 51 | 5/51 | 8.9 [3.4, 16.6] | 16/51 | 29.1 | 28.9 | 20.2 |
| bolt+nut | 50 | 9/50 | 18.4 [10.6, 27.2] | 24/50 | 43.8 | 45.1 | 25.4 |
| nut | 49 | 13/49 | 25.3 [15.0, 36.8] | 29/49 | 58.9 | 58.9 | 33.7 |
| bolt+washer | 45 | 3/45 | 7.2 [1.8, 14.0] | 16/45 | 30.3 | 29.7 | 23.1 |
| bolt+nut+washer | 16 | 2/16 | 11.7 [1.4, 25.1] | 3/16 | 16.1 | 16.5 | 4.5 |
| nut+washer | 16 | 2/16 | 13.0 [1.8, 28.4] | 5/16 | 28.1 | 27.3 | 15.1 |

**scene profile**

| profile | n | camera success | camera pts [95% CI] | truth success | truth pts | gap |
|---|---|---|---|---|---|---|
| public | 229 | 61/229 | 25.6 [20.5, 30.8] | 115/229 | 47.6 | 22.0 |
| eval | 76 | 17/76 | 22.1 [13.9, 30.4] | 42/76 | 53.0 | 31.0 |

/act wall time per rep (camera path, Modal containers, NOT the judged GPU): median 3.3 s, p90 16.8 s, max 36.4 s; reps over 60 s: 0.

## Every classified rep

| task | seed | profile | class | subclass | camera pts | truth pts | planner pts | steps | weight |
|---|---|---|---|---|---|---|---|---|---|
| tr123_sort_mixed | 2237001 | public | controller | truth:grasp_miss | 8.058 | 7.573 | 7.573 | 1200 | 1.0 |
| tr019_bolt_bore | 1197001 | eval | controller | truth:placed_out_of_tolerance | 3.703 | 0.0 | 0.0 | 1200 | 1.0 |
| tr138_variants | 2387000 | eval | controller | truth:placed_out_of_tolerance | 3.22 | 1.552 | 1.552 | 1200 | 0.7 |
| tr000_bolt_bore | 1007001 | public | perception | decoy_picked | 0.0 | 94.296 | 94.296 | 1200 | 0.7 |
| tr003_bolt_bore | 1037000 | eval | perception | decoy_picked | 0.0 | 96.175 | 96.175 | 1200 | 1.0 |
| tr017_bolt_bore | 1177001 | public | perception | decoy_picked | 0.0 | 102.053 | 102.053 | 1200 | 1.0 |
| tr019_bolt_bore | 1197000 | public | perception | decoy_picked | 0.0 | 74.808 | 74.808 | 1200 | 1.0 |
| tr033_nut_pocket | 1337000 | eval | perception | decoy_picked | 0.0 | 2.402 | 2.402 | 1200 | 0.15 |
| tr036_nut_pocket | 1367000 | eval | perception | decoy_picked | 0.0 | 101.59 | 101.59 | 1200 | 1.0 |
| tr036_nut_pocket | 1367001 | eval | perception | decoy_picked | 0.0 | 101.819 | 101.819 | 1200 | 1.0 |
| tr043_nut_pocket | 1437000 | eval | perception | decoy_picked | 0.0 | 0.221 | 0.221 | 1200 | 0.7 |
| tr120_sort_mixed | 2207000 | public | perception | decoy_picked | 7.5 | 82.993 | 82.993 | 1200 | 1.0 |
| tr129_sort_mixed | 2297000 | public | perception | decoy_picked | 0.0 | 7.5 | 92.735 | 1200 | 1.0 |
| tr145_public_like | 2457000 | public | perception | decoy_picked | 0.0 | 82.525 | 82.525 | 1200 | 1.0 |
| tr029_nut_pocket | 1297000 | public | perception | plan_on_bad_detections | 7.5 | 88.184 | 88.184 | 1200 | 1.0 |
| tr032_nut_pocket | 1327001 | public | perception | plan_on_bad_detections | 0.0 | 0.118 | 0.118 | 1200 | 0.7 |
| tr037_nut_pocket | 1377001 | eval | perception | plan_on_bad_detections | 2.143 | 0.088 | 0.088 | 1200 | 1.0 |
| tr053_washer_hole | 1537001 | eval | perception | plan_on_bad_detections | 0.0 | 0.12 | 0.12 | 1200 | 1.0 |
| tr079_washer_on_bolt | 1797000 | public | perception | plan_on_bad_detections | 7.5 | 7.5 | 0.0 | 1200 | 1.0 |
| tr081_washer_on_bolt | 1817001 | public | perception | plan_on_bad_detections | 0.0 | 0.0 | 0.0 | 1200 | 1.0 |
| tr104_bolt_stand_tray | 2047000 | public | perception | plan_on_bad_detections | 0.0 | 0.0 | 0.0 | 1200 | 0.4 |
| tr108_part_tray | 2087001 | public | perception | plan_on_bad_detections | 7.5 | 0.0 | 0.0 | 1200 | 1.0 |
| tr131_sort_mixed | 2317001 | eval | perception | plan_on_bad_detections | 2.107 | 87.332 | 87.333 | 1200 | 1.0 |
| tr148_public_like | 2487000 | public | perception | plan_on_bad_detections | 7.5 | 75.541 | 75.541 | 1200 | 1.0 |
| tr148_public_like | 2487001 | eval | perception | plan_on_bad_detections | 7.5 | 7.5 | 7.5 | 1200 | 1.0 |
| tr150_public_like | 2507000 | eval | perception | plan_on_bad_detections | 7.5 | 75.475 | 75.475 | 1200 | 1.0 |
| tr155_public_like | 2557000 | eval | perception | plan_on_bad_detections | 7.5 | 7.635 | 7.635 | 1200 | 1.0 |
| tr027_nut_pocket | 1277001 | eval | perception | pose_error | 78.914 | 101.49 | 101.49 | 244 | 0.4 |
| tr041_nut_pocket | 1417000 | public | perception | pose_error | 78.09 | 102.21 | 102.21 | 252 | 0.4 |
| tr042_nut_pocket | 1427000 | eval | perception | pose_error | 73.178 | 102.45 | 102.45 | 250 | 1.0 |
| tr055_washer_hole | 1557000 | public | perception | pose_error | 71.063 | 104.714 | 104.714 | 153 | 0.4 |
| tr006_bolt_bore | 1067000 | public | perception | step_limit:grasp_miss | 0.0 | 80.817 | 80.817 | 1200 | 1.0 |
| tr021_bolt_bore | 1217001 | public | perception | step_limit:grasp_miss | 0.0 | 91.776 | 90.915 | 1200 | 1.0 |
| tr024_nut_pocket | 1247000 | public | perception | step_limit:grasp_miss | 0.0 | 97.63 | 97.63 | 1200 | 1.0 |
| tr025_nut_pocket | 1257000 | eval | perception | step_limit:grasp_miss | 4.242 | 96.574 | 96.574 | 1200 | 0.7 |
| tr026_nut_pocket | 1267001 | public | perception | step_limit:grasp_miss | 4.234 | 102.29 | 102.29 | 1200 | 1.0 |
| tr032_nut_pocket | 1327000 | public | perception | step_limit:grasp_miss | 0.0 | 91.677 | 91.677 | 1200 | 0.7 |
| tr034_nut_pocket | 1347000 | eval | perception | step_limit:grasp_miss | 0.0 | 87.342 | 87.342 | 1200 | 0.7 |
| tr034_nut_pocket | 1347001 | public | perception | step_limit:grasp_miss | 4.25 | 96.361 | 96.361 | 1200 | 0.7 |
| tr086_washer_on_bolt | 1867000 | public | perception | step_limit:grasp_miss | 0.0 | 81.8 | 81.8 | 1200 | 1.0 |
| tr090_washer_on_bolt | 1907001 | public | perception | step_limit:grasp_miss | 3.894 | 86.179 | 86.17 | 1200 | 1.0 |
| tr092_washer_on_bolt | 1927001 | public | perception | step_limit:grasp_miss | 0.0 | 94.234 | 94.234 | 1200 | 1.0 |
| tr124_sort_mixed | 2247002 | public | perception | step_limit:grasp_miss | 11.414 | 81.982 | 81.982 | 1200 | 1.0 |
| tr149_public_like | 2497000 | public | perception | step_limit:grasp_miss | 7.5 | 82.028 | 82.737 | 1200 | 1.0 |
| tr159_public_like | 2597000 | public | perception | step_limit:grasp_miss | 9.624 | 80.581 | 80.581 | 1200 | 1.0 |
| tr022_nut_pocket | 1227000 | public | perception | step_limit:insert_place_fail | 7.5 | 86.26 | 86.36 | 1200 | 1.0 |
| tr045_washer_hole | 1457000 | public | perception | step_limit:insert_place_fail | 9.608 | 83.985 | 83.985 | 1200 | 1.0 |
| tr045_washer_hole | 1457001 | eval | perception | step_limit:insert_place_fail | 9.598 | 78.105 | 78.105 | 1200 | 1.0 |
| tr092_washer_on_bolt | 1927000 | public | perception | step_limit:insert_place_fail | 0.0 | 91.54 | 91.54 | 1200 | 1.0 |
| tr119_sort_mixed | 2197001 | public | perception | step_limit:insert_place_fail | 9.138 | 84.772 | 84.772 | 1200 | 1.0 |
| tr124_sort_mixed | 2247003 | public | perception | step_limit:insert_place_fail | 11.415 | 86.574 | 86.574 | 1200 | 1.0 |
| tr030_nut_pocket | 1307000 | public | perception | step_limit:push_loop | 0.014 | 94.871 | 94.871 | 1200 | 0.15 |
| tr066_bolt_through | 1667001 | eval | perception | step_limit:push_loop | 2.105 | 73.579 | 73.579 | 1200 | 1.0 |
| tr120_sort_mixed | 2207001 | eval | perception | step_limit:push_loop | 7.5 | 74.103 | 74.103 | 1200 | 1.0 |
| tr153_public_like | 2537000 | eval | perception | step_limit:push_loop | 7.564 | 88.646 | 88.646 | 1200 | 1.0 |
| tr021_bolt_bore | 1217000 | public | perception | step_limit:slow_step_limit | 3.379 | 92.637 | 92.637 | 1200 | 1.0 |
| tr046_washer_hole | 1467000 | public | perception | step_limit:slow_step_limit | 4.211 | 78.603 | 78.603 | 1200 | 0.4 |
| tr046_washer_hole | 1467001 | public | perception | step_limit:slow_step_limit | 4.211 | 104.342 | 104.342 | 1200 | 0.4 |
| tr049_washer_hole | 1497000 | public | perception | step_limit:slow_step_limit | 4.206 | 104.714 | 104.714 | 1200 | 1.0 |
| tr049_washer_hole | 1497001 | public | perception | step_limit:slow_step_limit | 4.203 | 84.822 | 84.822 | 1200 | 1.0 |
| tr052_washer_hole | 1527000 | eval | perception | step_limit:slow_step_limit | 4.202 | 103.221 | 103.221 | 1200 | 0.4 |
| tr055_washer_hole | 1557001 | public | perception | step_limit:slow_step_limit | 4.201 | 104.434 | 104.434 | 1200 | 0.4 |
| tr031_nut_pocket | 1317000 | eval | perception | wrong_size_id | 1.734 | 96.177 | 96.177 | 1200 | 0.4 |
| tr040_nut_pocket | 1407000 | public | perception | wrong_size_id | 1.279 | 7.636 | 7.636 | 1200 | 1.0 |
| tr040_nut_pocket | 1407001 | eval | perception | wrong_size_id | 7.5 | 86.119 | 86.119 | 1200 | 1.0 |
| tr121_sort_mixed | 2217000 | public | perception | wrong_size_id | 7.5 | 74.256 | 74.256 | 1200 | 1.0 |
| tr151_public_like | 2517000 | eval | perception | wrong_size_id | 9.004 | 83.599 | 83.599 | 1200 | 1.0 |
| tr151_public_like | 2517001 | public | perception | wrong_size_id | 9.02 | 8.363 | 8.363 | 1200 | 1.0 |
| tr073_bolt_through | 1737001 | public | planner | decoy_picked+n_goals 3 vs 2 | 0.0 | 88.966 | 88.966 | 1200 | 1.0 |
| tr018_bolt_bore | 1187000 | public | planner | wrong_seat | 0.0 | 81.796 | 0.0 | 1200 | 0.15 |
| tr110_part_tray | 2107001 | public | planner | wrong_seat | 0.14 | 0.0 | 0.0 | 1200 | 0.4 |
| tr007_bolt_bore | 1077000 | public | protective_stop | plane (camera only) | 0.0 | 100.85 | 100.85 | 102 | 0.7 |
| tr017_bolt_bore | 1177000 | eval | protective_stop | plane (camera only) | 0.0 | 79.371 | 79.371 | 194 | 1.0 |
| tr070_bolt_through | 1707000 | public | protective_stop | plane (camera only) | 2.107 | 91.839 | 91.839 | 912 | 1.0 |
| tr101_bolt_stand_tray | 2017001 | public | protective_stop | plane (camera only) | 0.0 | 103.713 | 103.713 | 23 | 0.4 |
| tr102_bolt_stand_tray | 2027000 | eval | protective_stop | plane (camera only) | 0.0 | 106.52 | 106.52 | 21 | 0.15 |
| tr103_bolt_stand_tray | 2037000 | eval | protective_stop | plane (camera only) | 0.0 | 105.791 | 105.791 | 88 | 1.0 |
| tr136_variants | 2367000 | eval | protective_stop | plane (camera only) | 4.286 | 102.859 | 102.859 | 193 | 0.15 |
| tr137_variants | 2377000 | public | protective_stop | plane (camera only) | 2.328 | 101.346 | 101.346 | 102 | 0.7 |
| tr138_variants | 2387001 | eval | protective_stop | plane (camera only) | 0.0 | 90.669 | 90.669 | 102 | 0.7 |
| tr142_variants | 2427000 | public | protective_stop | plane (camera only) | 2.161 | 101.897 | 101.897 | 113 | 0.4 |
| tr150_public_like | 2507001 | eval | protective_stop | plane (camera only) | 7.5 | 83.436 | 83.436 | 184 | 1.0 |
| tr157_public_like | 2577000 | public | protective_stop | plane (camera only) | 0.0 | 78.152 | 78.152 | 301 | 1.0 |
| tr010_bolt_bore | 1107001 | public | protective_stop | plane (truth run too) | 4.286 | 2.685 | 2.685 | 196 | 1.0 |
| tr029_nut_pocket | 1297001 | public | protective_stop | plane (truth run too) | 1.445 | 0.0 | 0.0 | 189 | 1.0 |
| tr072_bolt_through | 1727001 | public | protective_stop | plane (truth run too) | 7.5 | 7.5 | 7.5 | 329 | 1.0 |
| tr095_bolt_stand_tray | 1957001 | public | protective_stop | plane (truth run too) | 1.879 | 1.826 | 1.826 | 84 | 0.4 |
| tr096_bolt_stand_tray | 1967001 | public | protective_stop | plane (truth run too) | 4.286 | 3.498 | 3.498 | 199 | 0.4 |
| tr099_bolt_stand_tray | 1997000 | public | protective_stop | plane (truth run too) | 3.032 | 3.438 | 3.438 | 131 | 0.7 |
| tr104_bolt_stand_tray | 2047001 | public | protective_stop | plane (truth run too) | 1.721 | 1.528 | 1.528 | 81 | 0.4 |
| tr105_bolt_stand_tray | 2057000 | public | protective_stop | plane (truth run too) | 2.587 | 2.554 | 2.554 | 93 | 0.4 |
| tr109_part_tray | 2097001 | public | protective_stop | plane (truth run too) | 0.0 | 0.0 | 0.0 | 59 | 0.4 |
| tr110_part_tray | 2107000 | eval | protective_stop | plane (truth run too) | 0.0 | 7.5 | 0.0 | 189 | 0.4 |
| tr113_part_tray | 2137000 | public | protective_stop | plane (truth run too) | 0.0 | 0.0 | 6.003 | 130 | 1.0 |
| tr113_part_tray | 2137003 | eval | protective_stop | plane (truth run too) | 0.0 | 0.0 | 0.0 | 184 | 1.0 |
| tr123_sort_mixed | 2237000 | public | protective_stop | plane (truth run too) | 7.5 | 7.5 | 7.5 | 186 | 1.0 |
| tr145_public_like | 2457001 | public | protective_stop | plane (truth run too) | 0.0 | 0.099 | 0.099 | 193 | 1.0 |
| tr158_public_like | 2587001 | eval | protective_stop | plane (truth run too) | 0.0 | 1.267 | 1.267 | 205 | 1.0 |
| tr004_bolt_bore | 1047000 | public | protective_stop | speed (camera only) | 0.0 | 101.222 | 101.222 | 538 | 0.4 |
| tr004_bolt_bore | 1047001 | public | protective_stop | speed (camera only) | 0.0 | 99.874 | 99.874 | 550 | 0.4 |
| tr010_bolt_bore | 1107000 | public | protective_stop | speed (camera only) | 0.0 | 73.106 | 73.106 | 228 | 1.0 |
| tr012_bolt_bore | 1127001 | public | protective_stop | speed (camera only) | 0.0 | 82.613 | 82.613 | 179 | 0.7 |
| tr027_nut_pocket | 1277000 | public | protective_stop | speed (camera only) | 3.104 | 101.797 | 101.797 | 136 | 0.4 |
| tr038_nut_pocket | 1387000 | eval | protective_stop | speed (camera only) | 0.0 | 96.047 | 96.047 | 157 | 0.15 |
| tr058_bolt_through | 1587000 | eval | protective_stop | speed (camera only) | 0.248 | 75.353 | 75.353 | 110 | 1.0 |
| tr060_bolt_through | 1607001 | public | protective_stop | speed (camera only) | 7.5 | 83.42 | 74.812 | 365 | 1.0 |
| tr066_bolt_through | 1667000 | public | protective_stop | speed (camera only) | 2.103 | 71.854 | 71.854 | 617 | 1.0 |
| tr067_bolt_through | 1677000 | eval | protective_stop | speed (camera only) | 7.5 | 74.904 | 74.904 | 485 | 1.0 |
| tr067_bolt_through | 1677001 | public | protective_stop | speed (camera only) | 2.103 | 74.468 | 74.468 | 378 | 1.0 |
| tr070_bolt_through | 1707001 | public | protective_stop | speed (camera only) | 7.5 | 73.025 | 78.01 | 847 | 1.0 |
| tr073_bolt_through | 1737000 | public | protective_stop | speed (camera only) | 0.0 | 83.494 | 83.494 | 327 | 1.0 |
| tr074_bolt_through | 1747000 | public | protective_stop | speed (camera only) | 2.105 | 79.653 | 79.653 | 483 | 1.0 |
| tr074_bolt_through | 1747001 | public | protective_stop | speed (camera only) | 2.097 | 75.228 | 75.228 | 471 | 1.0 |
| tr075_bolt_through | 1757000 | public | protective_stop | speed (camera only) | 2.104 | 89.004 | 89.004 | 233 | 1.0 |
| tr075_bolt_through | 1757001 | public | protective_stop | speed (camera only) | 2.099 | 81.103 | 81.103 | 240 | 1.0 |
| tr082_washer_on_bolt | 1827001 | eval | protective_stop | speed (camera only) | 0.081 | 82.408 | 82.408 | 132 | 1.0 |
| tr088_washer_on_bolt | 1887000 | public | protective_stop | speed (camera only) | 1.403 | 93.382 | 93.382 | 220 | 1.0 |
| tr125_sort_mixed | 2257001 | public | protective_stop | speed (camera only) | 8.658 | 90.995 | 90.995 | 329 | 0.7 |
| tr127_sort_mixed | 2277000 | public | protective_stop | speed (camera only) | 0.0 | 73.502 | 73.502 | 233 | 1.0 |
| tr129_sort_mixed | 2297001 | public | protective_stop | speed (camera only) | 0.0 | 88.159 | 88.646 | 138 | 1.0 |
| tr135_variants | 2357001 | eval | protective_stop | speed (camera only) | 2.865 | 101.974 | 101.974 | 142 | 0.7 |
| tr137_variants | 2377001 | public | protective_stop | speed (camera only) | 0.0 | 76.177 | 76.177 | 496 | 0.7 |
| tr141_variants | 2417000 | public | protective_stop | speed (camera only) | 0.028 | 94.388 | 94.388 | 716 | 0.15 |
| tr144_variants | 2447001 | public | protective_stop | speed (camera only) | 0.0 | 77.189 | 77.189 | 233 | 0.7 |
| tr152_public_like | 2527001 | public | protective_stop | speed (camera only) | 0.0 | 77.63 | 77.63 | 238 | 1.0 |
| tr022_nut_pocket | 1227001 | public | protective_stop | speed (truth run too) | 2.336 | 7.771 | 7.771 | 556 | 1.0 |
| tr023_nut_pocket | 1237000 | public | protective_stop | speed (truth run too) | 0.467 | 0.551 | 0.551 | 131 | 0.7 |
| tr023_nut_pocket | 1237001 | public | protective_stop | speed (truth run too) | 0.412 | 0.523 | 0.523 | 131 | 0.7 |
| tr026_nut_pocket | 1267000 | public | protective_stop | speed (truth run too) | 0.109 | 0.124 | 0.124 | 134 | 1.0 |
| tr028_nut_pocket | 1287000 | public | protective_stop | speed (truth run too) | 8.927 | 0.105 | 0.105 | 350 | 1.0 |
| tr028_nut_pocket | 1287001 | public | protective_stop | speed (truth run too) | 0.318 | 8.329 | 8.329 | 217 | 1.0 |
| tr035_nut_pocket | 1357000 | eval | protective_stop | speed (truth run too) | 0.101 | 0.401 | 0.401 | 133 | 1.0 |
| tr035_nut_pocket | 1357001 | public | protective_stop | speed (truth run too) | 0.107 | 0.438 | 0.438 | 152 | 1.0 |
| tr037_nut_pocket | 1377000 | public | protective_stop | speed (truth run too) | 0.909 | 0.082 | 0.082 | 135 | 1.0 |
| tr039_nut_pocket | 1397001 | eval | protective_stop | speed (truth run too) | 0.265 | 0.312 | 0.312 | 131 | 0.4 |
| tr044_washer_hole | 1447001 | public | protective_stop | speed (truth run too) | 0.253 | 0.292 | 0.292 | 106 | 1.0 |
| tr047_washer_hole | 1477000 | public | protective_stop | speed (truth run too) | 0.143 | 0.165 | 0.165 | 110 | 0.4 |
| tr047_washer_hole | 1477001 | public | protective_stop | speed (truth run too) | 0.142 | 0.173 | 0.173 | 110 | 0.4 |
| tr048_washer_hole | 1487000 | eval | protective_stop | speed (truth run too) | 0.144 | 0.169 | 0.169 | 113 | 0.4 |
| tr048_washer_hole | 1487001 | eval | protective_stop | speed (truth run too) | 0.105 | 0.134 | 0.134 | 112 | 0.4 |
| tr050_washer_hole | 1507000 | public | protective_stop | speed (truth run too) | 0.131 | 0.157 | 0.157 | 111 | 1.0 |
| tr050_washer_hole | 1507001 | public | protective_stop | speed (truth run too) | 0.155 | 0.17 | 0.17 | 113 | 1.0 |
| tr051_washer_hole | 1517000 | public | protective_stop | speed (truth run too) | 0.132 | 0.181 | 0.181 | 110 | 0.4 |
| tr051_washer_hole | 1517001 | public | protective_stop | speed (truth run too) | 0.16 | 0.211 | 0.211 | 113 | 0.4 |
| tr052_washer_hole | 1527001 | public | protective_stop | speed (truth run too) | 0.239 | 0.268 | 0.268 | 107 | 0.4 |
| tr053_washer_hole | 1537000 | public | protective_stop | speed (truth run too) | 0.131 | 0.139 | 0.139 | 114 | 1.0 |
| tr054_washer_hole | 1547000 | public | protective_stop | speed (truth run too) | 2.277 | 7.668 | 7.668 | 301 | 1.0 |
| tr054_washer_hole | 1547001 | public | protective_stop | speed (truth run too) | 2.284 | 7.706 | 7.706 | 298 | 1.0 |
| tr056_washer_hole | 1567000 | public | protective_stop | speed (truth run too) | 0.175 | 0.232 | 0.232 | 107 | 0.4 |
| tr056_washer_hole | 1567001 | eval | protective_stop | speed (truth run too) | 0.169 | 0.219 | 0.219 | 108 | 0.4 |
| tr057_bolt_through | 1577000 | public | protective_stop | speed (truth run too) | 0.09 | 0.101 | 0.101 | 110 | 1.0 |
| tr057_bolt_through | 1577001 | public | protective_stop | speed (truth run too) | 0.073 | 0.093 | 0.093 | 110 | 1.0 |
| tr059_bolt_through | 1597000 | public | protective_stop | speed (truth run too) | 0.08 | 0.089 | 0.089 | 110 | 1.0 |
| tr059_bolt_through | 1597001 | public | protective_stop | speed (truth run too) | 0.058 | 0.07 | 0.07 | 112 | 1.0 |
| tr060_bolt_through | 1607000 | public | protective_stop | speed (truth run too) | 2.098 | 7.5 | 7.5 | 239 | 1.0 |
| tr061_bolt_through | 1617000 | public | protective_stop | speed (truth run too) | 0.054 | 0.066 | 0.066 | 109 | 1.0 |
| tr061_bolt_through | 1617001 | eval | protective_stop | speed (truth run too) | 0.065 | 0.072 | 0.072 | 109 | 1.0 |
| tr061_bolt_through | 1617002 | public | protective_stop | speed (truth run too) | 0.054 | 0.069 | 0.069 | 110 | 1.0 |
| tr061_bolt_through | 1617003 | eval | protective_stop | speed (truth run too) | 0.057 | 0.07 | 0.07 | 109 | 1.0 |
| tr062_bolt_through | 1627000 | public | protective_stop | speed (truth run too) | 0.07 | 0.088 | 0.088 | 110 | 1.0 |
| tr062_bolt_through | 1627001 | eval | protective_stop | speed (truth run too) | 0.06 | 0.078 | 0.078 | 111 | 1.0 |
| tr063_bolt_through | 1637000 | public | protective_stop | speed (truth run too) | 0.073 | 0.092 | 0.092 | 110 | 1.0 |
| tr063_bolt_through | 1637001 | public | protective_stop | speed (truth run too) | 0.08 | 0.091 | 0.091 | 110 | 1.0 |
| tr064_bolt_through | 1647000 | public | protective_stop | speed (truth run too) | 0.084 | 0.087 | 0.087 | 111 | 1.0 |
| tr064_bolt_through | 1647001 | eval | protective_stop | speed (truth run too) | 0.065 | 0.083 | 0.083 | 112 | 1.0 |
| tr065_bolt_through | 1657000 | public | protective_stop | speed (truth run too) | 0.076 | 0.088 | 0.088 | 110 | 1.0 |
| tr065_bolt_through | 1657001 | public | protective_stop | speed (truth run too) | 0.093 | 0.121 | 0.121 | 109 | 1.0 |
| tr068_bolt_through | 1687000 | public | protective_stop | speed (truth run too) | 0.079 | 0.099 | 0.099 | 110 | 1.0 |
| tr068_bolt_through | 1687001 | public | protective_stop | speed (truth run too) | 0.075 | 0.097 | 0.097 | 110 | 1.0 |
| tr069_bolt_through | 1697000 | public | protective_stop | speed (truth run too) | 0.059 | 0.077 | 0.077 | 111 | 0.15 |
| tr071_bolt_through | 1717000 | eval | protective_stop | speed (truth run too) | 0.104 | 0.116 | 0.116 | 108 | 1.0 |
| tr071_bolt_through | 1717001 | public | protective_stop | speed (truth run too) | 0.099 | 0.132 | 0.132 | 107 | 1.0 |
| tr072_bolt_through | 1727000 | public | protective_stop | speed (truth run too) | 7.5 | 9.643 | 9.643 | 612 | 1.0 |
| tr077_washer_on_bolt | 1777000 | eval | protective_stop | speed (truth run too) | 0.086 | 0.11 | 0.11 | 132 | 1.0 |
| tr077_washer_on_bolt | 1777001 | eval | protective_stop | speed (truth run too) | 0.087 | 0.116 | 0.116 | 131 | 1.0 |
| tr078_washer_on_bolt | 1787000 | public | protective_stop | speed (truth run too) | 0.0 | 0.0 | 0.0 | 111 | 1.0 |
| tr078_washer_on_bolt | 1787001 | public | protective_stop | speed (truth run too) | 0.0 | 0.0 | 0.0 | 109 | 1.0 |
| tr079_washer_on_bolt | 1797001 | public | protective_stop | speed (truth run too) | 0.0 | 7.5 | 0.0 | 110 | 1.0 |
| tr080_washer_on_bolt | 1807000 | public | protective_stop | speed (truth run too) | 0.0 | 0.0 | 0.0 | 110 | 1.0 |
| tr080_washer_on_bolt | 1807001 | public | protective_stop | speed (truth run too) | 1.477 | 1.479 | 1.479 | 119 | 1.0 |
| tr081_washer_on_bolt | 1817000 | public | protective_stop | speed (truth run too) | 0.0 | 0.0 | 0.0 | 113 | 1.0 |
| tr083_washer_on_bolt | 1837000 | public | protective_stop | speed (truth run too) | 0.0 | 0.0 | 0.0 | 113 | 1.0 |
| tr083_washer_on_bolt | 1837001 | public | protective_stop | speed (truth run too) | 0.0 | 0.0 | 0.0 | 112 | 1.0 |
| tr084_washer_on_bolt | 1847000 | public | protective_stop | speed (truth run too) | 0.0 | 0.147 | 0.147 | 113 | 0.15 |
| tr085_washer_on_bolt | 1857000 | public | protective_stop | speed (truth run too) | 0.0 | 1.171 | 1.171 | 111 | 1.0 |
| tr085_washer_on_bolt | 1857001 | public | protective_stop | speed (truth run too) | 0.0 | 0.0 | 0.0 | 112 | 1.0 |
| tr086_washer_on_bolt | 1867001 | public | protective_stop | speed (truth run too) | 2.112 | 2.372 | 2.372 | 121 | 1.0 |
| tr087_washer_on_bolt | 1877000 | public | protective_stop | speed (truth run too) | 0.0 | 0.0 | 0.0 | 112 | 0.15 |
| tr088_washer_on_bolt | 1887001 | public | protective_stop | speed (truth run too) | 1.292 | 1.327 | 1.327 | 118 | 1.0 |
| tr089_washer_on_bolt | 1897000 | public | protective_stop | speed (truth run too) | 1.181 | 1.143 | 1.143 | 115 | 1.0 |
| tr089_washer_on_bolt | 1897001 | public | protective_stop | speed (truth run too) | 0.0 | 0.0 | 0.0 | 109 | 1.0 |
| tr091_washer_on_bolt | 1917000 | public | protective_stop | speed (truth run too) | 0.0 | 0.0 | 0.0 | 109 | 1.0 |
| tr091_washer_on_bolt | 1917001 | public | protective_stop | speed (truth run too) | 0.0 | 0.0 | 0.0 | 109 | 1.0 |
| tr094_washer_on_bolt | 1947000 | public | protective_stop | speed (truth run too) | 0.0 | 0.0 | 0.0 | 111 | 0.15 |
| tr097_bolt_stand_tray | 1977001 | public | protective_stop | speed (truth run too) | 3.094 | 4.286 | 4.286 | 107 | 0.4 |
| tr098_bolt_stand_tray | 1987000 | public | protective_stop | speed (truth run too) | 7.5 | 7.5 | 7.5 | 253 | 0.7 |
| tr098_bolt_stand_tray | 1987001 | public | protective_stop | speed (truth run too) | 7.5 | 7.5 | 7.5 | 207 | 0.7 |
| tr111_part_tray | 2117001 | public | protective_stop | speed (truth run too) | 0.0 | 0.0 | 0.0 | 61 | 0.7 |
| tr112_part_tray | 2127000 | public | protective_stop | speed (truth run too) | 0.0 | 0.0 | 0.0 | 65 | 1.0 |
| tr112_part_tray | 2127001 | eval | protective_stop | speed (truth run too) | 0.0 | 0.0 | 0.0 | 72 | 1.0 |
| tr113_part_tray | 2137001 | public | protective_stop | speed (truth run too) | 0.044 | 0.049 | 0.049 | 62 | 1.0 |
| tr113_part_tray | 2137002 | public | protective_stop | speed (truth run too) | 5.0 | 0.0 | 0.0 | 368 | 1.0 |
| tr116_part_tray | 2167000 | eval | protective_stop | speed (truth run too) | 0.0 | 0.0 | 0.0 | 66 | 0.4 |
| tr116_part_tray | 2167001 | public | protective_stop | speed (truth run too) | 0.0 | 0.0 | 0.0 | 66 | 0.4 |
| tr119_sort_mixed | 2197000 | eval | protective_stop | speed (truth run too) | 0.0 | 7.617 | 7.617 | 498 | 1.0 |
| tr121_sort_mixed | 2217001 | eval | protective_stop | speed (truth run too) | 0.524 | 7.5 | 7.5 | 322 | 1.0 |
| tr125_sort_mixed | 2257000 | public | protective_stop | speed (truth run too) | 1.157 | 8.669 | 1.173 | 81 | 0.7 |
| tr126_sort_mixed | 2267000 | public | protective_stop | speed (truth run too) | 0.0 | 7.5 | 0.0 | 65 | 1.0 |
| tr126_sort_mixed | 2267001 | public | protective_stop | speed (truth run too) | 0.0 | 7.5 | 0.0 | 65 | 1.0 |
| tr127_sort_mixed | 2277001 | eval | protective_stop | speed (truth run too) | 0.292 | 7.586 | 7.586 | 815 | 1.0 |
| tr128_sort_mixed | 2287000 | public | protective_stop | speed (truth run too) | 0.0 | 0.0 | 0.0 | 68 | 1.0 |
| tr128_sort_mixed | 2287001 | public | protective_stop | speed (truth run too) | 0.0 | 0.0 | 0.0 | 68 | 1.0 |
| tr130_sort_mixed | 2307000 | public | protective_stop | speed (truth run too) | 0.0 | 7.523 | 0.023 | 141 | 1.0 |
| tr130_sort_mixed | 2307001 | eval | protective_stop | speed (truth run too) | 7.5 | 7.5 | 7.5 | 376 | 1.0 |
| tr131_sort_mixed | 2317000 | public | protective_stop | speed (truth run too) | 1.655 | 1.659 | 1.659 | 123 | 1.0 |
| tr132_sort_mixed | 2327000 | public | protective_stop | speed (truth run too) | 0.139 | 0.15 | 0.15 | 111 | 1.0 |
| tr132_sort_mixed | 2327001 | public | protective_stop | speed (truth run too) | 5.06 | 5.06 | 5.06 | 319 | 1.0 |
| tr132_sort_mixed | 2327002 | public | protective_stop | speed (truth run too) | 0.051 | 0.058 | 0.058 | 111 | 1.0 |
| tr132_sort_mixed | 2327003 | public | protective_stop | speed (truth run too) | 0.035 | 0.048 | 0.048 | 112 | 1.0 |
| tr134_sort_mixed | 2347000 | eval | protective_stop | speed (truth run too) | 0.946 | 0.092 | 7.588 | 367 | 1.0 |
| tr134_sort_mixed | 2347001 | public | protective_stop | speed (truth run too) | 0.079 | 0.083 | 0.083 | 110 | 1.0 |
| tr135_variants | 2357000 | public | protective_stop | speed (truth run too) | 0.181 | 0.234 | 0.234 | 130 | 0.7 |
| tr143_variants | 2437000 | eval | protective_stop | speed (truth run too) | 0.273 | 0.301 | 0.301 | 129 | 0.4 |
| tr152_public_like | 2527000 | public | protective_stop | speed (truth run too) | 0.102 | 7.624 | 0.135 | 131 | 1.0 |
| tr153_public_like | 2537001 | public | protective_stop | speed (truth run too) | 0.0 | 7.749 | 7.749 | 234 | 1.0 |
| tr154_public_like | 2547000 | eval | protective_stop | speed (truth run too) | 0.0 | 7.709 | 7.709 | 64 | 1.0 |
| tr155_public_like | 2557001 | public | protective_stop | speed (truth run too) | 7.681 | 7.664 | 7.664 | 569 | 1.0 |
| tr156_public_like | 2567000 | eval | protective_stop | speed (truth run too) | 0.0 | 8.515 | 8.515 | 139 | 1.0 |
| tr157_public_like | 2577001 | public | protective_stop | speed (truth run too) | 8.32 | 8.35 | 8.35 | 770 | 1.0 |
| tr158_public_like | 2587000 | public | protective_stop | speed (truth run too) | 7.604 | 7.58 | 7.58 | 650 | 1.0 |
| tr159_public_like | 2597001 | public | protective_stop | speed (truth run too) | 7.606 | 7.593 | 7.593 | 526 | 1.0 |

