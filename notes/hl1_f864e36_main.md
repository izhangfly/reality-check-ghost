# Hidden-like camera-path eval: taxonomy (2026-11-28 16:00 UTC)

Pack `/home/deploy/team/wt-evalsuite/configs/fastener_tasks_hl1`: 156 tasks, 305 jobs, bands {'public_level': 21, 'extreme': 15, 'bit_harder': 92, 'easier': 28}, profiles {'eval': 76, 'public': 229}. Points are engine-v2 per rep. Weighted = likelihood-weighted mean (bands {'easier': 0.4, 'public_level': 0.7, 'bit_harder': 1.0, 'much_harder': 0.5, 'extreme': 0.15}).

## Headline

| path | n | success | mean points [95% CI] | weighted | exceptions |
|---|---|---|---|---|---|
| truth (engine goals, true state) | 305 | 300/305 (98%) | 89.3 [87.5, 90.9] | 87.4 | 0 |
| truth-pplan (true state, judged planner adapter) | 305 | 294/305 (96%) | 87.8 [85.5, 89.8] | 86.2 | 0 |
| perception (camera path, judged-like) | 305 | 141/305 (46%) | 43.0 [38.5, 47.7] | 39.5 | 0 |
| perception, profile public | 229 | 111/229 (48%) | 44.9 [39.5, 50.4] | 41.3 | 0 |
| truth, profile public | 229 | 225/229 (98%) | 88.9 [86.9, 90.7] | 86.9 | 0 |
| perception, profile eval | 76 | 30/76 (39%) | 37.5 [27.9, 47.6] | 34.3 | 0 |
| truth, profile eval | 76 | 75/76 (99%) | 90.5 [86.7, 93.6] | 88.6 | 0 |

End reasons per path:

- truth: {'?': 305}
- truth-pplan: {'success': 294, 'step_limit': 11}
- perception: {'success': 141, 'step_limit': 164}

## Failure taxonomy (perception path; failed, low-scoring (< 0.8 x truth points), crashed or over the 60 s /act budget)

179 of 305 camera-path reps classified. Points lost = paired truth-run points minus camera points (truth success), else the family's median truth-success points minus camera points. Weighted lost = sum of lost x likelihood weight; per-rep share = weighted lost / sum of all weights (= points the weighted mean would gain if the class were fixed).

| class | reps | share of reps | mean pts lost | total lost | weighted lost | gain on weighted mean |
|---|---|---|---|---|---|---|
| perception | 168 | 55.1% | 77.7 | 13049 | 11095 | +45.09 |
| planner | 8 | 2.6% | 83.2 | 665 | 424 | +1.72 |
| controller | 2 | 0.7% | 84.5 | 169 | 140 | +0.57 |
| crash | 1 | 0.3% | 70.7 | 71 | 71 | +0.29 |

### Subclasses

| class | subclass | reps | mean pts lost | weighted lost | gain on weighted mean | example reps (task seed profile) |
|---|---|---|---|---|---|---|
| perception | near_miss_seat_offset | 37 | 85.5 | 2401 | +9.76 | tr022_nut_pocket 1227001 public, tr023_nut_pocket 1237001 public, tr025_nut_pocket 1257000 eval |
| perception | pose_ok | 28 | 78.4 | 1944 | +7.90 | tr010_bolt_bore 1107000 public, tr021_bolt_bore 1217000 public, tr030_nut_pocket 1307000 public |
| perception | pose_error_8_50mm | 28 | 75.7 | 1741 | +7.08 | tr004_bolt_bore 1047000 public, tr004_bolt_bore 1047001 public, tr007_bolt_bore 1077000 public |
| perception | decoy_picked | 19 | 90.6 | 1499 | +6.09 | tr000_bolt_bore 1007001 public, tr003_bolt_bore 1037000 eval, tr017_bolt_bore 1177000 eval |
| perception | plan_on_bad_detections | 13 | 84.9 | 1011 | +4.11 | tr029_nut_pocket 1297000 public, tr032_nut_pocket 1327001 public, tr037_nut_pocket 1377001 eval |
| perception | wrong_size_id | 13 | 80.2 | 956 | +3.89 | tr029_nut_pocket 1297001 public, tr031_nut_pocket 1317000 eval, tr037_nut_pocket 1377000 public |
| perception | goal_part_not_detected | 6 | 70.4 | 408 | +1.66 | tr058_bolt_through 1587000 eval, tr071_bolt_through 1717001 public, tr081_washer_on_bolt 1817000 public |
| perception | target_kit_absent | 6 | 66.5 | 399 | +1.62 | tr019_bolt_bore 1197001 eval, tr026_nut_pocket 1267000 public, tr086_washer_on_bolt 1867000 public |
| perception | phantom_or_wrong_instance | 4 | 77.8 | 286 | +1.16 | tr006_bolt_bore 1067000 public, tr012_bolt_bore 1127001 public, tr059_bolt_through 1597000 public |
| perception | kit_confusion | 4 | 67.0 | 268 | +1.09 | tr024_nut_pocket 1247000 public, tr035_nut_pocket 1357000 eval, tr079_washer_on_bolt 1797001 public |
| planner | wrong_seat | 5 | 85.3 | 249 | +1.01 | tr018_bolt_bore 1187000 public, tr110_part_tray 2107000 eval, tr110_part_tray 2107001 public |
| planner | decoy_picked+n_goals 3 vs 2 | 3 | 79.6 | 175 | +0.71 | tr063_bolt_through 1637000 public, tr069_bolt_through 1697000 public, tr073_bolt_through 1737001 public |
| controller | truth:insert_place_fail | 2 | 84.5 | 140 | +0.57 | tr072_bolt_through 1727001 public, tr138_variants 2387000 eval |
| perception | low_quality | 8 | 24.1 | 98 | +0.40 | tr023_nut_pocket 1237000 public, tr027_nut_pocket 1277000 public, tr027_nut_pocket 1277001 eval |
| perception | bolt_axis_error | 2 | 55.3 | 83 | +0.34 | tr102_bolt_stand_tray 2027000 eval, tr129_sort_mixed 2297001 public |
| crash | policy_errors=1 | 1 | 70.7 | 71 | +0.29 | tr061_bolt_through 1617002 public |

## Per-factor table (camera path vs truth, mean points per rep; n = camera reps)

**band**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| bit_harder | 192 | 69/192 | 33.5 [28.3, 39.3] | 189/192 | 85.1 | 83.9 | 51.6 |
| easier | 56 | 38/56 | 64.7 [52.9, 75.5] | 56/56 | 99.7 | 96.7 | 34.9 |
| public_level | 42 | 28/42 | 60.0 [48.0, 72.0] | 40/42 | 92.3 | 92.5 | 32.3 |
| extreme | 15 | 6/15 | 36.6 [14.8, 59.6] | 15/15 | 96.3 | 90.9 | 59.7 |

**family**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| bolt_bore | 42 | 28/42 | 59.6 [46.6, 72.2] | 41/42 | 93.2 | 91.3 | 33.6 |
| nut_pocket | 41 | 17/41 | 36.6 [24.9, 49.6] | 41/41 | 96.6 | 96.6 | 60.0 |
| bolt_through | 39 | 7/39 | 17.0 [9.1, 26.4] | 37/39 | 75.1 | 76.2 | 58.1 |
| sort_mixed | 34 | 12/34 | 33.9 [22.0, 46.1] | 34/34 | 84.5 | 83.8 | 50.5 |
| washer_on_bolt | 33 | 16/33 | 42.9 [28.6, 57.2] | 33/33 | 86.3 | 86.8 | 43.4 |
| public_like | 28 | 9/28 | 29.1 [17.1, 42.0] | 28/28 | 82.4 | 82.4 | 53.3 |
| washer_hole | 26 | 3/26 | 13.2 [4.6, 23.4] | 26/26 | 93.0 | 93.0 | 79.8 |
| bolt_stand_tray | 25 | 22/25 | 86.9 [72.8, 98.1] | 24/25 | 98.1 | 98.4 | 11.3 |
| part_tray | 20 | 15/20 | 77.6 [57.9, 95.1] | 20/20 | 99.7 | 78.6 | 22.1 |
| variants | 17 | 12/17 | 59.5 [40.0, 76.3] | 16/17 | 90.5 | 90.6 | 31.1 |

**n_goals**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| 1 | 172 | 104/172 | 55.6 [49.2, 62.0] | 170/172 | 95.4 | 94.9 | 39.8 |
| 2 | 117 | 31/117 | 25.7 [19.7, 32.0] | 114/117 | 81.3 | 79.5 | 55.6 |
| 3 | 16 | 6/16 | 34.8 [17.3, 52.8] | 16/16 | 81.8 | 71.9 | 47.0 |

**stack**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| none | 233 | 118/233 | 47.4 [41.9, 52.7] | 230/233 | 92.1 | 89.9 | 44.7 |
| bolt_through | 39 | 7/39 | 17.0 [9.1, 26.4] | 37/39 | 75.1 | 76.2 | 58.1 |
| washer_on_bolt | 33 | 16/33 | 42.9 [28.6, 57.2] | 33/33 | 86.3 | 86.8 | 43.4 |

**ordered**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| unordered | 268 | 131/268 | 45.6 [40.2, 50.7] | 264/268 | 90.7 | 88.9 | 45.1 |
| ordered | 37 | 10/37 | 24.5 [14.6, 35.1] | 36/37 | 79.0 | 79.7 | 54.6 |

**decoy**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| none | 190 | 86/190 | 42.0 [35.8, 48.1] | 186/190 | 88.3 | 86.7 | 46.2 |
| same_shape | 96 | 48/96 | 46.6 [37.6, 55.4] | 95/96 | 90.0 | 89.2 | 43.4 |
| other_shape | 12 | 4/12 | 34.5 [11.7, 58.8] | 12/12 | 95.4 | 88.3 | 60.9 |
| same_size | 7 | 3/7 | 35.9 [11.2, 64.9] | 7/7 | 97.4 | 97.4 | 61.5 |

**ref**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| shape | 192 | 89/192 | 43.1 [37.2, 49.1] | 188/192 | 88.8 | 86.8 | 45.7 |
| size | 106 | 49/106 | 43.4 [35.5, 51.4] | 105/106 | 89.7 | 89.0 | 46.3 |
| material->plain | 7 | 3/7 | 35.9 [11.2, 64.9] | 7/7 | 97.4 | 97.4 | 61.5 |

**goal_poses**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| lying | 99 | 45/99 | 43.7 [34.9, 52.1] | 99/99 | 93.7 | 93.9 | 50.0 |
| lying+standing | 68 | 34/68 | 46.0 [36.5, 56.6] | 65/68 | 84.7 | 84.8 | 38.7 |
| leaning+lying | 34 | 20/34 | 53.7 [38.9, 68.1] | 33/34 | 89.8 | 84.5 | 36.0 |
| leaning+lying+standing | 27 | 13/27 | 42.1 [26.2, 57.7] | 26/27 | 86.5 | 83.8 | 44.4 |
| lying+on_edge | 27 | 11/27 | 37.4 [22.9, 52.0] | 27/27 | 94.0 | 94.0 | 56.5 |
| leaning+lying+on_edge | 16 | 4/16 | 26.1 [11.5, 41.4] | 16/16 | 83.4 | 72.9 | 57.3 |
| lying+on_edge+standing | 12 | 3/12 | 25.1 [6.9, 44.5] | 12/12 | 83.6 | 85.3 | 58.5 |
| leaning+lying+on_edge+standing | 10 | 5/10 | 45.5 [22.6, 68.5] | 10/10 | 85.7 | 77.3 | 40.3 |
| leaning | 4 | 3/4 | 60.9 [19.8, 83.4] | 4/4 | 89.7 | 89.7 | 28.8 |
| standing | 3 | 3/3 | 88.2 [74.6, 99.6] | 3/3 | 94.5 | 94.5 | 6.3 |
| on_edge | 3 | 0/3 | 1.4 [0.0, 4.2] | 3/3 | 92.7 | 92.9 | 91.3 |
| leaning+on_edge | 2 | 0/2 | 7.5 [7.5, 7.5] | 2/2 | 79.8 | 79.8 | 72.3 |

**start_pose**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| lying | 99 | 45/99 | 43.7 [34.9, 52.1] | 99/99 | 93.7 | 93.9 | 50.0 |
| standing | 71 | 37/71 | 47.8 [37.6, 58.3] | 68/71 | 85.1 | 85.2 | 37.3 |
| leaning | 38 | 23/38 | 54.5 [41.4, 68.0] | 37/38 | 89.8 | 85.0 | 35.3 |
| on_edge | 30 | 11/30 | 33.8 [19.9, 47.6] | 30/30 | 93.9 | 93.9 | 60.0 |
| leaning+standing | 27 | 13/27 | 42.1 [26.2, 57.7] | 26/27 | 86.5 | 83.8 | 44.4 |
| leaning+on_edge | 18 | 4/18 | 24.0 [11.2, 39.9] | 18/18 | 83.0 | 73.6 | 58.9 |
| on_edge+standing | 12 | 3/12 | 25.1 [6.9, 44.5] | 12/12 | 83.6 | 85.3 | 58.5 |
| leaning+on_edge+standing | 10 | 5/10 | 45.5 [22.6, 68.5] | 10/10 | 85.7 | 77.3 | 40.3 |

**clutter**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| nut | 97 | 40/97 | 38.6 [30.9, 47.5] | 94/97 | 86.3 | 84.7 | 47.7 |
| washer | 86 | 43/86 | 44.9 [35.8, 53.7] | 86/86 | 92.9 | 92.8 | 47.9 |
| none | 81 | 26/81 | 31.5 [23.5, 40.0] | 79/81 | 85.2 | 82.5 | 53.7 |
| nut+washer | 41 | 32/41 | 72.5 [60.3, 83.8] | 41/41 | 97.1 | 95.1 | 24.6 |

**unused_seat**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| yes | 176 | 53/176 | 27.7 [22.6, 33.1] | 172/176 | 85.0 | 84.8 | 57.3 |
| no | 129 | 88/129 | 63.9 [56.3, 71.1] | 128/129 | 95.2 | 91.9 | 31.2 |

**nearest_ref**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| no | 213 | 97/213 | 42.5 [36.8, 48.1] | 209/213 | 88.6 | 86.4 | 46.1 |
| yes | 92 | 44/92 | 44.4 [35.4, 53.5] | 91/92 | 90.9 | 91.0 | 46.6 |

**goal_shapes**

| value | n | camera success | camera pts [95% CI] | truth success | truth pts | truth-pplan pts | gap (truth - camera) |
|---|---|---|---|---|---|---|---|
| bolt | 78 | 58/78 | 69.5 [60.1, 78.8] | 76/78 | 95.2 | 94.2 | 25.7 |
| washer | 51 | 19/51 | 34.5 [23.5, 46.0] | 51/51 | 91.4 | 91.4 | 56.9 |
| bolt+nut | 50 | 19/50 | 34.6 [23.9, 44.9] | 50/50 | 84.8 | 83.0 | 50.2 |
| nut | 49 | 24/49 | 44.5 [31.1, 56.6] | 49/49 | 98.0 | 98.0 | 53.6 |
| bolt+washer | 45 | 11/45 | 23.4 [14.2, 33.7] | 42/45 | 76.1 | 73.1 | 52.7 |
| bolt+nut+washer | 16 | 6/16 | 34.8 [17.3, 52.8] | 16/16 | 81.8 | 71.9 | 47.0 |
| nut+washer | 16 | 4/16 | 27.0 [11.0, 44.8] | 16/16 | 85.8 | 86.0 | 58.8 |

**scene profile**

| profile | n | camera success | camera pts [95% CI] | truth success | truth pts | gap |
|---|---|---|---|---|---|---|
| public | 229 | 111/229 | 44.9 [39.5, 50.4] | 225/229 | 88.9 | 44.0 |
| eval | 76 | 30/76 | 37.5 [27.9, 47.6] | 75/76 | 90.5 | 53.0 |

/act wall time per rep (camera path, Modal containers, NOT the judged GPU): median 9.4 s, p90 30.0 s, max 47.8 s; reps over 60 s: 0.

## Every classified rep

| task | seed | profile | class | subclass | camera pts | truth pts | planner pts | steps | weight |
|---|---|---|---|---|---|---|---|---|---|
| tr072_bolt_through | 1727001 | public | controller | truth:insert_place_fail | 8.812 | 2.825 | 9.229 | 1200 | 1.0 |
| tr138_variants | 2387000 | eval | controller | truth:insert_place_fail | 3.22 | 2.207 | 2.207 | 1200 | 0.7 |
| tr061_bolt_through | 1617002 | public | crash | policy_errors=1 | 2.823 | 73.475 | 83.916 | 1200 | 1.0 |
| tr102_bolt_stand_tray | 2027000 | eval | perception | bolt_axis_error|low:grasp_miss | 74.627 | 106.52 | 106.52 | 355 | 0.15 |
| tr129_sort_mixed | 2297001 | public | perception | bolt_axis_error|step_limit:grasp_miss | 9.475 | 88.159 | 88.646 | 1200 | 1.0 |
| tr000_bolt_bore | 1007001 | public | perception | decoy_picked | 0.0 | 94.296 | 94.296 | 1200 | 0.7 |
| tr003_bolt_bore | 1037000 | eval | perception | decoy_picked | 0.0 | 96.175 | 96.175 | 1200 | 1.0 |
| tr017_bolt_bore | 1177000 | eval | perception | decoy_picked | 0.0 | 79.371 | 79.371 | 1200 | 1.0 |
| tr017_bolt_bore | 1177001 | public | perception | decoy_picked | 0.0 | 102.053 | 102.053 | 1200 | 1.0 |
| tr019_bolt_bore | 1197000 | public | perception | decoy_picked | 0.0 | 74.808 | 74.808 | 1200 | 1.0 |
| tr033_nut_pocket | 1337000 | eval | perception | decoy_picked | 0.0 | 95.371 | 95.371 | 1200 | 0.15 |
| tr036_nut_pocket | 1367000 | eval | perception | decoy_picked | 0.0 | 101.59 | 101.59 | 1200 | 1.0 |
| tr036_nut_pocket | 1367001 | eval | perception | decoy_picked | 0.0 | 101.819 | 101.819 | 1200 | 1.0 |
| tr038_nut_pocket | 1387000 | eval | perception | decoy_picked | 0.0 | 96.047 | 96.047 | 1200 | 0.15 |
| tr043_nut_pocket | 1437000 | eval | perception | decoy_picked | 0.0 | 102.131 | 102.131 | 1200 | 0.7 |
| tr073_bolt_through | 1737000 | public | perception | decoy_picked | 0.415 | 82.56 | 83.494 | 1200 | 1.0 |
| tr103_bolt_stand_tray | 2037000 | eval | perception | decoy_picked | 0.0 | 105.791 | 105.791 | 1200 | 1.0 |
| tr120_sort_mixed | 2207000 | public | perception | decoy_picked | 7.5 | 86.663 | 82.993 | 1200 | 1.0 |
| tr129_sort_mixed | 2297000 | public | perception | decoy_picked | 0.0 | 92.694 | 92.735 | 1200 | 1.0 |
| tr145_public_like | 2457000 | public | perception | decoy_picked | 0.0 | 82.525 | 82.525 | 1200 | 1.0 |
| tr145_public_like | 2457001 | public | perception | decoy_picked | 0.0 | 83.274 | 83.27 | 1200 | 1.0 |
| tr153_public_like | 2537001 | public | perception | decoy_picked | 0.0 | 81.436 | 81.334 | 1200 | 1.0 |
| tr154_public_like | 2547000 | eval | perception | decoy_picked | 7.5 | 87.054 | 87.054 | 1200 | 1.0 |
| tr158_public_like | 2587001 | eval | perception | decoy_picked | 0.015 | 90.742 | 90.742 | 1200 | 1.0 |
| tr142_variants | 2427000 | public | perception | goal_part_not_detected|low:placed_out_of_tolerance | 77.761 | 101.897 | 101.897 | 216 | 0.4 |
| tr058_bolt_through | 1587000 | eval | perception | goal_part_not_detected|step_limit:grasp_miss | 7.5 | 75.353 | 75.353 | 1200 | 1.0 |
| tr071_bolt_through | 1717001 | public | perception | goal_part_not_detected|step_limit:grasp_miss | 2.538 | 82.205 | 91.326 | 1200 | 1.0 |
| tr081_washer_on_bolt | 1817000 | public | perception | goal_part_not_detected|step_limit:grasp_miss | 3.521 | 100.562 | 100.562 | 1200 | 1.0 |
| tr090_washer_on_bolt | 1907001 | public | perception | goal_part_not_detected|step_limit:grasp_miss | 3.894 | 86.179 | 86.17 | 1200 | 1.0 |
| tr127_sort_mixed | 2277000 | public | perception | goal_part_not_detected|step_limit:insert_place_fail | 2.099 | 73.502 | 73.502 | 1200 | 1.0 |
| tr035_nut_pocket | 1357000 | eval | perception | kit_confusion|low:insert_place_fail | 78.14 | 101.742 | 101.742 | 251 | 1.0 |
| tr024_nut_pocket | 1247000 | public | perception | kit_confusion|step_limit:grasp_miss | 0.0 | 97.63 | 97.63 | 1200 | 1.0 |
| tr079_washer_on_bolt | 1797001 | public | perception | kit_confusion|step_limit:grasp_miss | 7.5 | 76.768 | 83.525 | 1200 | 1.0 |
| tr152_public_like | 2527001 | public | perception | kit_confusion|step_limit:grasp_miss | 0.0 | 77.63 | 77.63 | 1200 | 1.0 |
| tr027_nut_pocket | 1277000 | public | perception | low_quality|low:insert_place_fail | 80.403 | 101.797 | 101.797 | 250 | 0.4 |
| tr027_nut_pocket | 1277001 | eval | perception | low_quality|low:insert_place_fail | 78.914 | 101.49 | 101.49 | 244 | 0.4 |
| tr039_nut_pocket | 1397001 | eval | perception | low_quality|low:insert_place_fail | 79.652 | 101.167 | 101.167 | 246 | 0.4 |
| tr041_nut_pocket | 1417000 | public | perception | low_quality|low:insert_place_fail | 78.09 | 102.21 | 102.21 | 252 | 0.4 |
| tr135_variants | 2357000 | public | perception | low_quality|low:insert_place_fail | 80.339 | 101.357 | 101.357 | 245 | 0.7 |
| tr023_nut_pocket | 1237000 | public | perception | low_quality|low:placed_out_of_tolerance | 76.791 | 103.194 | 103.194 | 190 | 0.7 |
| tr055_washer_hole | 1557000 | public | perception | low_quality|low:placed_out_of_tolerance | 71.063 | 104.714 | 104.714 | 153 | 0.4 |
| tr137_variants | 2377000 | public | perception | low_quality|low:placed_out_of_tolerance | 79.072 | 101.346 | 101.346 | 186 | 0.7 |
| tr023_nut_pocket | 1237001 | public | perception | near_miss_seat_offset|step_limit:grasp_miss | 4.214 | 103.11 | 103.11 | 1200 | 0.7 |
| tr025_nut_pocket | 1257000 | eval | perception | near_miss_seat_offset|step_limit:grasp_miss | 4.242 | 96.574 | 96.574 | 1200 | 0.7 |
| tr026_nut_pocket | 1267001 | public | perception | near_miss_seat_offset|step_limit:grasp_miss | 4.234 | 102.29 | 102.29 | 1200 | 1.0 |
| tr034_nut_pocket | 1347001 | public | perception | near_miss_seat_offset|step_limit:grasp_miss | 4.25 | 96.361 | 96.361 | 1200 | 0.7 |
| tr054_washer_hole | 1547001 | public | perception | near_miss_seat_offset|step_limit:grasp_miss | 4.208 | 91.431 | 91.431 | 1200 | 1.0 |
| tr124_sort_mixed | 2247002 | public | perception | near_miss_seat_offset|step_limit:grasp_miss | 11.414 | 81.982 | 81.982 | 1200 | 1.0 |
| tr159_public_like | 2597000 | public | perception | near_miss_seat_offset|step_limit:grasp_miss | 9.624 | 80.581 | 80.581 | 1200 | 1.0 |
| tr022_nut_pocket | 1227001 | public | perception | near_miss_seat_offset|step_limit:insert_place_fail | 9.614 | 88.492 | 88.492 | 1200 | 1.0 |
| tr028_nut_pocket | 1287001 | public | perception | near_miss_seat_offset|step_limit:insert_place_fail | 9.612 | 85.21 | 85.21 | 1200 | 1.0 |
| tr045_washer_hole | 1457000 | public | perception | near_miss_seat_offset|step_limit:insert_place_fail | 9.608 | 83.985 | 83.985 | 1200 | 1.0 |
| tr045_washer_hole | 1457001 | eval | perception | near_miss_seat_offset|step_limit:insert_place_fail | 9.598 | 78.105 | 78.105 | 1200 | 1.0 |
| tr124_sort_mixed | 2247003 | public | perception | near_miss_seat_offset|step_limit:insert_place_fail | 11.415 | 86.574 | 86.574 | 1200 | 1.0 |
| tr131_sort_mixed | 2317000 | public | perception | near_miss_seat_offset|step_limit:insert_place_fail | 4.218 | 87.164 | 87.164 | 1200 | 1.0 |
| tr132_sort_mixed | 2327002 | public | perception | near_miss_seat_offset|step_limit:insert_place_fail | 11.407 | 84.447 | 84.426 | 1200 | 1.0 |
| tr134_sort_mixed | 2347001 | public | perception | near_miss_seat_offset|step_limit:insert_place_fail | 9.617 | 86.708 | 86.708 | 1200 | 1.0 |
| tr150_public_like | 2507001 | eval | perception | near_miss_seat_offset|step_limit:insert_place_fail | 9.6 | 83.436 | 83.436 | 1200 | 1.0 |
| tr155_public_like | 2557001 | public | perception | near_miss_seat_offset|step_limit:insert_place_fail | 9.626 | 77.489 | 77.489 | 1200 | 1.0 |
| tr044_washer_hole | 1447001 | public | perception | near_miss_seat_offset|step_limit:slow_step_limit | 4.217 | 100.439 | 100.439 | 1200 | 1.0 |
| tr046_washer_hole | 1467000 | public | perception | near_miss_seat_offset|step_limit:slow_step_limit | 4.211 | 78.603 | 78.603 | 1200 | 0.4 |
| tr046_washer_hole | 1467001 | public | perception | near_miss_seat_offset|step_limit:slow_step_limit | 4.211 | 104.342 | 104.342 | 1200 | 0.4 |
| tr047_washer_hole | 1477000 | public | perception | near_miss_seat_offset|step_limit:slow_step_limit | 4.235 | 86.519 | 86.519 | 1200 | 0.4 |
| tr048_washer_hole | 1487000 | eval | perception | near_miss_seat_offset|step_limit:slow_step_limit | 4.241 | 100.583 | 100.583 | 1200 | 0.4 |
| tr048_washer_hole | 1487001 | eval | perception | near_miss_seat_offset|step_limit:slow_step_limit | 4.221 | 78.355 | 78.355 | 1200 | 0.4 |
| tr049_washer_hole | 1497000 | public | perception | near_miss_seat_offset|step_limit:slow_step_limit | 4.206 | 104.714 | 104.714 | 1200 | 1.0 |
| tr049_washer_hole | 1497001 | public | perception | near_miss_seat_offset|step_limit:slow_step_limit | 4.203 | 84.822 | 84.822 | 1200 | 1.0 |
| tr050_washer_hole | 1507000 | public | perception | near_miss_seat_offset|step_limit:slow_step_limit | 4.219 | 88.423 | 88.423 | 1200 | 1.0 |
| tr050_washer_hole | 1507001 | public | perception | near_miss_seat_offset|step_limit:slow_step_limit | 4.227 | 94.069 | 94.069 | 1200 | 1.0 |
| tr051_washer_hole | 1517000 | public | perception | near_miss_seat_offset|step_limit:slow_step_limit | 4.233 | 96.743 | 96.743 | 1200 | 0.4 |
| tr051_washer_hole | 1517001 | public | perception | near_miss_seat_offset|step_limit:slow_step_limit | 4.22 | 75.587 | 75.587 | 1200 | 0.4 |
| tr052_washer_hole | 1527000 | eval | perception | near_miss_seat_offset|step_limit:slow_step_limit | 4.202 | 103.221 | 103.221 | 1200 | 0.4 |
| tr052_washer_hole | 1527001 | public | perception | near_miss_seat_offset|step_limit:slow_step_limit | 4.191 | 104.121 | 104.121 | 1200 | 0.4 |
| tr053_washer_hole | 1537000 | public | perception | near_miss_seat_offset|step_limit:slow_step_limit | 4.236 | 98.26 | 98.26 | 1200 | 1.0 |
| tr054_washer_hole | 1547000 | public | perception | near_miss_seat_offset|step_limit:slow_step_limit | 4.223 | 92.942 | 92.942 | 1200 | 1.0 |
| tr055_washer_hole | 1557001 | public | perception | near_miss_seat_offset|step_limit:slow_step_limit | 4.201 | 104.434 | 104.434 | 1200 | 0.4 |
| tr056_washer_hole | 1567000 | public | perception | near_miss_seat_offset|step_limit:slow_step_limit | 4.214 | 103.502 | 103.502 | 1200 | 0.4 |
| tr056_washer_hole | 1567001 | eval | perception | near_miss_seat_offset|step_limit:slow_step_limit | 4.224 | 100.976 | 100.976 | 1200 | 0.4 |
| tr098_bolt_stand_tray | 1987000 | public | perception | near_miss_seat_offset|step_limit:slow_step_limit | 9.643 | 94.527 | 94.527 | 1200 | 0.7 |
| tr006_bolt_bore | 1067000 | public | perception | phantom_or_wrong_instance|step_limit:grasp_miss | 0.0 | 80.817 | 80.817 | 1200 | 1.0 |
| tr012_bolt_bore | 1127001 | public | perception | phantom_or_wrong_instance|step_limit:grasp_miss | 0.0 | 82.613 | 82.613 | 1200 | 0.7 |
| tr059_bolt_through | 1597000 | public | perception | phantom_or_wrong_instance|step_limit:grasp_miss | 2.119 | 74.348 | 74.348 | 1200 | 1.0 |
| tr064_bolt_through | 1647001 | eval | perception | phantom_or_wrong_instance|step_limit:push_loop | 2.118 | 77.597 | 75.282 | 1200 | 1.0 |
| tr029_nut_pocket | 1297000 | public | perception | plan_on_bad_detections | 7.5 | 88.184 | 88.184 | 1200 | 1.0 |
| tr032_nut_pocket | 1327001 | public | perception | plan_on_bad_detections | 0.0 | 101.819 | 101.819 | 1200 | 0.7 |
| tr037_nut_pocket | 1377001 | eval | perception | plan_on_bad_detections | 2.143 | 91.008 | 91.008 | 1200 | 1.0 |
| tr053_washer_hole | 1537001 | eval | perception | plan_on_bad_detections | 0.0 | 100.982 | 100.982 | 1200 | 1.0 |
| tr079_washer_on_bolt | 1797000 | public | perception | plan_on_bad_detections | 7.5 | 70.793 | 86.563 | 1200 | 1.0 |
| tr081_washer_on_bolt | 1817001 | public | perception | plan_on_bad_detections | 0.0 | 97.719 | 97.721 | 1200 | 1.0 |
| tr104_bolt_stand_tray | 2047000 | public | perception | plan_on_bad_detections | 0.0 | 104.342 | 104.342 | 1200 | 0.4 |
| tr108_part_tray | 2087001 | public | perception | plan_on_bad_detections | 7.5 | 93.801 | 8.819 | 1200 | 1.0 |
| tr131_sort_mixed | 2317001 | eval | perception | plan_on_bad_detections | 2.107 | 87.332 | 87.332 | 1200 | 1.0 |
| tr148_public_like | 2487000 | public | perception | plan_on_bad_detections | 7.5 | 75.541 | 75.541 | 1200 | 1.0 |
| tr148_public_like | 2487001 | eval | perception | plan_on_bad_detections | 7.5 | 84.024 | 84.024 | 1200 | 1.0 |
| tr150_public_like | 2507000 | eval | perception | plan_on_bad_detections | 7.5 | 75.475 | 75.475 | 1200 | 1.0 |
| tr155_public_like | 2557000 | eval | perception | plan_on_bad_detections | 7.5 | 89.423 | 89.423 | 1200 | 1.0 |
| tr007_bolt_bore | 1077000 | public | perception | pose_error_8_50mm|low:grasp_miss | 78.19 | 100.85 | 100.85 | 490 | 0.7 |
| tr042_nut_pocket | 1427000 | eval | perception | pose_error_8_50mm|low:insert_place_fail | 73.178 | 102.45 | 102.45 | 250 | 1.0 |
| tr101_bolt_stand_tray | 2017001 | public | perception | pose_error_8_50mm|low:placed_out_of_tolerance | 75.882 | 103.713 | 103.713 | 172 | 0.4 |
| tr004_bolt_bore | 1047000 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 0.0 | 101.222 | 101.222 | 1200 | 0.4 |
| tr004_bolt_bore | 1047001 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 0.0 | 90.743 | 99.874 | 1200 | 0.4 |
| tr021_bolt_bore | 1217001 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 0.0 | 91.776 | 90.915 | 1200 | 1.0 |
| tr032_nut_pocket | 1327000 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 0.0 | 91.686 | 91.677 | 1200 | 0.7 |
| tr034_nut_pocket | 1347000 | eval | perception | pose_error_8_50mm|step_limit:grasp_miss | 0.0 | 87.303 | 87.342 | 1200 | 0.7 |
| tr060_bolt_through | 1607000 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 2.578 | 80.074 | 80.074 | 1200 | 1.0 |
| tr060_bolt_through | 1607001 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 8.134 | 83.42 | 83.42 | 1200 | 1.0 |
| tr061_bolt_through | 1617000 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 6.409 | 81.017 | 81.017 | 1200 | 1.0 |
| tr062_bolt_through | 1627001 | eval | perception | pose_error_8_50mm|step_limit:grasp_miss | 2.107 | 76.064 | 76.064 | 1200 | 1.0 |
| tr068_bolt_through | 1687000 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 2.19 | 82.507 | 82.507 | 1200 | 1.0 |
| tr070_bolt_through | 1707000 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 2.107 | 79.256 | 91.839 | 1200 | 1.0 |
| tr070_bolt_through | 1707001 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 7.5 | 78.01 | 78.01 | 1200 | 1.0 |
| tr074_bolt_through | 1747000 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 2.115 | 79.653 | 79.653 | 1200 | 1.0 |
| tr074_bolt_through | 1747001 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 2.097 | 79.851 | 75.228 | 1200 | 1.0 |
| tr075_bolt_through | 1757000 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 2.289 | 75.033 | 89.004 | 1200 | 1.0 |
| tr087_washer_on_bolt | 1877000 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 0.0 | 97.597 | 97.597 | 1200 | 0.15 |
| tr088_washer_on_bolt | 1887000 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 0.0 | 93.418 | 93.382 | 1200 | 1.0 |
| tr123_sort_mixed | 2237001 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 8.058 | 86.125 | 86.125 | 1200 | 1.0 |
| tr137_variants | 2377001 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 0.0 | 76.177 | 76.177 | 1200 | 0.7 |
| tr141_variants | 2417000 | public | perception | pose_error_8_50mm|step_limit:grasp_miss | 0.0 | 94.388 | 94.388 | 1200 | 0.15 |
| tr022_nut_pocket | 1227000 | public | perception | pose_error_8_50mm|step_limit:insert_place_fail | 7.5 | 86.26 | 86.26 | 1200 | 1.0 |
| tr065_bolt_through | 1657001 | public | perception | pose_error_8_50mm|step_limit:push_loop | 8.17 | 79.955 | 85.867 | 1200 | 1.0 |
| tr066_bolt_through | 1667001 | eval | perception | pose_error_8_50mm|step_limit:push_loop | 2.105 | 73.579 | 73.579 | 1200 | 1.0 |
| tr127_sort_mixed | 2277001 | eval | perception | pose_error_8_50mm|step_limit:push_loop | 2.338 | 77.607 | 77.607 | 1200 | 1.0 |
| tr068_bolt_through | 1687001 | public | perception | pose_error_8_50mm|step_limit:slow_step_limit | 3.016 | 85.619 | 85.619 | 1200 | 1.0 |
| tr010_bolt_bore | 1107000 | public | perception | pose_ok|step_limit:grasp_miss | 0.0 | 80.331 | 73.106 | 1200 | 1.0 |
| tr057_bolt_through | 1577000 | public | perception | pose_ok|step_limit:grasp_miss | 2.109 | 79.434 | 79.434 | 1200 | 1.0 |
| tr064_bolt_through | 1647000 | public | perception | pose_ok|step_limit:grasp_miss | 2.105 | 72.984 | 72.984 | 1200 | 1.0 |
| tr065_bolt_through | 1657000 | public | perception | pose_ok|step_limit:grasp_miss | 7.565 | 73.323 | 73.323 | 1200 | 1.0 |
| tr067_bolt_through | 1677000 | eval | perception | pose_ok|step_limit:grasp_miss | 7.522 | 74.904 | 74.904 | 1200 | 1.0 |
| tr067_bolt_through | 1677001 | public | perception | pose_ok|step_limit:grasp_miss | 2.103 | 74.468 | 74.468 | 1200 | 1.0 |
| tr072_bolt_through | 1727000 | public | perception | pose_ok|step_limit:grasp_miss | 7.5 | 73.641 | 73.641 | 1200 | 1.0 |
| tr075_bolt_through | 1757001 | public | perception | pose_ok|step_limit:grasp_miss | 2.099 | 81.103 | 81.103 | 1200 | 1.0 |
| tr084_washer_on_bolt | 1847000 | public | perception | pose_ok|step_limit:grasp_miss | 3.764 | 82.874 | 82.874 | 1200 | 0.15 |
| tr085_washer_on_bolt | 1857000 | public | perception | pose_ok|step_limit:grasp_miss | 2.894 | 94.244 | 94.24 | 1200 | 1.0 |
| tr091_washer_on_bolt | 1917000 | public | perception | pose_ok|step_limit:grasp_miss | 0.0 | 78.038 | 78.038 | 1200 | 1.0 |
| tr092_washer_on_bolt | 1927001 | public | perception | pose_ok|step_limit:grasp_miss | 0.0 | 94.234 | 94.234 | 1200 | 1.0 |
| tr144_variants | 2447001 | public | perception | pose_ok|step_limit:grasp_miss | 0.0 | 77.189 | 77.189 | 1200 | 0.7 |
| tr149_public_like | 2497000 | public | perception | pose_ok|step_limit:grasp_miss | 7.5 | 82.028 | 82.737 | 1200 | 1.0 |
| tr077_washer_on_bolt | 1777001 | eval | perception | pose_ok|step_limit:insert_place_fail | 7.5 | 84.991 | 84.991 | 1200 | 1.0 |
| tr082_washer_on_bolt | 1827001 | eval | perception | pose_ok|step_limit:insert_place_fail | 2.126 | 82.408 | 82.408 | 1200 | 1.0 |
| tr089_washer_on_bolt | 1897001 | public | perception | pose_ok|step_limit:insert_place_fail | 0.0 | 95.81 | 95.81 | 1200 | 1.0 |
| tr092_washer_on_bolt | 1927000 | public | perception | pose_ok|step_limit:insert_place_fail | 0.0 | 91.54 | 91.54 | 1200 | 1.0 |
| tr094_washer_on_bolt | 1947000 | public | perception | pose_ok|step_limit:insert_place_fail | 0.0 | 94.202 | 94.138 | 1200 | 0.15 |
| tr119_sort_mixed | 2197001 | public | perception | pose_ok|step_limit:insert_place_fail | 9.138 | 84.772 | 84.772 | 1200 | 1.0 |
| tr152_public_like | 2527000 | public | perception | pose_ok|step_limit:insert_place_fail | 9.138 | 74.445 | 73.184 | 1200 | 1.0 |
| tr159_public_like | 2597001 | public | perception | pose_ok|step_limit:insert_place_fail | 9.464 | 78.651 | 79.108 | 1200 | 1.0 |
| tr030_nut_pocket | 1307000 | public | perception | pose_ok|step_limit:push_loop | 0.014 | 94.563 | 94.871 | 1200 | 0.15 |
| tr057_bolt_through | 1577001 | public | perception | pose_ok|step_limit:push_loop | 2.114 | 84.688 | 84.688 | 1200 | 1.0 |
| tr061_bolt_through | 1617003 | eval | perception | pose_ok|step_limit:push_loop | 6.408 | 80.68 | 76.09 | 1200 | 1.0 |
| tr021_bolt_bore | 1217000 | public | perception | pose_ok|step_limit:slow_step_limit | 3.379 | 92.637 | 92.637 | 1200 | 1.0 |
| tr128_sort_mixed | 2287000 | public | perception | pose_ok|step_limit:slow_step_limit | 9.337 | 75.776 | 75.776 | 1200 | 1.0 |
| tr128_sort_mixed | 2287001 | public | perception | pose_ok|step_limit:slow_step_limit | 9.363 | 74.358 | 74.358 | 1200 | 1.0 |
| tr026_nut_pocket | 1267000 | public | perception | target_kit_absent|low:insert_place_fail | 70.254 | 100.395 | 100.395 | 234 | 1.0 |
| tr086_washer_on_bolt | 1867000 | public | perception | target_kit_absent|step_limit:grasp_miss | 0.0 | 81.8 | 81.8 | 1200 | 1.0 |
| tr121_sort_mixed | 2217001 | eval | perception | target_kit_absent|step_limit:grasp_miss | 8.025 | 77.117 | 77.117 | 1200 | 1.0 |
| tr120_sort_mixed | 2207001 | eval | perception | target_kit_absent|step_limit:push_loop | 7.5 | 74.103 | 74.103 | 1200 | 1.0 |
| tr153_public_like | 2537000 | eval | perception | target_kit_absent|step_limit:push_loop | 7.564 | 88.646 | 88.646 | 1200 | 1.0 |
| tr019_bolt_bore | 1197001 | eval | perception | target_kit_absent|step_limit:repeated_attempts | 3.703 | 73.854 | 73.854 | 1200 | 1.0 |
| tr029_nut_pocket | 1297001 | public | perception | wrong_size_id | 0.46 | 82.437 | 82.437 | 1200 | 1.0 |
| tr031_nut_pocket | 1317000 | eval | perception | wrong_size_id | 1.734 | 96.177 | 96.177 | 1200 | 0.4 |
| tr037_nut_pocket | 1377000 | public | perception | wrong_size_id | 1.663 | 88.908 | 88.908 | 1200 | 1.0 |
| tr040_nut_pocket | 1407000 | public | perception | wrong_size_id | 1.279 | 85.143 | 85.143 | 1200 | 1.0 |
| tr040_nut_pocket | 1407001 | eval | perception | wrong_size_id | 7.5 | 86.119 | 86.119 | 1200 | 1.0 |
| tr119_sort_mixed | 2197000 | eval | perception | wrong_size_id | 1.388 | 76.694 | 76.694 | 1200 | 1.0 |
| tr121_sort_mixed | 2217000 | public | perception | wrong_size_id | 7.5 | 77.378 | 74.256 | 1200 | 1.0 |
| tr132_sort_mixed | 2327000 | public | perception | wrong_size_id | 11.186 | 84.65 | 84.653 | 1200 | 1.0 |
| tr132_sort_mixed | 2327003 | public | perception | wrong_size_id | 7.604 | 79.413 | 79.413 | 1200 | 1.0 |
| tr134_sort_mixed | 2347000 | eval | perception | wrong_size_id | 8.338 | 88.491 | 74.015 | 1200 | 1.0 |
| tr135_variants | 2357001 | eval | perception | wrong_size_id | 3.265 | 101.974 | 101.974 | 1200 | 0.7 |
| tr151_public_like | 2517000 | eval | perception | wrong_size_id | 9.004 | 83.599 | 83.599 | 1200 | 1.0 |
| tr151_public_like | 2517001 | public | perception | wrong_size_id | 9.02 | 81.407 | 81.407 | 1200 | 1.0 |
| tr063_bolt_through | 1637000 | public | planner | decoy_picked+n_goals 3 vs 2 | 7.538 | 82.181 | 82.181 | 1200 | 1.0 |
| tr069_bolt_through | 1697000 | public | planner | decoy_picked+n_goals 3 vs 2 | 2.508 | 77.83 | 77.83 | 1200 | 0.15 |
| tr073_bolt_through | 1737001 | public | planner | decoy_picked+n_goals 3 vs 2 | 0.0 | 88.966 | 88.966 | 1200 | 1.0 |
| tr018_bolt_bore | 1187000 | public | planner | wrong_seat | 0.0 | 81.796 | 0.0 | 1200 | 0.15 |
| tr110_part_tray | 2107000 | eval | planner | wrong_seat | 7.5 | 98.28 | 7.5 | 1200 | 0.4 |
| tr110_part_tray | 2107001 | public | planner | wrong_seat | 0.14 | 89.409 | 7.5 | 1200 | 0.4 |
| tr113_part_tray | 2137000 | public | planner | wrong_seat | 5.999 | 85.689 | 6.003 | 1200 | 1.0 |
| tr113_part_tray | 2137003 | eval | planner | wrong_seat | 6.061 | 90.85 | 6.064 | 1200 | 1.0 |

## Second pack: configs/fastener_tasks_v3 (team stand-ins)

camera `/home/deploy/team/results/v3_cam_main2b9c4a6_s500-511.json`, truth `/home/deploy/team/results/v3_truth_main2b9c4a6_s500-511.json`.

| task | n | camera success | camera pts | truth success | truth pts | classes of camera failures |
|---|---|---|---|---|---|---|
| cov2_clutter_to_tray | 12 | 12/12 | 80.4 | 12/12 | 94.1 |  |
| cov2_decoy_bolt_m24 | 12 | 9/12 | 64.6 | 12/12 | 91.3 | camera_path:step_limit 3 |
| cov2_decoy_nut_m30 | 12 | 11/12 | 74.9 | 12/12 | 101.0 | camera_path:low 7, camera_path:step_limit 1 |
| cov2_nut_then_bolt_ordered | 12 | 8/12 | 54.6 | 12/12 | 83.6 | camera_path:step_limit 4 |
| cov2_sort_bolt_two_nuts | 12 | 3/12 | 26.6 | 12/12 | 80.0 | camera_path:step_limit 9 |
| cov2_sort_three_bolts | 12 | 0/12 | 9.8 | 11/12 | 70.8 | camera_path:step_limit 11, controller(truth fails too) 1 |
| cov2_stand_m16_tray | 12 | 12/12 | 96.8 | 12/12 | 97.0 |  |
| cov2_stand_m30_tray | 12 | 12/12 | 98.6 | 12/12 | 100.6 |  |
| cov2_through_washer_m24 | 12 | 0/12 | 5.2 | 12/12 | 85.1 | camera_path:step_limit 12 |
| cov_bolt_m16_hole | 12 | 12/12 | 87.0 | 12/12 | 99.0 |  |
| cov_bolt_m16_tray | 12 | 12/12 | 104.5 | 12/12 | 104.7 |  |
| cov_bolt_m24_hole | 12 | 10/12 | 71.8 | 12/12 | 92.4 | camera_path:step_limit 2, camera_path:low 1 |
| cov_bolt_m30_hole | 12 | 3/12 | 20.6 | 12/12 | 87.6 | camera_path:step_limit 9, camera_path:low 1 |
| cov_bolt_nut_washer | 12 | 2/12 | 21.6 | 12/12 | 80.6 | camera_path:step_limit 10 |
| cov_bolt_standing_tray | 12 | 12/12 | 102.4 | 12/12 | 101.8 |  |
| cov_bolt_through_washer | 12 | 1/12 | 10.8 | 12/12 | 79.8 | camera_path:step_limit 11 |
| cov_nut_m24_pocket | 12 | 9/12 | 64.8 | 12/12 | 101.0 | camera_path:step_limit 3, camera_path:low 2 |
| cov_nut_m30_pocket | 12 | 11/12 | 76.0 | 12/12 | 101.0 | camera_path:low 6, camera_path:step_limit 1 |
| cov_nut_m36_pocket | 12 | 11/12 | 81.9 | 12/12 | 101.0 | camera_path:step_limit 1 |
| cov_nut_tray | 12 | 12/12 | 105.9 | 12/12 | 108.0 |  |
| cov_three_nuts | 12 | 6/12 | 42.5 | 12/12 | 82.1 | camera_path:step_limit 6 |
| cov_two_bolts_ordered | 12 | 11/12 | 72.7 | 12/12 | 87.9 | camera_path:step_limit 1 |
| cov_washer_on_bolt | 12 | 3/12 | 22.6 | 12/12 | 91.0 | camera_path:step_limit 9 |
| cov_washer_over_bore_m16 | 12 | 4/12 | 27.6 | 12/12 | 94.1 | camera_path:step_limit 8, camera_path:low 3 |
| cov_washer_over_bore_m30 | 12 | 3/12 | 23.1 | 12/12 | 93.3 | camera_path:step_limit 9, camera_path:low 2 |
| cov_washer_tray | 12 | 12/12 | 110.9 | 12/12 | 111.0 |  |
| **all** | 312 | 201/312 | 59.9 [55.2, 64.6] | 311/312 | 93.1 [91.7, 94.4] | camera_path:step_limit 110, camera_path:low 22, controller(truth fails too) 1 |

