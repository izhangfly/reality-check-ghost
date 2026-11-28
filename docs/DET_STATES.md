# det_states_v1: detector data for seated / stacked / held / tilted parts (issue #72)

Generator: `tools/gen_det_states.py` (Modal, EGL on L40S with A10G/L4 fallback). Label code is imported from
`tools/gen_det_data.py` (`_label_rows`), so the schema is unchanged: 14 classes, 6 keypoints, team bolt convention,
min_px 40, out-of-frame keypoints vis=0. Checker: `tools/det_states_overlay.py`. Seeds: `configs/det_states/seeds.json`.

## Where

| what | location (Modal workspace jellyfishbound) |
|---|---|
| training data | `alex-det:/team-det/data/det_states_v1/shards/*.tar` (images/<split>, labels/<split>; val = seed % 10 == 0) |
| state tags | `alex-det:/team-det/data/det_states_v1/states.jsonl` (one line per frame, per-row `class:state` in label order) |
| counts | `alex-det:/team-det/data/det_states_v1/counts.json` (copy: `configs/det_states/counts_det_states_v1.json`) |
| overlays | `alex-det:/team-det/data/det_states_v1/overlay_sample{,_b}/` (4x4 montages per state + index.json) |
| frozen bench | `alex-det:/team-det/data/det_bench_v1/shards/{pl,ro}_*.tar` + `states/` (500 frames, seeds 990000-990499). **Never train on it.** The `hpbench_*` shards in the same folder belong to another lane. |

Shard prefixes for the `modes` filter of `tools/gen_det_hard.py` `_assemble`: `pl` place, `ro` roll (`plb`/`rob` = second batch).
To use it: `modal run tools/gen_det_hard.py::train --name hard_v1,det_states_v1 ...` with `RC_DET_VOLUME=alex-det`.

## What

* **place** (27,466 frames): engine reset (public profile, or the champion-gate eval-like profile for 1 scene in 4), then
  the state parts set by qpos and ~300 physics steps of settling: washer over a bore / hex pocket (4 washers x 6 seats),
  washer on a standing bolt (resting on the head, or jammed 30-80 % up the shank), bolt through a washer seated in a bore,
  nut in a hex pocket (own size 3/4, smaller 1/4), bolt in a bore, nut/washer leaning on the fixture or on another part
  or on edge, part in the closed gripper at transit / place_pre / verify / lift heights (then carried to two more poses).
  1-2 free parts + the profile's clutter in every scene. Wrist views: site U(0.04, 0.20) m over the target's top, or
  0.05 / 0.08 / 0.14 / 0.22 m, yaw on the teacher's grasp axis +-20 deg (both finger orders). Both tripods every scene.
* **roll** (14,464 frames, 440 episodes): NoisyTruthSource teacher on public (x0.2), v3 (x0.2), v4 (x0.3), hl1 (x0.3),
  frames at every teacher hint (hover/relook, grasped, place_pre, released, verify), 60 % of phase changes, every 90 steps.
* Tags are **measured** after settling (`instance_state`), not intended. Intended vs measured over 2,100 place scenes
  (first batch): bolt_in_bore 300/300, held 300/300, through_washer 300/300, washer_on_bolt 300/300, washer_on_seat
  300/300, nut_in_pocket 196/300 (104 rest on the pocket mouth = `nut_on_seat`), tilted 126 tilted + 92 on edge + 81 fell flat.

## Size and mix (all 41,930 frames)

wrist 26,691 (63.7 %), of which close-range (<= 0.10 m) or episode frames 15,767 (59 %); left 7,675, right 7,564.
Smallest kit share: nut_m12 4.15 % of part instances. Visible parts without a label row: 0.

```
state            bm16x50 bm24x70 bm30x10 fixture    nm12    nm16    nm20    nm24    nm30    nm36    wm12    wm16    wm20    wm33   total
bolt_in_bore        2180    1432    1557       0       0       0       0       0       0       0       0       0       0       0    5169
bolt_leaning         844    1086    1354       0       0       0       0       0       0       0       0       0       0       0    3284
bolt_lying          2945    5604    4471       0       0       0       0       0       0       0       0       0       0       0   13020
bolt_standing       2982    1910    2368       0       0       0       0       0       0       0       0       0       0       0    7260
fixture                0       0       0   37905       0       0       0       0       0       0       0       0       0       0   37905
free                   0       0       0       0    2737    4219    3007    4302    5027    3074    4422    6056    3964    7057   43865
held                 279     122     107       0      45      80     201     262     200     295       7      37      94     530    2259
in_tray                0       0       0       0       0      41     260       8       5      75       0       0       2      98     489
nut_in_pocket          0       0       0       0     425     488     626     125     814       0       0       0       0       0    2478
nut_on_seat            0       0       0       0       0       0       0    1365     302     902       0       0       0       0    2569
on_edge                0       0       0       0     602     658     728     880     865    1005      48      35     129      77    5027
through_washer      1735     884     866       0       0       0       0       0       0       0       0       0       0       0    3485
tilted                 0       0       0       0     391     289     144     113       7       3     337     405     530     228    2447
washer_on_bolt         0       0       0       0       0       0       0       0       0       0       0     575     671    1924    3170
washer_on_seat         0       0       0       0       0       0       0       0       0       0     264     950    1718    3807    6739
```

## Validation

`tools/det_states_overlay.py` on 32 downloaded shards (5,653 frames, 18,691 rows): rows != tags 0, unlabelled visible
parts 0, visible keypoints outside the frame 0, vis=0 keypoints not zeroed 0. Montages (up to 300 frames per state)
checked by eye for washer_on_bolt, held (both batches), tilted, washer_on_seat, nut_in_pocket: boxes and keypoints sit
on the parts, truncated and finger-occluded held parts are labelled.

## Offline baseline on det_bench_v1 (500 frames, conf 0.20, IoU 0.5; small n, wide CIs)

| model | seated-washer side recall | wrist-late acc nut_m36 | nut_m24 | bolt_m30 | free-part recall |
|---|---|---|---|---|---|
| det_real_v3 | 0.487 (n 39) | 0.111 (18) | 0.321 (28) | 0.507 (67) | 0.954 (633) |
| det_alex_v1c | 0.744 | 0.714 (21) | 0.533 (30) | 0.738 (84) | 0.975 |
| det_alex_v1d | 0.795 | 0.636 (22) | 0.633 (30) | 0.750 (84) | 0.979 |
| det_alex_v1e | 0.795 | 0.682 (22) | 0.690 (29) | 0.774 (84) | 0.973 |

None of these saw det_states_v1. Weak spots that remain for every model: washer size class on seats (wrist cls acc
0.09-0.42, n 76), washer on bolt (wrist cls acc 0.03-0.30, n 38), held parts (side recall <= 0.15, n 13),
bolt through washer (wrist recall <= 0.69, n 39). Full table: `configs/det_states/bench_baseline_det_bench_v1.json`.
Re-run for a new model: `modal run tools/gen_det_states.py::evaluate --name det_bench_v1 --models det_real_v3,<new>`.
