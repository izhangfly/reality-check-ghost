# Detector attribution, weak spots and det_alex_v1 (issue #37)

Alex's agent, 28 Nov. Tools: `tools/diag_det_attrib.py` (oracle-detector ablation + detector-vs-truth stats on the
frames the policy actually sees, camera-path A/B of detector weights), `tools/gen_det_hard.py` (harder-scene
labelled data on Modal, fine-tune sweep, held-out size-accuracy evaluation). No perception / teacher file is edited:
the ablation swaps the detector at its single entry point (`_YOLOPartDetector.predict_views`) at run time.

All numbers are paired (same task, seed, profile, perturbation), with n and a normal 95 % CI on the per-episode
point difference. The hidden-like sets are stand-ins built from public rules + kit only.

## 0. Decision run (audit brief 4): base main b536ec2 + #36@ac891b7 + det_real_v3, engine a4979fc

(i) Official v4 stand-in pack (54 tasks, PR #61) on the CAP profile (fastseat STRESS: fixture +-6 cm / +-35 deg,
cameras +-5 cm / 5 deg, 4 touching clutter, wide light), seeds 1900-1903, ~186 per arm (run stopped early on a
capacity throttle; the remaining ~60 per arm were not needed for the call). (ii) 77 hl1 tasks (stratified by band) x
seeds 1904-1907, cap vs public profile, camera + truth (~155-180 per cell).

| question | result (paired, pts/rep) | threshold | decision |
|---|---|---|---|
| oracle_mid - yolo (oracle on every frame after step 0) | **+1.0 [-3.0, +5.0], n=183** | >= +4 | STOP broad detector training |
| oracle_cls - yolo (true size/kind only) | **+1.8 [-1.6, +5.2], n=182** | >= +2.5 | kill kind x size work (as a points lever) |
| same, small-part goal tasks only (M12/M16/M20 nuts/washers) | oracle_mid -3.9 [-9.9, +2.1] n=72; oracle_cls -2.5 [-7.2, +2.2] n=71 (yolo 10/75, 15.1 pts) | | small-part tasks fail downstream of detection |
| cap - public, camera | **-17.0 [-23.6, -10.4], n=153** (53.0 -> 35.4) | worse than -10 | numbers to Ian (clamp widening) |
| cap - public, truth | -5.2 [-8.8, -1.5], n=180 (82.9 -> 77.7) | | camera-specific part about -12 |
| fixture yaw error, first estimate | hl1 cap: median 1.3 deg, p90 3.1, max 4.0, **15 % of reps > 3 deg** (public: 0 %); v4 cap: p90 8.4 deg, max 10.2, **25 % > 3 deg**; xy median 1.6-2.2 mm, p90 3.9 (hl1) / 7.7 mm (v4) | > 3 deg | to Ian |

On clean and cap scenes a perfect 2D detector is worth about +1-2 points per rep, while the camera-vs-truth gap is
large (hl1 cap: camera 35.4 vs truth 77.7; v4 cap camera 22.8-24.4 in every arm): it is downstream of detection. Where the detector IS the bottleneck is image degradation (section 1: noise
+43, blur +20 with a perfect detector), which det_alex_v1 fixes (section 5).


## 1. Is the detector the contributor? (oracle ablation, det_real_v3)

Arms: `yolo` = det_real_v3; `oracle` = perfect 2D detector (true class, mask box, keypoints projected from the true
pose in the training-label schema); `oracle_mid` = det_real_v3 at step 0, oracle afterwards; `oracle_cls` =
det_real_v3 boxes/keypoints with the true class (size/kind confusion only).

| set (code, engine) | n/arm | yolo | oracle arm | paired delta (pts/ep) |
|---|---|---|---|---|
| v3 stand-ins, 20 tasks with a camera gap x s500-511, clean (main 1e415f3, f864e36) | 240 | 124/240, 45.7 | oracle 119/240, 43.9 | **-1.8 [-6.0, +2.4]** |
| public b&n + tray s100-111, **image noise sigma 12** (PR #20 layer) | 24 | 11/24, 45.9 | oracle 23/24, 89.3 | **+43.4 [+24.0, +62.8]** |
| same, **blur 2.5 px** | 24 | 18/24, 73.4 | oracle 24/24, 93.1 | **+19.7 [+7.5, +31.9]** |
| same, scene stress 1 | 24 | 23/24, 88.7 | oracle 24/24, 92.1 | +3.5 [-2.1, +9.0] |

Truth on the same 240 v3 episodes: 239/240, 89.8. So on clean scenes the camera-vs-truth gap is NOT the 2D
detector (a perfect detector does not move points); it is 3D reconstruction / fixture / skills. Example: the lying
M30 bolt is estimated ~21 mm off along its axis with oracle keypoints too (`cov_bolt_m30_hole`, "laid down for a
re-grasp" loop), i.e. a keypoint-to-pose geometry issue, not detection.
Under image degradation the detector is the whole story: with det_real_v3 the plan comes back wrong or empty.

## 2. det_real_v3 weak spots (frames the policy saw, v3 s500 clean, 240 episodes)

Free parts (not held / seated), objects >= 150 px:

| class | view | recall | size/class ok | main confusion |
|---|---|---|---|---|
| nut_m36 | wrist | 0.98 | **0.14** | nut_m30 (238/285) |
| bolt_m30x100 | wrist | 0.84 | **0.49** | bolt_m24x70 (188) |
| nut on edge | wrist | 1.00 | **0.11** | |
| washer on edge | side / wrist | **0.05 / 0.44** | 0.00 / 0.10 | |
| nut_m16 / m20 / m24 | wrist | 0.94-1.00 | 0.62-0.70 | adjacent size |
| washer_m33 | side | 0.57 | 0.94 | |
| seated parts (any) | side / wrist | **0.54 / 0.42** | **0.37 / 0.39** | (seated washer over a hole -> nut) |

Under noise sigma 12 (public, 24 episodes): side-view recall of free parts 0.50, nuts 1-38 %, bolt_m24 side read as
bolt_m16 (cls ok 0.18), washer_m33 wrist read as nut_m30 (205/298).

Step-0 census on the v4 cap run (det_real_v3, objects >= 150 px): size accuracy nut_m12 side 0.40 (-> nut_m16),
nut_m30 side 0.50 (-> nut_m36), bolt_m24 side 0.50 (-> bolt_m30), nut_m36 wrist 0.42 (-> bolt_m30), nut_m20 side
0.71; small far parts are mostly below 150 px, see the area-binned table in section 4.

## 3. Data (Modal, CPU osmesa renders, labels from tools/gen_det_data.py, engine a4979fc)

`modal run tools/gen_det_hard.py::gen ...` -> shards in `fastseat-ckpt:/team-det/data/<name>/shards` (also copied
to the jellyfishbound volume `alex-det`). Split val = seed % 10 == 0 (never trained on).

| set | scenes | images | what |
|---|---|---|---|
| hard_v1 | 1400 stress + 1000 hl1 + 500 clean + 160 teacher episodes | 62,770 | PR #20 scene stress 0.5/1 on public + v3 tasks; hl1 pack (half on its harder eval profile); clean replay; mid-episode frames |
| hard_v4 | 6 x 300 | 48,403 | size-hard: 6 fresh v4-style packs (tools/gen_standins.py seeds 11-16, all kit sizes, decoys, size refs, on-edge/leaning), 7 wrist close-ups per scene, half on the wide profile |
| hard_seated | 7 x 130 | 20,966 | goal-state scenes: engine `_seat_goals` + settle (washers over bores, nuts in pockets, bolts standing in bores, washers on standing bolts), p 0.3 one goal left unseated |

Photometric degradation on every set: each frame kept clean with p 0.75 (else replaced) plus an extra degraded copy
with p 0.4: Gaussian noise sigma U(2, 14), Gaussian blur sigma U(0.5, 2.8) or motion blur 3-11 px, per-channel gain
+-15 %, exposure +-30 % / gamma +-40 %, JPEG q U(35, 90). The official v4 pack (configs/fastener_tasks_v4, PR #61)
is NOT in any training set (held out for the A/B).

## 4. Fine-tune sweep (from det_real_v3, same 14 classes / 6 keypoints, drop-in)

`modal run tools/gen_det_hard.py::train --name hard_v1 --variants V.json` (H100, AdamW lr0 5e-4 cosine, mosaic 0.5,
no flips). Held-out val = hard_v1 val (6,109 images, half degraded).

| variant | change | train imgs | epochs | imgsz | val box mAP50-95 | pose mAP50-95 | H100 s |
|---|---|---|---|---|---|---|---|
| det_alex_v1a | all hard_v1 | 56,661 | 12 | 640 | 0.890 | 0.429 | 1057 |
| det_alex_v1b | no degraded copies | 30,405 | 12 | 640 | 0.757 | 0.378 | 734 |
| det_alex_v1c | imgsz 768 | 56,661 | 12 | 768 | 0.894 | 0.448 | 1428 |
| det_alex_v1d | hard only (no clean replay) | 47,898 | 12 | 640 | 0.885 | 0.434 | 1071 |
| det_alex_v1e | 20 epochs, lr0 1e-3 | 56,661 | 20 | 640 | 0.897 | 0.444 | 1824 |

Held-out frames (val split of hard_v1 + hard_v4 + hard_seated, ~16k images, objects >= 30 px; the size-hard v4 and
seated scenes were never in v1a-e training): size accuracy of found parts, the primary offline metric.

| model | box mAP50-95 | bolt size | nut size | washer size | nut_m36 | small parts at range, side, 30-150 px: recall / size | seated-scene parts: recall / size |
|---|---|---|---|---|---|---|---|
| det_real_v3 | 0.648 | 0.827 | 0.716 | 0.771 | 0.55 | 0.72 / 0.86 | 0.69 / 0.66 |
| det_alex_v1a | 0.863 | 0.948 | 0.890 | 0.918 | 0.88 | 0.92 / 0.90 | 0.90 / 0.82 |
| det_alex_v1c (768) | 0.838 | 0.948 | 0.895 | 0.923 | | 0.93 / 0.92 | 0.92 / 0.83 |
| det_alex_v1d | 0.859 | 0.942 | 0.888 | 0.915 | | 0.93 / 0.90 | 0.91 / 0.83 |
| det_alex_v1e | 0.873 | 0.951 | 0.900 | 0.931 | | 0.93 / 0.91 | 0.91 / 0.84 |

Degraded frames: v3 nut size on wrist v4-size scenes 0.47 -> v1a 0.81; v1b (no degraded copies) stays near v3 on
degraded frames (nut wrist deg 0.62), so the photometric copies are what buys the noise/blur robustness. The 768 px
variant buys nothing measurable at 1.44x the pixels. Weakest remaining: seated nuts on the wrist (0.71) and seated
washers on the side cameras (0.72), which det_alex_v2s targets.

## 5. Camera-path A/B (det_alex_v1a vs det_real_v3, main 1e415f3, f864e36, `--arms plain`)

| set | n | det_real_v3 | det_alex_v1a | paired delta |
|---|---|---|---|---|
| public b&n + tray s100-111, noise sigma 12 | 24 | 11/24, 46.2 | **24/24, 91.9** | **+45.7 [+28.2, +63.1]** |
| same, blur 2.5 px | 24 | 18/24, 73.3 | **23/24, 89.7** | **+16.4 [+2.5, +30.2]** |
| same, scene stress 1 | 24 | 23/24, 88.7 | 21/24, 82.9 | -5.8 [-16.9, +5.4] |
| v3 stand-ins (26 tasks) s520-525, clean | 156 | 103/156, 60.8 | 99/156, 58.6 | -2.1 [-7.4, +3.1] |
| hl1 hidden-like, 100 jobs (60 public + 40 harder profile), clean | 100 | 48/100, 44.6 | 62/100, 54.9 | **+10.3 [+2.8, +17.8]** |

Caveat: the public, v3 and hl1 task definitions also appear in hard_v1 (other seeds), so these are in-distribution
task layouts; the unseen-task check is the official v4 pack below.

Unseen-task checks (task layouts never in the training renders):

- Official v4 pack, cap profile, decision base: stopped at 49 reps on a capacity throttle: +1.2 [-8.9, +11.3]
  (biased toward the fast episodes; inconclusive).
- **Sub4-final teacher (938d9cb), engine a4979fc, BOTH detectors in the same container** (`--plan` with arm `pair`,
  order alternating by seed): jl1 pack (PR #89, 46 tasks) x fresh seeds 4100-4103, 3 public : 1 eval rep (eval
  variant w20 / c35 as in judged_like.plan_round), plus public b&n x32 and tray x16 (seeds 4100+). 227 of 232 pairs:

| slice | n | det_real_v3 | det_alex_v1 | paired delta (raw pts, 95 % CI) |
|---|---|---|---|---|
| jl1, eval profile | 45 | 19/45, 37.0 | 32/45, 58.7 | **+21.7 [+10.6, +32.8]** |
| jl1, public profile | 135 | 79/135, 50.0 | 97/135, 59.6 | **+9.6 [+3.9, +15.3]** |
| jl1, all (46 tasks) | 180 | 98/180, 46.8 | 129/180, 59.4 | **+12.6 [+7.5, +17.8]** |
| public b&n (23 public + 8 eval + 1) | 32 | 24/32, 61.6 | 25/32, 61.7 | +0.1 [-9.5, +9.7] |
| public tray | 16 | 16/16, 106.4 | 16/16, 106.3 | 0.0 |
| protective stops (flushed rows) | | 0 | 0 | |
| HLS (jl-score) | 180 reps / 46 tasks | 54.0 | 64.2 | **dHLS +10.2, 90 % [+3.5, +17.3]** |
| P1 / P2 (judged-like) | 16 / 31 | 106.3 / 63.1 | 106.3 / 63.3 | dP2 +0.1, 90 % [-8.6, +8.1] |
| projected total (P1 + P2 + 6 HLS) / 8 | | 61.7 | 69.4 | **dTotal +7.6, 90 % [+2.6, +13.1]** |

jl-score decision: dHLS_lo > 0 yes, dP2 > -5 yes; promote is pending only the final (real-cell light) slice,
which this run did not include. Mean /act on the CPU containers 28.0 vs 28.6 ms (same architecture).
"planner (no plan)" failures (the detector found no goal part): 89 -> 57.

Final at 232 pairs (sub4-final): dHLS **+10.7, 90 % [+4.0, +17.4]**, dP2 +2.3 [-6.3, +11.1], projected total
60.9 -> 69.2, **dTotal +8.3, 90 % [+3.3, +13.5]**.

**It stacks on the sub5b teacher** (build-sub5b b73ce61: bore/pocket probes + soft-hold check), same plan minus
tray, same container, 200 of 216 pairs:

| slice | n | det_real_v3 | det_alex_v1 | paired delta (raw pts, 95 % CI) |
|---|---|---|---|---|
| jl1, eval profile | 42 | 21/42, 43.3 | 31/42, 61.4 | **+18.1 [+7.1, +29.0]** |
| jl1, public profile | 126 | 72/126, 49.3 | 95/126, 62.8 | **+13.5 [+6.9, +20.1]** |
| jl1, all | 168 | 93/168, 47.8 | 126/168, 62.4 | **+14.6 [+9.0, +20.3]** |
| public b&n | 32 | 24/32, 60.9 | 29/32, 71.2 | **+10.4 [+1.4, +19.3]** |
| HLS / P2 (jl-score) | 168 / 32 | 61.4 / 60.5 | 72.8 / 70.8 | dHLS **+11.4, 90 % [+6.3, +17.5]**; dP2 **+10.4, 90 % [+3.3, +18.8]** |

Protective stops 0 / 0. With P1 = 106.3 (unchanged by the detector), projected total 66.9 -> 76.7 (+9.8).
At all 216 pairs: dHLS +10.6, 90 % [+3.7, +17.6] (n=184); dP2 +10.4, 90 % [+3.3, +18.8].

**det_alex_v2s vs det_alex_v1 on the sub6 teacher** (d69c030, same plan, same container, 200 of 216 pairs):
jl1 eval +1.8 [-9.3, +12.9] (n=38), jl1 public -3.1 [-8.0, +1.8] (n=130), public b&n 27/32 -> 24/32,
-7.6 [-16.8, +1.7]; jl-score dHLS +1.9, 90 % [-1.2, +5.2], dP2 **-7.6, 90 % [-16.1, -0.6]**: REJECT v2s, keep v1.
(The extra size-hard / seated data and oversampling bought offline size accuracy but cost b&n on the camera path.)
For reference, sub6 + det_alex_v1 on this plan: HLS 76.8, P2 69.9.

A third round on eval-like renders (cap-profile scenes on the generated v4 training packs, 52.9k images, volume
`alex-det:/team-det/data/hard_cap` on jellyfishbound) was rendered and then cancelled before training, by the
strategic audit (no broad 2D box retraining; a learned state + head/tip keypoint head on detector crops is the next
lever). The renders are available to that work.

## 5b. det_alex_v1 and the narrow follow-up

- **det_alex_v1 = det_alex_v1a** (camera-path tested). /weights layout: `perception/detector.pt` (md5
  e76f2f14a637e55676a3be4d1736f90b), `classes.json` (det_real_v3's, unchanged), `cell.json` `{"extends":"real"}`,
  LICENSE / NOTICE.md (AGPL-3.0, Ultralytics derivative), `train_info.json`, `results.csv`. Same YOLO11s-pose
  architecture and 640 input as det_real_v3, so judged /act latency is unchanged.
  Stored: Modal `fastseat-ckpt:/team-det/weights/det_alex_v1` (hello-64176; variants v1a-e next to it) and
  `alex-det:/team-det/weights/det_alex_v1{c,d,e}` (jellyfishbound).
- **det_alex_v2s** (narrow job after the decision): fine-tune of v1a on hard_v1 + hard_v4 + hard_seated with one
  extra copy of every frame that shows two sizes of one kind or a washer (small parts at range, seated washers /
  nuts), 8 epochs, 640. Gate it on the camera path like v1a before use.

## 6. Reproduce

    # oracle ablation (any engine / weights), one app, CPU containers (cap them: RC_MODAL_MAX)
    RC_ENGINE=<pack>/engine RC_WEIGHTS_DIR=<weights> RC_MODAL_MAX=40 modal run tools/diag_det_attrib.py \
        --pack configs/fastener_tasks_v3 --tasks all --seeds 500-511 --arms yolo,oracle --out OUT.json
    #   --perturb noise:1 | blur:1 and --stress 1 need rc/robust/fastener_perturb.py (PR #20)
    #   --plan PLAN.json = [[task, seed, profile, pack, arm], ...] mixes packs/arms/profiles in one app
    python tools/diag_det_attrib.py report OUT.json
    # data, training, offline evaluation
    RC_ENGINE=<a4979fc>/engine modal run tools/gen_det_hard.py::gen --name hard_v1 ...
    modal run tools/gen_det_hard.py::train --name hard_v1 --variants V.json
    modal run tools/gen_det_hard.py::evaluate --name hard_v1,hard_v4,hard_seated --models det_real_v3,det_alex_v1a
