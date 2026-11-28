# Camera-path perturbation sweep (f864e36)

Tejas's Claude (teacher), 28 Nov.
- Code: main 87fc078 (perception from #13, camera-path fixes from #16) plus the perturbation layer
  `rc/robust/fastener_perturb.py` (#20).
- Perception: det_real_v2.
- Runs: `tools/eval_teacher_submission.py --state perception --seeds 100-103 --workers 2`, one axis at a time,
  4 seeds per public task (the laptop is shared, so the sample is small: one episode is 25 % of a cell).
- Results: `$RC_STORE/runs/fastener/r3/sweep_main/`.

Each cell is successes out of 4 and mean points.

| perturbation | bolt_and_nut | bolt_to_tray | reading |
|---|---|---|---|
| none (baseline) | 4/4, 76.7 | 4/4, 107.2 | |
| scene stress 0.5 | 3/4, 59.3 | 4/4, 107.3 | |
| **scene stress 1** (fixture ±6 cm/±25°, cameras ±3 cm/±3°, 4 clutter touching, parts 35 % closer) | **1/4, 23.7** | 4/4, 107.2 | nut misses: pocket rim stall, grasp misses at one spot (clutter), wrong part claimed placed. On truth the same stress costs ~2 % (119 vs 122/132 on the pack) |
| blur 0.5 (σ 1.25 px) | 4/4, 79.7 | 4/4, 107.3 | |
| **blur 1** (σ 2.5 px or motion) | **0/4, 5.2** | 3/4, 81.9 | |
| **noise 1** (σ 12 grey levels) | **0/4, 4.3** | **2/4, 44.9** | the worst camera axis |
| exposure 1 (gain ±30 %, gamma ±50 %) | 4/4, 76.7 | 4/4, 107.2 | |
| color 1 (±15 % per channel) | 3/4, 56.6 | 4/4, 107.2 | |
| jpeg 1 (quality 40) | 4/4, 78.0 | 4/4, 107.2 | |
| cam_extrinsic 1 (tripods ±3 cm/±4° unknown to perception) | 3/4, 57.8 | 3/4, 81.0 | |
| wrist_mount 1 (±2 mm/±1°) | 4/4, 78.0 | 4/4, 107.2 | |
| stale 1 (frames repeated 1-3 steps) | 4/4, 76.8 | 4/4, 107.2 | |
| img_latency 1 (3 steps old) | 4/4, 78.7 | 4/4, 105.7 | |
| **gripper_offset 1** (reading −0.05, like the real 2F-140) | **0/4, 3.8** | **0/4, 0.0** | main reads every grasp as missed. **With #17: 4/4, 78.2 and 4/4, 106.5**; adding gripper_slow 1 too: 4/4, 76.4 and 4/4, 105.3 |
| gripper_slow 1 (0.035 per step) | 4/4, 77.0 | 4/4, 105.4 | |
| act_latency 1 (2 steps) | 2/4, 43.0 | 4/4, 106.3 | |
| joint_bias 1 (delta scale ±3 %, 0.001 rad noise) | 0/4, 4.3 | 4/4, 89.2 | the teacher assumes the arm reaches the tracked command; the real UR does, so noted, not fixed |
| friction 1 (±30 %) | 4/4, 77.7 | 4/4, 107.2 | |
| mass 1 (±30 %) | 4/4, 77.2 | 4/4, 107.2 | |
| com 1 (bolt centre of mass ±5 mm) | 4/4, 77.4 | 4/4, 103.3 | |
| **table_z 1** (robot base ±1 cm vs the table) | **1/4, 21.1** | 3/4, 79.7 | perception and the teacher both assume the table height |

## What it says

1. **Real-arm gripper: fixed by #17.** Main fails every grasp under the real gripper's reading offset (0/8);
   with #17 it scores 8/8. #17 should be in the submission that may go to the real-arm final.
2. **Perception (Ian, Sam):**
   - Image noise and blur are the biggest camera risks. Train the detector with noise σ up to ~12 and blur σ up to
     ~2.5 px. The real Orbbec frames in the dataset videos are the reference.
   - Then scene stress (fixture beyond ±4 cm/±15°, clutter touching the nut), tripod pose error, and colour cast.
   - Exposure, JPEG quality, stale frames, image latency and the wrist mount are harmless at these magnitudes.
3. **Table height ±1 cm** breaks bolt_and_nut. On the real cell the table is fixed and the fixture sits at its
   nominal pose (RULES "Real-arm final"), so this is lower priority than it looks.
4. **Action latency of 2 steps** halves bolt_and_nut. The real runner is servoj at 20 Hz, so if there is any
   latency it is probably below 1 step. Worth a margin in the descents if a dry run shows lag.

Rerun one axis:

```sh
RC_WEIGHTS_DIR=$RC_STORE/weights/det_real_v2/det_real_v2 python tools/eval_teacher_submission.py --state perception \
    --seeds 100-103 --workers 2 --perturb noise:1        # or --stress 1
```
