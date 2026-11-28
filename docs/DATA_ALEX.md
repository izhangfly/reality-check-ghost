# Alex's data, labels and models (private team share)

Everything Alex (@londrwus) generated or trained on Modal (workspace `hello-64176`, volumes `fastseat-data` and
`fastseat-ckpt`) during the build window, shared as **private release assets on this repo** (`alex-data-*`,
`alex-models-*`). Private repo => assets need a GitHub login with access; never re-host them publicly.

All sets were generated after the event start (Sat 28 Nov 11:00 UTC; the datagen guard refuses large pre-event
runs). All are **train-split** stand-in tasks from our own task generator (`fastseat.tasks`, master seed 0), never
the organiser's hidden tasks.

## Download and unpack

```bash
gh release download alex-data-pose_ne3 -R izhangfly/reality-check-ghost -D $RC_STORE/alex/dl
cd $RC_STORE/alex/dl && sha256sum -c pose_ne3.sha256          # every part is listed
cat pose_ne3.tar.part-* | tar -xf - -C $RC_STORE/alex          # -> $RC_STORE/alex/pose_ne3/...
```

Big sets are split into 1.9 GB parts (`NAME.tar.part-000`, `-001`, ...); concatenate them in order. Sets made of
several independent tars (`pose_wB-a/-b/-c`, `pose_wC_hard-a/-b`) each unpack on their own into the same tree.
Archives are plain (uncompressed) tar: the images are already JPEG.

## Inventory

Engine column: **ne** = public pack `8eda78f` (side cameras identical to the event packs f864e36 / a4979fc; the
**wrist camera differs**, because in f864e36+ the tool is clocked Rz(7pi/8) about tool0, so wrist images are rotated
relative to the event engine); **old** = pre-kickoff pack `742e99b` (old cell, old start pose, old textures: the
old-engine perception models were measured unusable on 8eda78f, recall 0.57, so treat these sets as pretraining
or augmentation only).

| Release / asset | What | Engine | Size | Count | Useful for |
|---|---|---|---|---|---|
| `alex-data-pose_ne3` / `pose_ne3` | perception labels, hard-weighted tasks, profiles public 0.4 / moderate 0.4 / eval 0.2, 20 % perturbations, 50 % FLUX textures, label frames 6-10 per episode + goal renders | ne | 7.51 GB | 3,000 eps (seeds 2206000-2208999), 81,117 imgs (77,250 train / 3,867 val), 119,169 wrist crops | detector / keypoint training (best set) |
| `alex-data-pose_ne1` / `pose_ne1` | as ne3, public profile only (the `train` profile did not exist in 8eda78f, so only 40 % of episodes survived) | ne | 3.10 GB | seeds 2200000-2202999, 33,411 imgs (31,575 / 1,836), 48,715 crops | detector training |
| `alex-models-detectors` / `det-ne` | `det-ne-b-cnxts2/out` (**best**: convnext_tiny stride 2, trained on ne1+ne3) and `det-ne-a-r34s2/out` (resnet34 s2): `export/{detector.json,detector.safetensors}`, `last.pt`, `summary.json`, `eval3d.json`, `bench.json`, `metrics.jsonl`, `train_log.jsonl` | ne | 1.26 GB | 2 models | perception on 8eda78f side cams; wrist needs re-check on f864e36+ |
| `alex-models-detectors` / `det-old-engine` | `det-v1-r34`, `det-v1f-r34`, `det-v2a2-r34`, `det-v2b-r34s2` (old best), `det-v3-cnxt` (`out/` without `last.pt`) | old | 0.85 GB | 5 models | warm starts only |
| `alex-models-detectors` / `submission-ours-v2` | our packed v2 submission bundle (repo + weights) | ne | 0.15 GB | 1 | reference / comparison |
| `alex-data-tasks` / `tasks-train` | task packs: `tasks/pack8eda78f` (new-engine train pack used by ne1/ne3), 16 `tasks/<hash>` builds (train, public_check, robustness, profiles, unseen_v2, fresh splits), `tasks/train`, `tune-tasks/*` | both | 0.07 GB | 160 train tasks per build | stand-in tasks, eval suites |
| `alex-data-tasks` / `tasks-heldout-EVAL-ONLY` | the `dev`, `holdout2` and `sealed` splits of the same builds | both | 0.02 GB | 45 dev / 40 sealed / holdout2 per build | **evaluation only: never train, tune or debug on these** |
| `alex-data-textures` / `textures` | `textures/bank-v1` (FLUX-generated table / floor / wall / background textures + sheets, used with p=0.5-0.7 in all label sets) and `datasets/flux_labels_v1` (small FLUX-restyled labelled set) | - | 0.6 GB | bank-v1 ~540 files | domain randomisation |
| `alex-data-pose_wA` / `pose_wA` | perception labels wave A (train profile 0.6 / public 0.4; `merged/` full copy omitted, use `index/`) | old | 3.73 GB | 1,800 eps (2000000-2001799), 44k imgs | pretraining |
| `alex-data-pose_wB` / `pose_wB-a,-b,-c` | wave B (uniform task mix, 70 % FLUX textures) | old | 24.07 GB | 11,000 eps (2010000-2020999), ~276k imgs | pretraining |
| `alex-data-pose_wC_hard` / `pose_wC_hard-a,-b` | wave C, hard-weighted task mix | old | 13.18 GB | 6,000 eps (2030000-2035999), ~150k imgs | pretraining |
| `alex-data-vla_v1` / `vla_v1` | LeRobot v3 dataset (`merged/`), privileged-expert demos, uniform task mix, 10 fps, 180x320 images, side + wrist + goal views, state q7ee, h264 video | old | 5.43 GB | 4,531 eps, 426,729 frames, 162 tasks | ACT / SmolVLA side track |
| `alex-data-vla_v2_hard` / `vla_v2_hard` | as vla_v1, hard-weighted mix | old | 4.17 GB | 3,161 eps, 326,092 frames | ACT / SmolVLA side track |
| `alex-data-index` | this file (`DATA_ALEX.md`), `inventory.json` (sizes, sha256 of every part), `leakage-manifests.tar.gz` (per-episode `manifest.jsonl` of every set: seed, task, profile, template), `fastseat-code-snapshot.tar.gz` (loader / label code, see below) | - | small | - | start here |

Total about 64 GB in 43 parts. Exact byte sizes and sha256 of every part: `inventory.json` in `alex-data-index`, and `<asset>.sha256` next to
each asset.

Not shared (and why): `merged/` full copies of pose_wA (duplicate of shards), VLA per-shard LeRobot dirs (duplicate
of `merged/`), VLA training runs `l6-*` (20-step plumbing / throughput checkpoints, no useful weights), smoke sets
(`l2_*`, `l3_smoke`, `l6_smoke2`), old packed submission bundles, HF / torch hub caches (public base models).
If you need any of them, ask Alex for Modal workspace access and mount `fastseat-data` / `fastseat-ckpt` directly.

## Label format (perception sets `pose_*`)

Each shard folder (`<set>/shards/NNNNN/`) is a self-contained YOLO-pose + JSONL + COCO root:

```
images/{train,val}/<frame_id>.jpg    640x360 JPEG; frame_id = <episode_id>_<step:04d>_<view>
labels/{train,val}/<frame_id>.txt    YOLO-pose, OUR schema: 14 classes, kpt_shape [14, 3]
labels.jsonl                         one row per image: camera (K, OpenCV T_cam_world 4x4, MuJoCo pose), instances
                                     (class, material, pose label, flags goal/decoy/clutter/in_hand, 3D pos + quat
                                     wxyz, visible + amodal bbox, visible_px, named keypoints [u, v, vis, depth],
                                     kpts_world), robot keypoints, task, instruction, profile, perturbation, textures
crops/{train,val}/*.jpg + crops.jsonl  128x128 wrist crops around parts and seats (material / pose / nut-yaw heads)
coco_{train,val}.json, classes.json, data.yaml, meta.json, manifest.jsonl (episodes), run_stats.json
```

`<set>/merged/` (ne1, ne3) and `<set>/index/` (wA, wB, wC) are index-only: one `labels.jsonl` / `crops.jsonl` /
COCO / `data.yaml` over all shards with paths `../shards/NNNNN/...`, so unpack the whole set before using them.
Train/val split is per episode (`split` field), val about 5 %.

Views: `left`, `right`, `wrist` (the step-0 and label frames), extra wrist close-ups (`wrist_clutter*`,
`wrist_seat_*`), and goal-scene renders `goalv3_{left,right,wrist}` (`goal_scene: true`).

Classes = the organiser names in the organiser order (`bolt_m16x50 ... washer_m33, fixture`, ids 0-13). Our
keypoints (see `fastseat/datagen/labels.py` docstring):

- bolt: head (head mid-height), under_head, tip, centre (body origin), head_flat
- nut: centre, top, flat (canonical outward flat normal), corner
- washer: centre, top, rim, rim90
- fixture: 6 seat centres (bore_m16, bore_m24, bore_m30, hex_m24, hex_m30, hex_m36), 4 block-top corners,
  4 tray inner corners

Visibility: 0 outside the image, 1 in frame but occluded (depth test), 2 visible. Pixel convention: continuous,
principal point (W/2, H/2), the same as `rc/sim/tabletop_env.py` `project()`.

### Convert to the organiser schema for tools/train_det.py

`tools/alex_labels_to_yolo.py` re-projects the organiser's 6 keypoints exactly from the stored 3D poses and
cameras (reprojection check on a ne3 shard: median 0.0005 px, max 0.003 px against our own keypoints):

```bash
python tools/alex_labels_to_yolo.py --src $RC_STORE/alex/pose_ne3 --out $RC_STORE/det/alex_ne3 \
    --classes $RC_STORE/weights/w3joe_perception/perception/classes.json
python tools/train_det.py --data $RC_STORE/det/alex_ne3 --epochs 5 --out $RC_STORE/weights/det_alex_ne3
```

Options: `--views left,right` (e.g. side cameras only, which match the event engine exactly), `--skip-goal`,
`--plain-only` (drop frames rendered with FLUX textures), `--schema ours` (keep our 14 keypoints), `--copy`
(copy instead of symlink), `--min-px 40`. Visibility of the converted points is approximate (no masks are stored):
2 when inside the visible box and our own depth test agrees, else 1.

Engine caveat for f864e36 / a4979fc: side cameras and parts are identical to 8eda78f, so `left` / `right` frames are
directly usable. Wrist frames come from the unclocked tool mount (8eda78f); in the event engine the wrist view is
rotated about the tool axis by 7pi/8, so either regenerate wrist frames on the event engine or use wrist frames with
rotation augmentation only.

## Models

`det-ne-b-cnxts2` (best): fastseat CenterNet-style multi-keypoint detector, convnext_tiny stride 2, 4,500 steps x 192
on H100:4, warm-started from the old-engine det-v3-cnxt, trained on ne1 + ne3. Val (1,500 new-engine images): mAP50
0.977, mAP50:95 0.837, keypoint median px nut 0.39 / bolt 0.52 / washer 0.30 / fixture 0.30. 3D (eval3d, 600 frames,
true cameras): part position median 0.74 mm / p95 5.3 mm, bolt axis 1.36 deg, recall 0.968, misclassified 2.4 %.
Latency 11.3 ms median for 3 views 384x640 on RTX-PRO-6000. 15 classes (the 14 above + `robot` keypoints for side
camera self-calibration). Not an ultralytics model: load it with our code:

```bash
tar -xzf fastseat-code-snapshot.tar.gz        # from alex-data-index; needs torch, timm, safetensors, numpy, opencv
cd fastseat-code && python -c "
from fastseat.perception.detector.infer import load_detector
det = load_detector('$RC_STORE/alex/det-ne-b-cnxts2/out/export', device='cuda')   # or 'cpu'
print(det.cfg.classes)"
# det.detect({'left': img_rgb, 'right': ..., 'wrist': ...}) -> {cam: [Detection(cls, score, bbox, keypoints, kpt_conf, ...)]}
```

The code snapshot (`fastseat-code-snapshot.tar.gz`, fastseat commit 6c7a0f6) holds `fastseat/perception`
(detector model / train / infer / eval3d), `fastseat/datagen` (label writer, LeRobot writer, rollout) and
`configs/datagen` (task weights), plus our datagen / perception / learn notes.

## VLA sets (`vla_*`)

LeRobot v3 (`merged/meta/info.json`, `data/chunk-000/*.parquet`, `videos/observation.images.*`), repo ids
`fastseat/vla_v1` and `fastseat/vla_v2_hard`, plus a `merged/fastseat/` side table (per-frame privileged state
`frames.parquet`, `parts.parquet`, `episodes.jsonl`). Only successful expert episodes are kept (98.5-98.8 %). Old
engine: re-render on the event engine before trusting a policy trained on them.
