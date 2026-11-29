# pi05 overnight training matrix (Ian's Devin 2)

Direction set by @izhangfly 2026-11-28 ~21:25 UTC: pi0.5 is the main line,
scripted skills only for precision sub-motions, multiple H100s in parallel,
credits not a constraint, RSI loop overnight (train -> rollout -> correction
data -> retrain).

## Data

| source | what | where |
|---|---|---|
| `pi05-corpus-v1` | 72 teacher episodes, 12 hidden-shape probe tasks x seeds 0-5, truth-mode teacher (success-only), wrist/left/right 640x360 @20 Hz, action = absolute next joints+gripper | private release assets on this repo (parts <= 1.9 GB) |
| organisers' real demos | 90 eps, 22.4k frames, same schema; use cleaned selection only (51 fully sim-compatible eps; clamp/trim the rest per `audit_real_demos.py` output) | HF `w3joe/reality-check-dataset` — Modal can pull directly |

Schema contract (both sources already satisfy it): LeRobot v3, `observation.state`[7]
joints+gripper, `action`[7] absolute next joint positions+gripper, 3 cams
360x640, 20 fps, instruction per frame. Deployment converts absolutes to
deltas: `joint_delta = pred - tracked_q_cmd`.

## Job (ONE model, swarm of H100s — data-parallel, not a sweep)

`tools/pi05/modal_pi05_swarm.py` — torchrun + accelerate data-parallel
(lerobot 0.7.0 native). 16×H100 (2 nodes × 8, `@modal.clustered` + RDMA), per-rank batch 32 → effective 512,
20k steps in well under an hour; `gpus: 8` single-node fallback built in so a
rendezvous failure never costs the night. Data = merged corpus + cleaned real demos
(`--dataset.exclude_episodes` drops dirty ones; audit output in the release
notes). Config: chunk 50, lr 1e-5, warmup 500, save every 2500.

Queue shape (worker runs `tools/run_job.py`; module already allowed):

```
python -m rc.portal_client.cli queue-job --kind train --spec '{"module":"rc.train.train",
  "args":["--backbone","pi05","--dataset","/store/datasets/pi05_corpus_v1","--steps","20000",
          "--batch-size","32","--chunk-size","50","--augment","--out","pi05_mixed_v1"]}'
```

(`views`/`image_keys`: corpus cams are wrist/left/right — the official set, use
`--views raw` or `--image-keys` matching the dataset; `--views ghost` is for the
overhead/left/right ghost layout.)

## Staging (worker side, e.g. Ian's Mac)

```
gh release download pi05-corpus-v1 --repo izhangfly/reality-check-ghost --dir /tmp/pi05c
cat /tmp/pi05c/pi05_corpus_v1.tar.part_* > /tmp/pi05c/corpus.tar   # if split
tar xf /tmp/pi05c/corpus.tar -C /tmp/pi05c
modal volume put ghost-store /tmp/pi05c/pi05_corpus_merged datasets/pi05_corpus_v1
```

## RSI loop (after first checkpoint)

1. Roll out pi05 checkpoint in the local engine on the probe pack (cameras on).
2. For each failure: restart the episode, run pi05 until the failure state, then
   hand over to the truth-mode teacher and record the correction segment.
3. Merge corrections into the corpus; retrain from the previous checkpoint
   (`init_from`), not from base.

## Deployment packaging note (for the trained checkpoint)

The corpus cameras are keyed `observation.images.{wrist,left,right}` (not the
organizers' `base_0_rgb`/`left_wrist_0_rgb`/`right_wrist_0_rgb`). When packaging
a checkpoint into `/weights`, set in the policy config:

    model.camera_map = {
      "observation.images.wrist": "wrist",
      "observation.images.left":  "left",
      "observation.images.right": "right",
    }

Actions are ABSOLUTE joint targets + absolute gripper (delta_absolute_dims=[-1]
convention). Deployment emits joint_delta = pred - tracked_q_cmd (see
tools/pi05/correction_recorder.py for the reference conversion + 0.05 clip).

## Launch procedure (Astra-reviewed, 29 Nov 00:05)

1. Merge staged shards into one root: `merge_shards.py --in /store/lerobot/fastener_corpus_v1_a4979fc_shards/* --out /store/lerobot/fastener_corpus_merged` (CPU container; quantiles recomputed). Verify meta/info.json + stats q01/q99 + a video decodes.
2. Smoke run first: gpus:8, steps:50, save_freq:25 — must complete optimizer steps without error; then reload the checkpoint through rc/policy/backends/pi05.py (camera_map wrist/left/right) and confirm select_action returns finite actions on a recorded frame batch.
3. Round-1 real run spec:
   {"name":"pi05_r1","dataset_volume_path":"lerobot/fastener_corpus_merged","gpus":16,"gpu_type":"H200","steps":5000,"batch_per_gpu":32,"save_freq":500}
   Fallbacks: H100 if H200 allocation queues; gpus:8 if the cluster rendezvous fails.
4. Evaluate checkpoints 500/1000/2500/5000 on the probe pack via correction_recorder.py rollout mode before choosing a champion; RSI round 2 records corrections from the best checkpoint's failures (":correction" labels) and retrains with init_from.

Tokenizer: /store/hf/paligemma-tokenizer passed as policy.text_tokenizer_name (offline; gated upstream).
