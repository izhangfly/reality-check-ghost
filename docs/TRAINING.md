# Training: what to feed it, what to expect, what to change on the day

One entry point trains every backbone: `python -m rc.train.train` (programmatic LeRobot 0.7.0). The laptop
runs rehearsal-sized jobs; anything π0.5-sized goes to a cloud GPU through `rc/train/modal_app.py` or the
portal's job queue.

## What to feed it

A LeRobot v3 dataset (local folder) with this schema, written by `rc/data/factory.py`,
`rc/flywheel/sink.py` or `rc/train/toy_dataset.py`:

| Feature | Shape | Meaning |
|---|---|---|
| `observation.images.{overhead,left,right,wrist}` | 192×256×3 video | raw camera views |
| `observation.images.{overhead,left,right}_ghost` | 192×256×3 video | GHOST-painted views (same paint() as the judged policy) |
| `observation.state` | 20 | joint pos (6), joint vel (6), gripper opening, TCP xyz, TCP quat wxyz |
| `action` | 7 | absolute joint command after this step (6) + gripper command |
| `action_delta` | 7 | the clipped joint delta (6) + gripper command |
| `observation.stage` | 1 | progress-graph stage index (phase-head label) |
| `task` | text | instruction |

View sets: `--views ghost` (3 painted + raw wrist, the GHOST default), `--views raw` (ablation), `--views auto`
(every image key in the dataset), or `--image-keys a,b,c` for exact keys.

## Measured on this laptop (M2 Pro, 16 GB, MPS), 26 Nov

| Run | Speed | Peak process memory | Notes |
|---|---|---|---|
| ACT, batch 8, 4 views 256×192 | 3.5 steps/s after warm-up | — | loss 33 → 5.6 in 40 steps on toy data; first steps ~10 s (compile/warm-up) |
| SmolVLA (450M), batch 2, 4 views | 1.2 s/step | 2.6 GB RSS | base model cached under `$RC_STORE/hf`; ~20 min per 1,000 steps |
| Phase head (MLP) | seconds | small | CPU |
| Dataset writing | ~0.16 s per frame for 7 video streams | — | serial encoding; parallel encoding of 7 streams crashed once on 6 episodes |

| ACT, 60 cup-lift demos (2,807 frames), 4,000 steps | 3.5 steps/s alone, ~1.7 with SAM 3 running | — | 19 min alone; crashed at step 3,369 while SAM 3 shared the GPU (see below) |
| SAM 3 grounding (MPS fp16) | 9–12 s per full grounding, 15 ms per tracked step | ~4.3 GB | model load 30–70 s from the SD card |

So on the laptop: ACT students and phase heads freely; SmolVLA only for short runs (≤ 2,000 steps overnight);
π0.5 never (3.6B parameters, 14.5 GB in fp32).

**Everything on the SD card.** `tools/env.sh` puts datasets, checkpoints, the HF/torch/uv/pip caches, temp files
and logs (`$RC_LOGS`) under `RC_STORE`, and refuses to run if the card is missing. On Ian's Mac `.venv` is a
symlink to `$RC_STORE/venv` (1.5 GB) and `docs/papers` to `$RC_STORE/papers`. Never write to `~/.cache` or `/tmp`.

**One GPU job at a time on the laptop.** On 26 Nov, ACT training and a SAM 3 bench ran together: swap grew to
7.7 GB on an internal disk that was 99% full, and training died at step 3,369 with exit 120 (stdout flush
failed). Checkpoints every 1,000 steps saved the run. Run the SAM 3 bench or SAM 3 data painting only when
nothing is training, and keep ≥ 15 GB free on the internal disk (swap lives there, not on the SD card).

## Profiles (`--profile`)

`mac-smoke` (ACT 200 steps) · `mac-act` (ACT 4,000 steps, ~20 min) · `mac-smolvla-smoke` (30 steps) ·
`cloud-smolvla` (8,000 steps, batch 32) · `cloud-pi05` (6,000 steps, batch 16, bf16) · `cloud-pi05-lora`.
Profile values only fill flags you didn't set.

## What to expect

- ACT loss starts in the tens (KL + L1) and should be under 1 L1 within a few thousand steps on real data.
- SmolVLA/π0.5 flow-matching loss starts near 1 and should settle around 0.05–0.2.
- A falling loss says nothing about closed-loop success: the organisers' own ACT matched demos open-loop and
  failed closed-loop. Judge checkpoints only with the practice runner and the forecaster.

## If things change on the day

| Change | What to do |
|---|---|
| Different camera names (e.g. only `top`) | `--image-keys observation.images.top,...`; the policy config maps cameras in `config.json` |
| Official dataset uses other state/action keys | `TrainSpec(state_key=..., action_key=...)` |
| Actions should be deltas, not absolute | train on `action_delta` (`action_key="action_delta"`) and set the policy backend's `action_mode: delta` |
| No goal image in the real final | already covered: ghosts are synthesised from the instruction for ~30% of training frames |
| π0.5 tokenizer unavailable | train SmolVLA as the final model (`cloud-smolvla`, longer) |
| Laptop too slow | queue the job on the portal; any teammate with a Modal token runs `python -m rc.portal_client.cli worker --kinds train` |
