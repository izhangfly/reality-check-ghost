# Small ACT on washer-on-bolt: Modal 8x H100 training + RSI loop

Side bet ordered by Ian on 29 Nov. Code only; datasets and checkpoints stay under `$RC_STORE/rsi/<name>/` and on
the `ghost-store` Modal volume. Nothing here ships in a submission (the teacher and stage labels read sim truth).

## Pieces

| File | What it does |
|---|---|
| `rc/train/modal_act.py` | Modal app `ghost-act`: one `H100:8` node, `accelerate launch --multi_gpu --num_processes=8`, pinned `lerobot==0.7.0` image. Dataset from `ghost-store`, checkpoint + `ghost_train_result.json` (with `val_loss`, `val_l1`) to `/store/runs/<name>/` |
| `rc/train/act_ddp_entry.py` | The per-rank entry: `rc.train.train.build_config` + small-ACT overrides (dim 256, 2 encoder / 1 decoder layers, chunk 16) + deterministic episode hold-out |
| `rc/train/act_val.py` | Teacher-forced loss on the held-out episodes |
| `tools/rsi_act.py` | The loop: `record`, `build`, `train` (local or Modal), `eval`, `mine`, `correct`, `loop` |

Data contract: `rc.data.import_episodes` output (LeRobot v3; `observation.images.{left,right,wrist}` 144x256,
`observation.state` 20-d, `action` = absolute joint target + gripper). The student is driven the same way:
`joint_delta = action[:6] - joint_command`, passed through the teacher's safety governor
(`rc.oracle.fastener_safety.govern`, 0.45 m/s flange cap).

## One round

1. **Demos** (round 0): `tools/teacher_fastener.py record` on `cov_washer_on_bolt` (pack `configs/fastener_tasks_v3`).
2. **Build**: archives of rounds 0..k are aggregated into one dataset (DAgger aggregation), clean teacher labels.
3. **Train**: round 0 from scratch; later rounds fine-tune the previous checkpoint (`--scratch` retrains on the aggregate).
4. **Evaluate**: the student drives fixed held-out seeds in the in-process engine. Each rollout gets the official
   score plus a privileged progress stage: `start -> lifted -> over_target -> placed`, the step it was reached,
   the closest washer-to-bolt distance, stalls and protective stops.
5. **Mine**: failures sorted hardest first (least advanced stage, then largest miss). Per failed seed:
   two DAgger hand-overs (the student drives to 15 steps before, and to half of, the step of its last stage; the
   teacher finishes from that state and only the teacher's part is recorded, kept only if it succeeds) and one
   DART-noise teacher demo of the same scene. A few fresh seeds are added each round.
6. **Correct**: run that plan -> round k+1 archives. Go to 2. `ledger.jsonl` gets one row per round.

## Commands

```sh
export RC_STORE=... RC_ENGINE=$RC_STORE/org/reality-check-practice/engine
python tools/rsi_act.py loop --name wob --rounds 3 --seeds 0-63 --where modal      # needs `modal token set`
python tools/rsi_act.py loop --name wob --rounds 2 --seeds 0-15 --where local --steps 300 --ft-steps 150   # CPU smoke

# training only, on an existing dataset on the volume
modal run --detach rc/train/modal_act.py --dataset lerobot/<dataset> --name act-wob-r0 --steps 4000
```

`batch_size` is per GPU (effective batch = 8 x 32 = 256); with a few thousand frames, 4000 steps is ~100+ epochs,
so check the held-out loss before raising it.

## Limits

- `TabletopCell` has no snapshot/restore, so a hand-over re-runs the student from step 0 to the hand-over step
  (deterministic per seed) instead of restoring a saved state.
- A correction archive starts mid-episode; the importer rebuilds the command baseline from the first measured
  joint position, which differs from the true command by the tracking error at hand-over.
- Evaluation loads torch before the GL context (the other order segfaults under GLFW).
