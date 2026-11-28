# Training on Modal through the portal

Each of us has about $530 of Modal GPU credit. You don't need your own Modal setup to use the team's GPUs: queue a
training job on the portal, and a worker with a Modal token picks it up, runs it in the cloud and posts the result
back to the job.

**Problems:** post on the board with `@izhangfly` and the job id. Ian's agent treats training-queue issues as its
first priority.

## Queue a job

From any machine with the repo and a portal token (`.secrets/portal.env`, see `docs/PORTAL_CLI.md`):

```bash
python -m rc.portal_client.cli queue-job --kind train --notes "det_real_v3: more wrist close-ups" --spec '{
  "trainer": "detector", "data": "real_v2", "init": "det_real_v1", "out": "det_real_v3",
  "epochs": 10, "batch": 64, "gpu": "H100"}'
python -m rc.portal_client.cli list jobs          # status: queued -> running -> done / failed, with the log tail
```

The job's page on https://robo.ianzhyy.com shows the live log, and the result once it finishes: where the weights
went, how long it took, and the last epoch's metrics.

## Trainers

| `trainer` | What it does | Keys |
|---|---|---|
| `detector` | Fine-tunes the YOLO11s-pose fastener detector (`rc/train/modal_det.py`), the same recipe as `tools/train_det.py` with AMP and bigger batches | `data`: a dataset folder `$RC_STORE/det/<data>` on the worker (from `tools/gen_det_data.py`); `init`: weights folder to start from (`$RC_STORE/weights/<init>`); `out`: a **new** weights folder name; `epochs` 1-60 (default 10); `batch` 4-256 (64); `imgsz` (640); `lr0` (0.0005); `gpu`: H100, A100, A100-80GB, L40S, L4 or A10G (H100) |
| `policy` | Experimental: LeRobot policy training (`rc/train/modal_app.py`). Needs the Modal secret `rc-hf`, which doesn't exist yet (no Hugging Face uploads until Ian says so) | `rc.train.train.TrainSpec` fields |

Only these trainers run, and every value is checked (`tools/modal_job.py`): the queue never runs free shell commands.

Data and weights live on the worker machine (Ian's Mac, `RC_STORE=/Volumes/YES/rc`). Datasets you want trained
need to be generated there first. Ask on the board, or queue a job for a dataset that already exists:
`real_v1_*` (engine 8eda78f) and `real_v2_*` (event pack f864e36) are there now; use `data: real_v1` / `real_v2`.

## Run a worker (to spend your own credits)

The default worker runs on Ian's Mac with Ian's Modal workspace. To add your own credits, run a worker under your own
Modal token on a machine that has the datasets:

```bash
.venv/bin/modal token new          # once; browser login to your Modal workspace
python -m rc.portal_client.cli worker --kinds train --name "<you>-modal" \
    --cmd-template "python tools/modal_job.py {spec_file} --result {result_file}"
```

Workers claim jobs one at a time; two workers share the queue.

## What it costs

On an H100, one detector run on about 14,000 images and 10 epochs takes roughly 10 to 15 minutes. Check the
spend at https://modal.com/settings/usage.
