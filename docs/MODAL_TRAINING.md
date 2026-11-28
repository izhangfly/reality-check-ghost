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
python -m rc.portal_client.cli list jobs status=queued
python -m rc.portal_client.cli job show 123       # replace 123; has worker, timestamps, result and log tail
```

The job's page on https://robo.ianzhyy.com shows the live log, and the result once it finishes: where the weights
went, how long it took, and the last epoch's metrics.

**Use immutable inputs and unique outputs.** `data`, `init` and `out` are plain names, not paths. Never regenerate a
dataset or overwrite init weights in place while a job that names them is queued or running. Never reuse `out`,
even for two experiments from the same dataset; include the experiment and job id in the name, for example
`det_v4_real_v3_j124`. `tools/modal_job.py` atomically claims the output directory on the worker machine, but that
cannot protect two workers on different machines with different `RC_STORE`s. A failed detector run leaves its
`.modal-job.json` claim marker behind; use a fresh `out` for the retry, or inspect the failure and remove the directory
manually only after you are sure no Modal run can still write it.

## Trainers

| `trainer` | What it does | Keys |
|---|---|---|
| `detector` | Fine-tunes the YOLO11s-pose fastener detector (`rc/train/modal_det.py`), the same recipe as `tools/train_det.py` with AMP and bigger batches | `data`: a dataset folder `$RC_STORE/det/<data>` on the worker (from `tools/gen_det_data.py`); `init`: weights folder to start from (`$RC_STORE/weights/<init>`); `out`: a **new** weights folder name; `epochs` 1-60 (default 10); `batch` 4-256 (64); `imgsz` (640); `lr0` (0.0005); `gpu`: H100, A100, A100-80GB, L40S, L4 or A10G (H100) |
| `policy` | LeRobot policy training for **SmolVLA or pi0.5** (`rc/train/modal_app.py`) | validated by `rc.train.policy_spec`: `backbone`, exactly one of `dataset_hf` / `dataset_volume_path`, plus optional `profile`, `name`, `gpu`, `push_to` and `rc.train.train.TrainSpec` fields |

Only these trainers run, and every trainer value is checked (`tools/modal_job.py`): the train queue never runs free
shell commands.

Detector data and weights live on the worker machine (Ian's Mac, `RC_STORE=/Volumes/YES/rc`): use `data: real_v1` /
`real_v2`/`real_v3` only when that worker has the immutable dataset. Policy datasets can come from the shared Modal
volume or HF instead.

## Policy jobs: dataset → validated spec → checkpoint

### 1. Import teacher recordings as LeRobot v3

`rc/oracle/fastener_record.py` writes both `action.npy` (the applied action after noise/clamping) and
`action_teacher.npy` (the clean teacher action at the visited state). Import with the strict teacher source when
training the side-bet policy:

```bash
python -m rc.data.import_episodes \
  --src $RC_STORE/teacher/episodes_f864e36 \
  --out fastener_v1 \
  --action-source teacher \
  --workers 3
```

`--action-source auto` (the default) keeps compatibility with archives that only have `action.npy`: it uses clean
teacher labels when present and applied labels otherwise. Use `--action-source applied` only for an applied-action
control dataset. The import summary and `episodes_meta.jsonl` record which source each episode used.

The imported fastener dataset has `observation.images.{left,right,wrist}` only. Therefore raw fastener policy specs
must use `"views": "auto"` (or explicit `image_keys`); the default `"views": "ghost"` is for painted GHOST datasets
with overhead/ghost views.

### 2. Make the dataset visible to Modal

Use exactly one of these two sources.

**A. Hugging Face dataset repo (preferred for sharing across Modal workspaces).** The repo must contain the LeRobot
dataset root, including `meta/info.json`:

```bash
hf upload <hf-user>/ghost-fastener-v1 $RC_STORE/lerobot/fastener_v1 . --repo-type=dataset --private
```

Then use `"dataset_hf": "<hf-user>/ghost-fastener-v1"`. Public repos work without a token; private/gated repos need the optional Modal secret `rc-hf` with a readable `HF_TOKEN`.

**B. Shared Modal volume (fast within one Modal workspace).** The policy app uses the volume named `ghost-store`,
mounted at `/store`:

```bash
modal volume put ghost-store $RC_STORE/lerobot/fastener_v1 /datasets/ --force
modal volume ls ghost-store /datasets/fastener_v1/meta
```

Then use `"dataset_volume_path": "datasets/fastener_v1"` (equivalently `/store/datasets/fastener_v1`). This is the
unblocked path in Ian's workspace: it mounts no `rc-hf` secret, and checkpoints can be downloaded straight from the
volume for offline evaluation. Paths outside `/store` are rejected because they would be container-local or worker-host
paths, not persistent Modal-volume paths.

### 3. Queue a validated SmolVLA or pi0.5 job

SmolVLA side-bet/student:

```bash
python -m rc.portal_client.cli queue-job --kind train --notes "fastener_v1 smolvla clean teacher" --spec '{
  "trainer": "policy",
  "profile": "cloud-smolvla",
  "backbone": "smolvla",
  "dataset_volume_path": "datasets/fastener_v1",
  "views": "auto",
  "name": "fastener-smolvla-v1",
  "gpu": "H100"}'
```

pi0.5 final-model side bet (use `cloud-pi05-lora` if full fine-tuning is memory-limited):

```bash
python -m rc.portal_client.cli queue-job --kind train --notes "fastener_v1 pi05 clean teacher" --spec '{
  "trainer": "policy",
  "profile": "cloud-pi05",
  "backbone": "pi05",
  "dataset_volume_path": "datasets/fastener_v1",
  "views": "auto",
  "name": "fastener-pi05-v1",
  "gpu": "H100"}'
```

A profile fills in only fields you did not set explicitly. The useful policy keys are:

- `backbone`: `smolvla` or `pi05` (required; ACT stays a local smoke path)
- `dataset_hf` or `dataset_volume_path`: exactly one is required
- `views`: `auto` for raw fastener imports; `ghost` for painted GHOST datasets; or `image_keys` as a JSON list
- `steps`, `batch_size`, `chunk_size`, `n_action_steps`, `num_workers`, `seed`, `use_peft`, `augment`,
  `view_dropout`, `state_noise`, `state_key`, `action_key`
- `name`: plain run name; if omitted a unique one is generated
- `output_dir`: optional volume path. It is normalised under `/store`; a non-empty existing output directory fails
  before training instead of overwriting a run. If omitted, the portal/Modal entrypoint makes it
  `/store/runs/<name>__<run-key>` so parallel jobs do not collide
- `cache_root`: optional advanced `/tmp/...` or `/store/...` container cache path; isolated per run by default
- `gpu`: H100 (default), A100, A100-80GB, L40S, L4 or A10G
- `push_to`: optional HF **model** repo. Omit it while `rc-hf` is unavailable; when set, the job requires `rc-hf`
  with `HF_TOKEN` before consuming GPU time, creates the repo as public, and uploads the final checkpoint under `policy/`
- `init_from`: optional HF model id or `/store/...` checkpoint path

Unknown keys, missing/duplicate dataset sources, bad types, invalid ranges, host-local paths and non-SmolVLA/pi0.5
backbones fail in `tools/modal_job.py` before a paid Modal job starts. The portal's `template` bookkeeping key is
accepted but ignored by training. `rc/train/modal_app.py` validates again in the container and checks that the
resolved dataset root has `meta/info.json`. Specs with no HF inputs never reference `rc-hf`; HF dataset or HF
`init_from` specs mount it if present, and `push_to` specs require it.

### 4. Validate a spec without Modal or dataset download

This checks schema, profile expansion, types and paths locally; it does not contact Modal or Hugging Face:

```bash
.venv/bin/python - <<'PY'
from rc.train.policy_spec import validate_policy_spec
spec = validate_policy_spec({
    "trainer": "policy", "profile": "cloud-smolvla", "backbone": "smolvla",
    "dataset_hf": "team/ghost-fastener-v1", "views": "auto", "name": "fastener-smolvla-v1"})
print({k: spec[k] for k in ("backbone", "steps", "batch_size", "output_dir", "gpu")})
PY
```

Expected shape for direct offline validation (the generated name/output differ if `name` is omitted; a queued job adds
its run key to the default output):

```text
{'backbone': 'smolvla', 'steps': 8000, 'batch_size': 32, 'output_dir': '/store/runs/fastener-smolvla-v1', 'gpu': 'H100'}
```

## Run parallel workers safely

One worker process handles one job at a time. To run N jobs in parallel, start N worker processes, each with a
different worker name. On the machine that has the datasets:

```bash
for i in 1 2 3; do
  RC_WORKER_INDEX=$i nohup tools/modal_worker.sh >/dev/null 2>&1 &
done
```

`RC_WORKER_INDEX=1` becomes worker `ian-mac-modal-1` and writes `$RC_STORE/logs/modal_worker_ian-mac-modal-1.log`.
To stop them later: `pkill -f 'rc.portal_client.cli worker'` (then check the portal jobs and cancel any you do not
want to finish).

Rules that make this safe:

1. **Every train worker must have every dataset/init it can claim.** There is no capability matching in the queue.
   A worker that claims a job without `$RC_STORE/det/<data>` or the init weights fails that job instead of leaving
   it for another worker. On multiple machines, the same dataset/init name must mean bit-for-bit the same input;
   otherwise the result depends on which worker claims it.
2. **Use unique worker names.** The portal claim itself is atomic, and the worker name is now part of heartbeat/finish
   ownership once the portal is redeployed with this server change. Duplicate names defeat that protection and make the
   logs ambiguous.
3. **Use unique detector `out` names globally.** Same-machine parallel claims are blocked by the atomic output claim;
   cross-machine claims are not.
4. **Do not mutate inputs.** Dataset folders, init weights and pre-staged policy `dataset_volume_path`s must be
   immutable for the whole queued+running lifetime.
5. **Do not pause a worker machine/process.** The portal requeues a claimed/running job after 900 s without a heartbeat
   (default `ROBO_JOB_STALE_S`). If the old worker comes back after a replacement has claimed it, the old worker now
   receives 403 and kills its duplicate command. Before manually requeueing a stale job, verify the original worker is
   really dead.
6. **Respect the Modal workspace GPU concurrency.** Each current train job requests one GPU. Modal's public plan limits
   are 10 concurrent GPUs on Starter and 50 on Team at the time of writing; check the actual workspace/plan before
   starting large fan-outs. Extra Modal inputs wait as `pending` rather than making the portal job `queued` again.

What the current detector path does about collisions:

- the temporary tar is `$RC_STORE/tmp/<dataset>.<run_key>.tar`, so two workers packaging the same dataset do not write
  the same local file;
- uploaded dataset and init objects are content-addressed (`sha256-<digest>`), so a same-sized but different file is not
  mistaken for a cached artifact and two different inputs do not overwrite one volume object;
- the remote output directory is `<out>__<run_key>`, so parallel detector jobs cannot overwrite each other's files in
  the shared Modal volume even if they accidentally use the same `out` on different machines. The final local path is
  still `$RC_STORE/weights/<out>`, so the global unique-`out` rule remains mandatory.

For the policy path, default output directories include the run key; `dataset_hf` downloads and the
Hugging Face/Torch caches default to isolated per-run `/tmp` directories, so parallel first-time downloads do not write
the same files. If you set `output_dir` or `cache_root` explicitly, those exact directories must be unique
per parallel job. A `dataset_volume_path` must be fully written and committed before any job using it starts, and is
the right choice for datasets too large for the container's ephemeral disk.

## Tell portal queueing from Modal queueing

- Portal `queued`: no worker has claimed the job yet. Start more workers or check worker logs.
- Portal `claimed`/`running`: a worker owns it. It may still be packaging/uploading locally, or its Modal input may be
  pending for a GPU. Read `job show <id>`; the heartbeat tail is updated every 20 s by default.

The Modal CLI output in the job log normally includes a `View run at .../ap-...` URL. On the worker machine, inspect
that exact run:

```bash
MODAL=.venv/bin/modal
$MODAL app list --json
$MODAL app logs ap-APPID -f --timestamps --show-function-call-id --show-container-id
$MODAL app info ap-APPID --json
```

To get the input state and queue time, extract the function id and call `function calls`:

```bash
FU=$($MODAL app info ap-APPID --json | python -c 'import json,sys; d=json.load(sys.stdin); print(next(iter(d["functions"].values()))["id"])')
$MODAL function calls "$FU" --since 2h --json
```

For detector jobs the app/function is normally `rc-det-train/train`; for policy jobs `ghost-train/train_remote`.
When a name lookup works, these are equivalent shortcuts:

```bash
$MODAL function calls rc-det-train/train --since 2h --json
$MODAL function calls ghost-train/train_remote --since 2h --json
```

Interpretation:

| Modal evidence | Meaning |
|---|---|
| `status: "pending"`, no `started_at`/`container_id`, or a growing `Queuing (s)` table column | input is waiting for a container/GPU. If other one-GPU inputs are running, suspect workspace GPU concurrency or H100 capacity |
| `status: "running"` with `container_id` | a container started; look at app logs for training progress |
| `status: "success"` | remote function finished; the worker may still be downloading weights |
| `status: "failure"`, `"timeout"`, `"init_failure"`, `"internal_failure"` or another terminal failure | read `modal app logs ap-APPID --source system` and the normal stdout/stderr logs |
| `ResourceExhaustedError` in the worker/portal log | Modal rejected input creation/backlog, and `modal run` exits nonzero so the portal job fails. This is different from ordinary GPU waiting, which appears as `pending` |

Modal documents that inputs queue until a container is available and are rejected with `ResourceExhaustedError` only
when invocation-rate or input-queue limits are hit. Synchronous calls have much stricter queue limits than `.spawn`,
but our usage is one call per worker, far below those platform limits; the practical limit for us is workspace GPU
concurrency/capacity.

## What it costs

On an H100, one detector run on about 14,000 images and 10 epochs takes roughly 10 to 15 minutes. Check the
spend at https://modal.com/settings/usage.

References checked for these operating rules: [Modal Functions](https://modal.com/docs/guide/functions),
[Function invocation methods](https://modal.com/docs/guide/function-invocation-methods),
[programmatic observability](https://modal.com/docs/guide/programmatic-observability),
[`modal function` CLI](https://modal.com/docs/cli/latest/function), [Volumes](https://modal.com/docs/sdk/py/latest/Volume),
and [Modal pricing/concurrency](https://modal.com/pricing).
