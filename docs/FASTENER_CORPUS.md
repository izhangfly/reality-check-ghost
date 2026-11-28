# Fastener teacher corpus v1

Reproducible recipe for a large, balanced fastener imitation-learning corpus on the event engine **f864e36**.
It uses the privileged teacher only as a data generator; it changes no teacher, perception, evaluation or
submission code.

Non-duplication check (board, 28 Nov about 14:30): Tejas's `episodes_v1` / `episodes_v1_noise` are about 200
old-engine demos and should not be used on f864e36; the `real_v*` folders are detector image datasets, not policy
episodes. Ian's parallel agent reported a first f864e36 public tranche (50 clean + 40 noise episodes, no failed
seeds) and a hidden-pack tranche running on seeds 0-4. This recipe is the larger second tranche, not a duplicate:
it uses disjoint seeds 10000+ and is intended to be combined with those earlier tranches at import/training time.
Before starting generation, check the board again and shift `seed_base` if another agent has claimed these ranges.

## Recipe

`configs/fastener_corpus_v1.json` pins the task list, variants, noise levels and seed bases. The mix is balanced
within each group, not 50/50 public/hidden: the public tasks are already overrepresented in the organiser demo set,
while the real hidden tasks carry most of the score. The stand-in pack is coverage data, not organiser hidden-task
content.

| Group | Tasks | Episodes per task | Episodes | Share |
|---|---:|---:|---:|---:|
| Public | 2 | 96 | 192 | 17.0% |
| Stand-in hidden pack | 26 | 36 | 936 | 83.0% |
| **Total** | **28** | — | **1,128 attempted** | **100%** |

| Batch | Episodes/task | Seeds (same range for every task in the group) | Episodes | Noise |
|---|---:|---|---:|---|
| `public__clean` | 48 | `10000-10047` | 96 | none |
| `public__dart_mild` | 32 | `20000-20031` | 64 | std 0.005 rad, burst probability 0.02/step |
| `public__dart_strong` | 16 | `30000-30015` | 32 | std 0.010 rad, burst probability 0.03/step |
| `standin_hidden__clean` | 16 | `11000-11015` | 416 | none |
| `standin_hidden__dart_mild` | 12 | `21000-21011` | 312 | std 0.005 rad, burst probability 0.02/step |
| `standin_hidden__dart_strong` | 8 | `31000-31007` | 208 | std 0.010 rad, burst probability 0.03/step |

Variant totals: **512 clean**, **376 mild DART**, **240 strong DART** episodes attempted. The same seed is reused
across tasks inside a batch deliberately: it pairs background/fixture nuisance draws across different instructions
and keeps the teacher CLI efficient. Seeds do not overlap across batches.

The noise is the teacher's existing free-space DART perturbation (`noise_burst=6`); fine descent/insert/release
phases are not perturbed. Recovery behaviour is therefore demonstrated closed-loop from the states the noise creates.

## Expected size and time

The exact number of archives is the number of successful teacher episodes; failed episodes are dropped by
`TarRecorder`. Current truth-teacher public and pack success rates are near-perfect, but there is no measured
success rate yet for these exact DART settings, so treat **1,128 as attempts, not guaranteed archives**. The driver
reports exact successes/failures in `generation_summary.json`.

Using the step model in the recipe (about 411k imported frames, including a noise-recovery step factor):

| Artifact | Planning estimate |
|---|---:|
| Raw episode tars, JPEG quality 92, three 640x360 cameras | **57.6-69.9 GB** |
| Imported LeRobot v3 dataset, three 144x256 video streams | **2.5-6.2 GB** |
| Both retained | **60.1-76.1 GB** |

These are decimal GB planning estimates. The raw-tar range is calibrated by schema-v3 smoke runs at about
149 KB/frame; the LeRobot range remains a compression model until the teacher-label importer lands. On this Linux
VM, a four-episode `bolt_to_tray` batch recorded 395 frames in 80 s with 2 workers (about 2.5 teacher frames/s per
worker, including rendering and JPEG writing). At that rate the full corpus is roughly **15 h** with 3 workers;
the team Mac may differ, so measure one batch before committing the machine. Use at most 3 workers on that machine.
Raw tars can be deleted after a verified LeRobot import if space is tight; keep `corpus_plan.json`,
`generation_summary.json` and `corpus_audit.json` as provenance.

## Generate

```bash
. tools/env.sh
python tools/gen_fastener_corpus.py plan --root "$RC_STORE/teacher/fastener_corpus_v1"

RC_MAX_WORKERS=3 python tools/gen_fastener_corpus.py generate \
  --root "$RC_STORE/teacher/fastener_corpus_v1" \
  --workers 3 \
  --engine "${RC_ENGINE:-$RC_STORE/org/reality-check-contestants/engine}"
```

Point `--engine` at the event pack's `engine/` folder. The recipe expects f864e36: the 7pi/8 tool mount, grey PLA
parts and rotated wrist camera. The driver validates that the path contains `rc_engine/`; the engine version is
still the operator's responsibility because the pack does not expose a stable version file.

Useful variants:

```bash
# Exact commands without running them; no engine needed:
python tools/gen_fastener_corpus.py generate --root /tmp/fastener-corpus-plan --dry-run

# Only one batch, group or variant:
python tools/gen_fastener_corpus.py generate --root "$RC_STORE/teacher/fastener_corpus_v1" \
  --only standin_hidden__dart_strong --workers 3

# Rerun even batches whose logs show every episode was already attempted:
python tools/gen_fastener_corpus.py generate --root "$RC_STORE/teacher/fastener_corpus_v1" --force
```

Output layout:

```text
$RC_STORE/teacher/fastener_corpus_v1/
  corpus_plan.json           # pinned tasks, seeds, commands, counts, storage estimates
  generation_summary.json    # per-batch return codes, reported successes/failures, archive counts
  corpus_audit.json          # actual per-task/variant archive balance, steps and bytes
  logs/*.log                 # teacher_fastener stdout for each batch
  logs/*.json                # batch input fingerprint used for safe resume
  episodes/<task>/<seed>.tar # successful episodes only
  superseded/<batch>/<task>/<seed>.tar # prior successful archives replaced by failed force/rerun attempts
```

Every tar's `metadata.json` already records task, seed, success, score, instruction, noise settings, goal schema,
engine path and repo commit. Schema-v3 archives also carry `goal/wrist.jpg`, `goal/left.jpg` and `goal/right.jpg`;
the importer can add those features without regenerating episodes. `corpus_plan.json` is the batch-level provenance.
A rerun skips a batch only when its log reports every planned episode without recording errors and its fingerprint
matches the current tasks, seeds, pack and noise settings. Ordinary task failures count as completed attempts;
recording exceptions are retried. Use `--force` after a teacher fix when you intentionally want fresh demos.
Use a repo commit that includes the camera-path recovery teacher (PR #16 or later), because those behaviours
produce better recovery data. Re-audit without regenerating:

```bash
python tools/gen_fastener_corpus.py audit --root "$RC_STORE/teacher/fastener_corpus_v1"
```

## Import to LeRobot v3

Preferred, once the parallel importer patch adds teacher-label support:

```bash
python -m rc.data.import_episodes \
  --src "$RC_STORE/teacher/fastener_corpus_v1/episodes" \
  --out fastener_corpus_v1 \
  --workers 3 \
  --action-source teacher
```

`--action-source teacher` is important for the DART batches: states are the noisy states actually visited, while
labels are the teacher's clean recovery actions (`action_teacher.npy`). The current importer's fallback command is:

```bash
python -m rc.data.import_episodes \
  --src "$RC_STORE/teacher/fastener_corpus_v1/episodes" \
  --out fastener_corpus_v1_applied \
  --workers 3
```

That fallback imports the applied noisy actions (`action.npy`) and is **not** the intended recovery-label dataset.
Use it only for an applied-action control ablation, under the different output name shown above.

The imported root is `$RC_STORE/lerobot/fastener_corpus_v1` unless `--out` is absolute. Training/uploading is outside
this milestone; coordinate the dataset root and any Modal job on the board before queueing GPU work.
