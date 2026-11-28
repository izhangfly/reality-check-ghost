# Submit runbook

Owner: Alex (@londrwus). Every leaderboard submission goes through the champion gate first. Submit only on
`CHAMPION GATE: GO`. The gate tests exactly what the judge will fetch: the public GitHub commit and the public
Hugging Face snapshot, both pinned to 40-character shas, on the latest published pack, inside the pinned
judged policy image.

Why: judged run #31 scored 0 on every task because the pack had been republished and our checks ran on a
stale pack with our own sim adapter. The a4979fc safety box (contestants/SAFETY.md) turns an unsafe motion into
a `protective_stop`, which ends the rep. The gate catches both.

## 0. Prerequisites (once per machine)

- Python 3.12 with `modal` (>= 1.6), `huggingface_hub` and `httpx`. On the GPU box use the venv that has
  them and set `MODAL_BIN` if `modal` on PATH is older than 1.6 (an old client fails with VersionError).
- `modal token` for the workspace that pays (Alex's; `MODAL_PROFILE=<profile>` picks another). One gate run is
  10 RTX PRO 6000 containers in parallel (one per task), 30 to 120 s each inside the container, about $1.2. A
  workspace has 10 GPUs: when other jobs hold them the slices queue (never a fallback GPU), and a slice not done
  after `--collect-timeout-s` (5400) is cancelled (NO-GO). Run gates on a workspace with free GPUs.
- `git` on PATH. No GitHub or HF token is needed, and none is used: the gate fetches anonymously, so a
  private repo or a gated model fails here as it would at submit.

## 1. Build and publish the candidate

1. Build the submission repo (teacher line: `python tools/build_teacher_submission.py --out DIR --selftest`).
2. Push it to the public submission repo as a fresh commit. Note the 40-character commit sha:
   `git -C DIR rev-parse HEAD`.
3. Upload the weights to the public, ungated HF model repo. Note the 40-character snapshot sha
   (`hf api` or the "Commits" tab; a branch name is not accepted by the gate).
4. Never put weights in the code repo, never force-push or squash a commit that a submission pins.

## 2. Run the gate

```sh
python tools/champion_gate.py \
  --repo https://github.com/<owner>/<repo>@<40-hex commit sha> \
  --weights <org>/<model>@<40-hex HF sha> \
  # defaults: 8 reps per public task (every 4th on the eval-like profile) + 8 stand-ins x 2 reps
  # [--pack DIR]               # optional local pack; must equal the published one (else NO-GO)
  # [--expect-digest sha256:...]  # the runtime digest shown on the dashboard
```

Exit code 0 = GO, 1 = NO-GO, 2 = usage error. The full record goes to
`runs/champion_gate/<git sha8>-<hf sha8>.json` (gitignored) or `--out FILE`. Keep it: it is the evidence for the
board post.

What it checks, in order. Every stage fails closed: a network error or a crash is a NO-GO.

| Stage | Checks | NO-GO when |
|---|---|---|
| 1 pack | Downloads https://w3joe.github.io/reality-check/reality-check-contestant-pack.zip and reads `PUBLISHED_FROM`. Without `--pack` this fresh pack is what runs. | Download fails; `--pack` is not the published commit (the record lists which code dirs changed, so a docs-only republish is easy to spot); release digest != `--expect-digest` |
| 2 fetch | Anonymous `git fetch` of exactly the sha (no credential helper) and `git archive` export, as the judge clones. HF metadata with the pack's own `practice/provenance.py` (public, ungated, model, sha) and an anonymous snapshot download of that sha; top-level `.cache/` dropped as the runner does | Repo private or sha missing; model private, gated or sha mismatch |
| 3 checks | `manifest.json`: strict JSON, `contract: v0`, `schema_version: 3` for a class entry point, entry module present. Then the organizers' shared checks exactly as `python -m practice run` calls them (`practice/checks_run.run_checks`: rc_checks repo, snapshot, dtypes) | Any `reject` finding (the backend would refuse it), and **any repo finding at all**, warnings included: an `import_unresolved` warning means an import that fails at load unless it is guarded. `--allow-check-warn CODE` tolerates one code after review. Snapshot and dtypes warnings are printed |
| 4 sanitise | Repo and model text files: credentials (GitHub, HF, Modal, API, AWS tokens, private keys, URL credentials), non-loopback IP literals, event words (`f864e36`, `event pack`, the portal host, `.secrets/`, `RC_STORE`, ...). Local paths and e-mails are warnings | Any credential, IP or event word. `--allow SUBSTRING` skips lines containing it; use it only for a reviewed false positive and say so on the board |
| 5 replica | `tools/champion_gate_modal.py` on Modal RTX PRO 6000 only (no fallback by default: on the same artifact and seeds 8/16 public rows differed on L40S and b&n ran 1.43x slower; `--fallback-gpu L40S` is opt-in and turns the verdict into `NON-JUDGED GPU: rows not comparable`): an image built FROM the pack's pinned `rc-policy` digest; the pack's engine; `rc_runtime --selfcheck`; the policy server as uid 10001 with the runner's judged env (offline, read-only `/submission` and `/weights`); the pack's `rc_runner` startup, warmup and `run_episode` with judged settings. One single-use container per task (2 public + 8 stand-ins = 10), all in parallel, each with a fresh engine + policy like the judged per-task restart; a task's reps stay in order in one process (a rep depends on the earlier reps of its task). The merged rows are scored with the pack's `rc_runner.scoring.aggregate` (`merged_score` in the record); `timing` holds the critical path, container-seconds and app-create rate-limit waits. `--standin-shards` is ignored. `--app-name` names your Modal app | Any error, `failure_code`, `protective_stop` or `/act` budget-out **in any slice**; selfcheck failed; fewer reps than planned; public-profile success < `--min-success` (0.5); any slice off the RTX PRO 6000 = NON-JUDGED |

### Slices

The judged plan (`runner/rc_runner/judged_plan.py`) plays 1 of the 4 reps of **every** task, public and hidden,
on the organizer-private profile `eval`, which is wider than `public`. The public engine refuses `eval` unless a
task-pack directory with `profiles/eval.json` is mounted (`rc_engine --task-packs`, the way the organizers mount
theirs with the hidden packs). The gate does exactly that with its own stand-in profile, so `eval` runs on the
official engine without any patch.

| Slice | What runs | Scored as |
|---|---|---|
| `public` | Both public tasks x `--reps-per-task` (8), seeds from `--seed-start`; reps 4 and 8 of each task run `eval` | Public success and task mean; `--min-success` applies here |
| `eval-like` | The `eval` reps of the public slice. Profile `configs/champion_gate/standins/profiles/eval.json`: `public.json` widened to fixture ±6 cm / ±35° (the engine's own bounds), tripod jitter ±3 cm / ±3°, up to 4 clutter parts, some touching a task part, wider light and shade (as Tejas's v4 stand-in profile). It is our guess, not the organizers' file | Reported separately; a task mean more than `--eval-drop-warn` (20) points below public is a WARN |
| `standins` | 8 hidden-like stand-ins from Tejas's v4 set (`configs/champion_gate/standins`, copied from `hidden-standins-v4`): M30 bore (bolt, washer over bore), small parts (nut M12, washer M12 with a decoy), washer on bolt (M16, M30), ordered two-goal (2 tasks) x `--standin-reps` (2), profile `public`, camera path through the real policy | Reported separately; no success threshold, but errors and protective stops are a NO-GO |

To change the stand-in set, edit that directory (one task JSON per file; the engine validates it at start).
`--standin-reps 0` drops the slice and `--eval-every 0` drops the eval reps. Never skip them for a real
submission. Run time is about 10 minutes (the containers run in parallel), about $2.

The per-rep table shows `slice`, and `class` = `success`, `step_limit`, `budget`, `protective_stop:<limit>` (limit from
`/step info.protective_stop`: `plane:left`, `joint:J3`, `speed:tcp`, ...), or `error:<code>`, plus steps, score,
precision, `/act` total, p95 and max. The summary has the runner's own score, load time, `/act` p50/p95/max
and peak memory (policy RSS plus GPU memory over the baseline; the GPU part includes the engine renderer, so
it is an upper bound).

Warnings that need a look before GO is acted on: an eval-like drop, `/act` total over half the budget in any
rep, held steps, clamps, `.pt` files that cannot be dtype-checked.

## 3. Submit

1. Post the gate summary on the board: verdict, record path, per-task success and mean, end classes.
2. Submit in EngineExchange: repo URL plus the same commit sha, model link plus the same HF sha.
   Submit the exact pins the gate tested; anything else is untested.
3. One accepted submission per hour. A failed run spends the cooldown unless its code is uncharged.
4. When the run is scored, compare the public rows with the gate's table. A large gap means the gate
   is missing something: post it.

## 4. When the gate says NO-GO

- `STALE PACK`: rerun without `--pack`, then fix whatever the new pack broke.
- `protective_stop:<limit>`: a safety-box violation (contestants/SAFETY.md). The fix is in the teacher or
  the safety governor, not here.
- `budget`: `/act` too slow. Check the p95 and max columns and the policy log tail in the record.
- `sanitise`: remove the term from the code or comments, rebuild, push a new commit, rerun.
- `fetch`: make the repo public, the model public and ungated, and pin full shas.

## Tests

`python -m pytest -q tests/test_eval_champion_gate.py` (offline: pin parsing, pack freshness, end classes,
criteria, slices and the eval-like plan, shipped stand-ins and profile, sanitiser, manifest).
