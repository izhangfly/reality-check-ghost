# Event-day runbook

Commands assume `cd reality-check-ghost && . tools/env.sh`. Times are London. Every result that matters
goes to the portal (https://robo.ianzhyy.com) and a one-line board post.

## Thursday night (kick-off drinks at Wayve, 17:30)

Ask the organisers (INTEL §6): final task list and hidden-task count; goal image and cameras in the real
final; engine source access; whether scripted parts are allowed; `/weights` size limit; π0.5 tokenizer and
SAM 3 in the base cache; does sim time pause during `/act`; Modal allocation; tele-op set format; whether the
real-final checkpoint can differ from the best sim submission; whether code written before the event is allowed.

## Saturday 09:30–12:00: swap in the real engine

1. Clone the official `reality-check` repo and point `RC_ENGINE` at it. `rc/sim/rc_engine_env.py` already
   wraps `rc_engine.tasks.*` behind `EnvAdapter`. Its sim truth (objects, sizes, colours, robot and object
   masks, finger contacts, stage, table height) comes from `rc/sim/mj_introspect.py` and is generic MuJoCo.
   Through a fake engine with the rehearsal API (`tests/fake_rc_engine`) the scripted expert solves 55/55.
   On the real engine:
   - Check the API names the adapter guesses: `CupsEnv`, `PUBLIC`, `schema.JointDelta`, `obs.images["top"]`,
     `env.data`/`env.target`/`env.cup_body`/`env.cup2_body`/`env.target_mocap`.
   - Set the overrides if the guesses miss: `RC_ENGINE_TCP_SITE` (gripper pinch site, worth about 1.5% stage
     accuracy over the pad-midpoint fallback), `RC_ENGINE_ROBOT_ROOT`, `RC_ENGINE_TABLE_Z`.
   - Acceptance: `python -m pytest tests/test_sim_engine_adapter.py` with `FAKE` swapped for the real engine path.
   - The UR12e + 2F-140 TCP offset differs from MockCell's 2F-85: check `rc/oracle/ik.py` before trusting the expert.
2. Coding agents write oracles for every public task (agent-compiled; ≥ 90% over 20 seeds):
   `python -m pytest tests/test_oracle_success.py -q`.
3. SAM 3 on real engine renders: `python -m rc.perception.bench --source engine` → IoU table and
   noise calibration. Post the table.

## 12:00–14:00 — G0: a scored submission

- Baseline weights: `geom` backend (perception + IK) if scripted parts are allowed, else SmolVLA fine-tuned on
  the provided tele-op set (`python -m rc.train.train --backbone smolvla --dataset <teleop> --views raw`).
- Export and self-check: `python submission/export.py --name g0` (runs `rc_runtime --selfcheck`), push
  the export to the public submission repo, push weights to the public HF model repo, submit on the dashboard.
- `python -m rc.portal_client.cli gate G0 done --evidence <leaderboard link>`.

## 14:00–17:00 — G1: data engine running

- Factory on every public task with training DR, in parallel (bit-identical to serial):
  `python -m rc.data.factory --tasks all --seeds 0-199 --dr default --slip 0.2 --dart 0.003 --out base_v1 --workers 16 --transform rc.flywheel.views:factory_transform`
  (`RC_VIEWS_BACKEND=gt` for simulator masks with SAM 3-calibrated noise, `sam3` on a GPU worker).
  Size `--workers` to memory: on the 16 GB laptop 4 workers got one shard killed, so use ≤ 2 there; on the GB10
  (128 GB) start around 16 and watch memory. A crashed shard is retried once, and rerunning the same command
  resumes from the finished shards.
  **Paint training views with the segmenter that runs at test time** (`RC_VIEWS_BACKEND=sam3` on a GPU worker).
  In rehearsal, a model trained on simulator-mask views scored 7/20 with those masks but 0/20 with a different
  segmenter at test time.
  **Train on the painted views without the raw wrist camera** (`--image-keys` with the three `_ghost` views). In
  rehearsal the wrist made no measurable difference either way; dropping it removes the one unpainted view. A
  painted wrist (`factory --paint-wrist`, four `_ghost` keys; `rc.train.package` switches it on in the policy)
  showed no gain. **Train ≥ 3 seeds (`--seed`) and keep the best on a selection set of layouts**: six runs of
  one recipe scored 0–37/60 at 3,000 steps. **Train about 5 passes over the data and pick the checkpoint by
  success, not loss** (checkpoints save every 1,000 steps): on 200 demos 6,000 steps gave 30 and 25 of 60,
  9,000 gave 20 and 11 while the loss kept falling. **Match the real cell's cameras exactly**: a missing camera at test time drops a
  model to 0/20.
  **Data volume is the first lever**: in rehearsal, 199 lift demos gave 7/20 vs 1/20 with 60. Aim for
  ≥ 200 demos per task before starting correction rounds.
- Anyone can queue work for whichever machine has the GPU: `python -m rc.portal_client.cli queue-job --kind train
  --spec '{"module": "rc.train.train", "args": [...]}'`; the GPU box runs
  `python -m rc.portal_client.cli worker --kinds train,eval,factory,forecast --cmd-template "python $PWD/tools/run_job.py {spec_file}"`
  (only our own entry points can run; see `tools/run_job.py`).
- Phase head: `python -m rc.train.phase_head --dataset $RC_STORE/lerobot/base_v1 --out <weights>/phase_head`.

## 17:00–21:00 — G2: pick the backbone

- Queue on the portal (Jobs page) or directly:
  `modal run rc/train/modal_app.py --spec-json '{"backbone":"smolvla","dataset_hf":"<team>/base_v1","views":"ghost","steps":6000,"push_to":"<team>/ghost-smolvla"}'`
  and the same with `"backbone":"pi05"`.
- Evaluate both: `python -m rc.runner.practice --policy http://127.0.0.1:8080 --tasks all --seeds 0-19`, post with
  `python -m rc.portal_client.cli post-eval <report.json>`.

## 21:00–03:00 — G3: flywheel overnight

- Before leaving the venue, start the unattended loop on the GB10. Copy `configs/overnight.example.json`, fill in
  the champion (best weights at bedtime), the datasets so far and the deadline, then:
  `nohup tools/overnight.sh configs/overnight.sat.json > /dev/null 2>&1 &` (or inside tmux).
  Each cycle generates fresh expert demos (more for weak tasks), runs a correction round for tasks the champion
  already solves at least 30% of the time, merges, fine-tunes a challenger, scores it on fixed held-out seeds, and
  promotes it only if its lower bound beats the champion's. It resumes after a crash, stops at the deadline, and
  never starts a cycle it can't finish. It also stops on `touch $RC_STORE/runs/overnight/sat/STOP` or at the disk floor.
- Watch from a phone: portal doc `overnight-sat`, or `python -m rc.flywheel.overnight status sat` over SSH.
- In the morning `$RC_STORE/runs/overnight/sat/champion` is the best model so far. Submit it (G3), then forecast (G4).
- π0.5 on Modal in parallel if credits allow: queue it with `queue-job --kind train` and let a Modal worker take it.

## 03:00–08:00 — G4: forecast and choose the real-final model

- `python -m rc.robust.forecast --weights <ckptA> --weights <ckptB> --tasks all --seeds 0-19 --perception policy`
  (`--perception ghost_noisy` stands in for SAM 3 with calibrated mask noise when it's too slow to run)
- The real-final checkpoint = best lower bound. Register it: `--register`.
- Stretch W9 (residual precision head) only if G3 landed early.

## 08:00–11:30 — G5: freeze

- Final exports, self-checks, HF pushes, dashboard selection. Forecast posted on the board before 15:00.
- Story: GHOST views, zero-human-label flywheel curve, segmentation accuracy, painted vs raw, chunking ablation, forecast.
