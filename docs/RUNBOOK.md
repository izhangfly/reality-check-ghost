# Event-day runbook

Commands assume `cd reality-check-ghost && . tools/env.sh`. Times are London. Every result that matters
goes to the portal (https://robo.ianzhyy.com) and a one-line board post.

## Thursday night (kick-off drinks at Wayve, 17:30)

Ask the organisers (INTEL §6): final task list and hidden-task count; goal image and cameras in the real
final; engine source access; whether scripted parts are allowed; `/weights` size limit; π0.5 tokenizer and
SAM 3 in the base cache; does sim time pause during `/act`; Modal allocation; tele-op set format; whether the
real-final checkpoint can differ from the best sim submission; whether code written before the event is allowed.

## Saturday 09:30–12:00: swap in the real engine

1. Clone the official `reality-check` repo. Add `rc/sim/rc_engine_env.py` wrapping `rc_engine.tasks.*`
   behind `EnvAdapter` (reset/step/privileged/snapshot/restore/observe/joint_command). The MockCell
   tests in `tests/test_sim_*` are the acceptance tests: point them at the wrapper.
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

- Factory on every public task with training DR: `python -m rc.data.factory --tasks all --seeds 0-199 --dr default --out base_v1`.
  Painted views: `--views gt` locally, `--views sam3` on a GPU worker.
- Phase head: `python -m rc.train.phase_head --dataset $RC_STORE/lerobot/base_v1 --out <weights>/phase_head`.

## 17:00–21:00 — G2: pick the backbone

- Queue on the portal (Jobs page) or directly:
  `modal run rc/train/modal_app.py --spec-json '{"backbone":"smolvla","dataset_hf":"<team>/base_v1","views":"ghost","steps":6000,"push_to":"<team>/ghost-smolvla"}'`
  and the same with `"backbone":"pi05"`.
- Evaluate both: `python -m rc.runner.practice --policy http://127.0.0.1:8080 --tasks all --seeds 0-19`, post with
  `python -m rc.portal_client.cli post-eval <report.json>`.

## 21:00–03:00 — G3: flywheel overnight

- `python -m rc.flywheel.round --name night --base $RC_STORE/lerobot/base_v1 --student <weights> --rounds 3 --episodes 120`
  (student = SmolVLA; each round fine-tunes from the last). Ledger on the portal's Flywheel page.
- π0.5 run #2 on the aggregated data when round 2 lands. Submit the best sim checkpoint by 03:00.

## 03:00–08:00 — G4: forecast and choose the real-final model

- `python -m rc.robust.forecast --weights <ckptA> --weights <ckptB> --tasks all --seeds 0-19`
- The real-final checkpoint = best lower bound. Register it: `--register`.
- Stretch W9 (residual precision head) only if G3 landed early.

## 08:00–11:30 — G5: freeze

- Final exports, self-checks, HF pushes, dashboard selection. Forecast posted on the board before 15:00.
- Story: GHOST views, zero-human-label flywheel curve, segmentation accuracy, painted vs raw, chunking ablation, forecast.
