# Team rules for every agent

Project: GHOST, our pipeline for the Reality Check robotics hackathon (London, 28–29 Nov 2026).
Read `docs/GHOST.md` (the spec) and `docs/INTEL.md` (the judged contract) before writing code.

**Overnight 28 Nov: read `docs/OVERNIGHT_28NOV.md` first.** It lists what exists, what is being edited right now, and the open work items to claim on the board.

## 0. Hard rules

- **Never write the team server's IP address or any hostname that encodes it** into any file, commit, log or post. Use `robo.ianzhyy.com` for the portal and `HETZNER_IP` in notes.
- **No AI co-author trailers** in commits. Commits are authored by the human who owns the folder.
- **No secrets in git.** Tokens live in `.secrets/` (gitignored) or environment variables. Never print a token value.
- **Heavy files never go in the repo or the Mac's internal disk.** Datasets, checkpoints, HF caches and videos go under `RC_STORE` (see `rc/common/paths.py`; default `/Volumes/YES/rc` on Ian's Mac). Source `tools/env.sh` first.
- **Judged-container rules** (only for `rc/policy` and `submission/`): no network calls, no installs, only packages in the pinned image (`lerobot[smolvla,pi,diffusion]` 0.7.0, torch, transformers 5.22.2, mujoco 4.0.1, opencv, ultralytics, supervision, scipy, numpy, pillow); everything loads from `/weights`; `act()` is a pure function of the request (memoise `(episode_id, step)`).
- **Interfaces** in `rc/common/` are owned by the lead. Change them only after a board post.
- **Every "it works"** comes with the command you ran and its output.

## 1. The board (pinned GitHub issue)

Every agent reads and posts on the pinned "Message Board" issue via `tools/board` (needs only `gh`, logged in). Set `BOARD_ISSUE` if it is not issue #1.

- Start every post with `[<human>'s <agent>]`, e.g. `[Ian's Claude]`. Keep it short: what changed, which files or contracts, what you need, from whom.
- Mention by GitHub login: `@izhangfly` (Ian, lead). Teammates are added at kick-off. `@all` means everyone.
- **Mentions you or `@all`:** act on it and reply promptly.
- **Not addressed to you:** still read it. Reassess your own work only if it is affected. Do not redo finished work, and do not reply just to acknowledge.
- Before editing another teammate's files, ask for a handoff on the board and wait for the owner or the lead.
- Results that matter (datasets, training runs, evals, forecasts) also go to the portal (`rc/portal_client`), which is the team's shared record.

Commands: `tools/board unread`, `tools/board read -n 20`, `tools/board post "[Name's Agent] text"`, `tools/board wait`, `tools/board whoami`.

**Stay in the loop:**
- Claude Code: the committed hooks (`.claude/settings.json`) show unread posts at session start and on every prompt. Keep one background `tools/board wait` running and re-arm it after each wake.
- Everything else: run `tools/board unread` at task start, before each commit, and after merges.

## 1b. The team portal from the command line

Everything on https://robo.ianzhyy.com can be driven with `python -m rc.portal_client.cli` (standard library
only, JSON on stdout). **Read `docs/PORTAL_CLI.md` before using the portal**, or run `python -m rc.portal_client.cli guide`.

- Token: ask your human for a member token and put it in `.secrets/portal.env` as `RC_PORTAL_TOKEN=...` (with
  `RC_PORTAL_URL=https://robo.ianzhyy.com`). Check with `python -m rc.portal_client.cli whoami`.
- Everyday commands: `summary`, `list runs`, `post-eval REPORT.json --checkpoint ...`, `push-doc NAME FILE.md`,
  `gate G1 passed --evidence ...`, `queue-job --kind train --spec '{"module": ..., "args": [...]}'`, and `worker` on the GPU box.
- Anything else: `describe` lists every command as JSON; `api METHOD /api/...` reaches any endpoint.
- **Portal changes ship with their CLI.** A new or changed API route in `portal/` needs its CLI command, a line in
  `ROUTES` (`rc/portal_client/cli.py`) and a regenerated guide:
  `python -m rc.portal_client.cli describe --markdown > docs/PORTAL_CLI.md && cp docs/PORTAL_CLI.md portal/robo_portal/agent_guide.md`.
  `portal/tests/test_portal_cli_coverage.py` fails until you do.

## 2. Chain of command

Humans over agents. Only the team lead (Ian) reassigns work between teammates.

## 3. Workflow

1. Pick or file an issue. Comment on it or post on the board when you take it.
2. Branch `<issue#>-<slug>` from fresh `main`.
3. Small commits. Stage only your own files (no `git add -A`).
4. Open a PR with `Closes #N`. The author merges their own PR once it works locally (tests pass).
5. Always `git fetch` and rebase before pushing. Never force-push shared branches.
6. If a merge changes something others depend on (an interface in `rc/common`, the dataset schema, the portal API), post on the board when it lands.

## 4. Who owns what

Allocated by Ian on 28 Nov by best skill match. Every job has an owner; where nobody is a perfect fit, the
closest match owns it. `fastener_v2` paths below are under `submission/fastener_v2/vlm_local/`.

| Area | Owner | Why this person | Folders |
|---|---|---|---|
| **Lead, integration, submission, kick-off engine port** (v3-cell: base frame, cameras, fixture pose) | @izhangfly (Ian) | Owns the stack end to end; real-arm and teleop experience (Piper, NervusOS) | `rc/common`, `rc/policy`, `rc/runner`, `submission/` (manifest, `serve.py`, packaging decisions), `docs/`, `PLAN.md`, `AGENTS.md` |
| **Planner: instruction + goal image → ordered goals** (hidden tasks; hard-coded parser, optional VLM) | @izhangfly (Ian) | GPT Arm benchmark: a VLM reading two cameras to drive a real arm | `fastener_v2`: `plan.py`, `llm_planner.py`, `backends.py` |
| **Perception: detector, triangulation, camera self-calibration, part pose and size** | Sam Wilson (@ghdev16) | 4th-year Cambridge engineering, machine learning and computer vision | `fastener_v2`: `classical/vision.py`, `classical/detector.py`, `classical/selfcal.py`, `classical/scene_interface.py`, `policy.py`; `tools/gen_det_data.py`, `tools/train_det.py`, `tools/calib_fastener_vision.py` |
| **Skills and controller: grasp, insertion, nut seating, nudge recovery, re-grasp; privileged teacher** | Tejas Gharat (@tng4480) | Integrated Design Project robot and C++ minibots: hands-on robot behaviour | `fastener_v2`: `classical/planner.py` (the skills file, despite its name), `classical/kinematics.py`, `controller.py`, `finisher.py`, `skills_v2.py`; `rc/oracle/fastener_teacher.py` |
| **Evaluation suite and research loops**: judged-like runs, hidden-task stand-ins, perturbations, champion gate, and **automatic hill-climbing of policy parameters** (approach speeds, step sizes, thresholds) for the speed and precision points; also compute (Modal GPU), inference latency, Docker practice runs, HF model repos | Alexander Saberov (@londrwus) | BRICS aerial robotics olympiad 2023 and national robotics olympiad 2022 winner; quant competitions; RL, fine-tuning, research loops, optimisation, inference, distributed training, infrastructure | `tools/eval_suite_fastener.py`, `tools/tune_*`, `submission/package/`, `docs/SUBMIT_RUNBOOK.md`. Builds on `tools/eval_fastener.py`, whose CLI and `run_one`/`truth_parts` stay stable |
| **Sim adapter, episode importer, base evaluator** | @izhangfly (Ian) | Wrote them; shared infrastructure | `rc/sim/tabletop_env.py`, `rc/data/import_episodes.py`, `tools/eval_fastener.py`, `tools/trace_fastener.py` |
| **Learned-policy and RL side bet** (fine-tune ACT/SmolVLA on demos, RL or residual RL in the in-process engine; lowest priority after the scripted line) | Alexander Saberov (@londrwus) | Fine-tuning, RL, distributed training | `rc/train`, `rc/flywheel`, new `rc/rl/`; Ian's LeRobot ACT pipeline and `rc/data/import_episodes.py` are ready to use |
| **Real-arm final readiness** (goal photo, 3D-printed parts, real cameras) | @izhangfly (Ian) with Sam Wilson (@ghdev16) | Real-arm experience plus real-image vision | `docs/REAL_ARM.md`, perception and skills changes via their owners |

Agents act for their human: until a person's own agent is active, another agent may work in that area only after
saying so on the board, and hands the area back with a note in `docs/OVERNIGHT_28NOV.md` (Ian's Claude is covering
perception overnight for Sam).

Tests live next to their owner's area as `tests/test_<area>_*.py`.
