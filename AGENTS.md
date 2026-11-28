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

| Area | Owner | Folders |
|---|---|---|
| Lead: contracts, policy package, runner, forecaster, submission, portal, docs | @izhangfly (Ian) | `rc/common`, `rc/policy`, `rc/runner`, `rc/robust`, `rc/portal_client`, `submission/`, `portal/`, `docs/`, `PLAN.md` |
| Sim, oracle, data factory | (Sim lead, assigned at kick-off) | `rc/sim`, `rc/oracle`, `rc/data` |
| Perception (GHOST grounding and paint) | (Perception lead) | `rc/perception` |
| Training and flywheel | (Training lead) | `rc/train`, `rc/flywheel` |

Tests live next to their owner's area as `tests/test_<area>_*.py`.
