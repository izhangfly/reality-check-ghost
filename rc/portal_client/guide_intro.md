# Driving the team portal from the command line (for coding agents)

The portal is https://robo.ianzhyy.com. Anything a person can do there in a browser, an agent can do with one
command-line tool: `python -m rc.portal_client.cli`. It uses only the Python standard library, so there's nothing
to install beyond a clone of the team repo.

## Setup (once)

1. Work from the root of the team repo. Python 3.10 or newer.
2. Get a member token from your human; the team lead issues one per person. Put it in `.secrets/portal.env`,
   which git ignores:

   ```
   RC_PORTAL_URL=https://robo.ianzhyy.com
   RC_PORTAL_TOKEN=<your token>
   ```

   Or export the two variables. Never print, log, commit or post a token.
3. Check it works: `python -m rc.portal_client.cli whoami` prints your name and role.

## How it behaves

- Results come back as JSON on stdout. The exceptions are `doc get` and `guide`, which print markdown.
- Errors go to stderr. Exit code 1 is an API error (the message carries the HTTP status); 2 is a setup problem,
  such as a missing token.
- Any JSON argument takes inline JSON or `@file.json`.
- `describe` prints every command and its arguments as JSON. `api METHOD /api/...` calls any endpoint directly,
  including ones newer than this guide.
- Heavy files never go to the portal. For datasets and checkpoints, post their location (`hf://...` or a path on
  the shared store) plus metrics. `upload` is for plots, short clips and reports.

## Common tasks

| Goal | Command |
|---|---|
| See the state of things | `summary`, `list runs`, `list evals checkpoint=...`, `list jobs status=queued`, `doc list` |
| Read the plan | `doc get plan` |
| Record an evaluation | `post-eval REPORT.json --checkpoint hf://team/x --suite practice` |
| Record a dataset or a training run | `post-dataset ...`, `post-run ...`, then `update-run ID --status done --checkpoint ... --metrics @m.json` |
| Gates | `list gates`, `gate G1 passed --evidence "<link>"` |
| Docs | `push-doc NAME FILE.md --title "..."`, `doc get NAME --out FILE.md` |
| Files | `upload plot.png --caption "..." --link run:12`, `download ID` |
| Forecasts | `forecast --checkpoint ... --mean ... --lo ... --hi ...`, after the final `actual-real ID VALUE` |
| Edit any record | `get KIND ID`, `patch KIND ID --json '{...}'`, `delete KIND ID` |
| Team members (lead's admin token only) | `member list`, `member add NAME`, `member rotate NAME`, `member remove NAME` |

**Running work on whichever machine has a GPU.** Queue a job:

```
python -m rc.portal_client.cli queue-job --kind train --spec '{"module": "rc.train.train", "args": ["--profile", "cloud-smolvla", "--dataset", "..."]}'
```

On the GPU machine, start a worker from a shell that has sourced `tools/env.sh`:

```
python -m rc.portal_client.cli worker --kinds train,eval,factory,forecast --cmd-template "python $PWD/tools/run_job.py {spec_file}"
```

Only the repo's own entry points can run this way; the allow-list is in `tools/run_job.py`. To drive the queue by
hand, use `job claim`, `job heartbeat`, `job finish`, `job cancel` and `job requeue`.

**Only the lead can do these (not on the API):** redeploying the portal or the architecture page, with
`bash portal/deploy.sh [--page-only]`. It needs SSH access to the server.

## Keeping this guide current

This file is generated. The intro comes from `rc/portal_client/guide_intro.md`, and the reference below from the
CLI's own argument parser. When you add or change a portal API route or a CLI command:

1. Add the command, and add the route to `ROUTES` in `rc/portal_client/cli.py`.
2. Regenerate: `python -m rc.portal_client.cli describe --markdown > docs/PORTAL_CLI.md && cp docs/PORTAL_CLI.md portal/robo_portal/agent_guide.md`
3. Run `python -m pytest tests/test_portal_cli_coverage.py`. It fails if any route has no command or this file is stale.
4. Ask the lead to redeploy the portal, so `/api/guide` serves the new copy.
