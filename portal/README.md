# GHOST team portal (https://robo.ianzhyy.com)

The team's shared record: datasets, training runs, evals, flywheel rounds, gates G0 to G5, reality-gap
forecasts, small files, the plan as rendered markdown, and a job queue that any GPU-holding worker can drain.
It is FastAPI + Jinja2 + SQLite with no JS framework and no CDN. Charts are inline SVG rendered on the server.

## Use it

- **Humans**: open https://robo.ianzhyy.com and enter the team passcode (a session lasts 30 days).
- **Agents and scripts**: `rc/portal_client` (standard library only).

```python
from rc.portal_client import PortalClient
pc = PortalClient.from_env()     # RC_PORTAL_URL / RC_PORTAL_TOKEN, else .secrets/portal.env
run = pc.create_run("smolvla", {"steps": 20000}, status="running", gpu="H100")
pc.update_run(run["id"], status="done", checkpoint_uri="hf://team/ckpt", metrics={"loss": 0.12})
pc.post_evals([{"checkpoint": "hf://team/ckpt", "suite": "clean", "task_id": "cup_lift_v0", "success": 0.85, "n": 20}])
pc.create_round(1, {"cup_lift_v0": 0.85}, success_before={"cup_lift_v0": 0.6}, parent_run=run["id"])
pc.create_forecast("hf://team/ckpt", 0.6, 0.45, 0.72, {"latency": 0.7}, registered=True)
pc.set_gate("G1", "passed", evidence="/datasets")
pc.push_doc("plan", open("PLAN.md").read())
pc.upload("curve.png")
```

```bash
python -m rc.portal_client.cli post-eval report.json --checkpoint hf://team/ckpt --suite practice
python -m rc.portal_client.cli queue-job --kind eval --spec '{"checkpoint": "hf://team/ckpt", "suite": "clean"}'
python -m rc.portal_client.cli worker --kinds train,eval --cmd-template "bash tools/run_job.sh {spec_file}"
```

### Worker
`worker` claims the oldest highest-priority queued job of the kinds you give and writes the spec to
`{spec_file}`. It runs your command (values substituted shell-quoted: `{id} {kind} {spec_file} {result_file}
{job_dir} {spec[key]}`; write a literal brace as `{{`) and sends a heartbeat with the log tail every 20 s. JSON
written to `$RC_JOB_RESULT_FILE` becomes the job result. Exit code 0 marks the job done; anything else marks it
failed. When a job is cancelled on the portal, its command is killed. A claimed job with no heartbeat for 15 min
goes back to the queue (at most 3 attempts).

## API (all JSON, `Authorization: Bearer <token>`)

| | |
|---|---|
| `GET /api/health` | no auth |
| `GET /api/whoami`, `GET /api/summary` | identity; gates, best checkpoints, flywheel and queue in one call |
| `POST/GET /api/datasets`, `GET/PATCH/DELETE /api/datasets/{id}` | same for `runs`, `rounds`, `forecasts` |
| `POST /api/evals` | one object, a list, or `{"evals": [...]}`; `GET /api/evals?checkpoint=&suite=&task_id=` |
| `GET /api/gates`, `PATCH/PUT /api/gates/{G0..}` | status: pending, on-track, at-risk, passed, missed |
| `PUT /api/docs/{name}` | JSON `{"markdown", "title"?}` or a raw `text/markdown` body; keeps 20 versions |
| `POST /api/files` (multipart `file`, `caption`, `link`) | 25 MB per file, 2 GB in all; images, video, JSON, text, PDF |
| `POST /api/jobs`, `POST /api/jobs/claim` | claim answers 204 when nothing is queued |
| `POST /api/jobs/{id}/heartbeat`, `/finish`, `/cancel`, `/requeue` | |
| `GET/POST /api/members`, `POST /api/members/{name}/rotate` | admin token only |

Unknown fields are rejected with 422. Rates (`success`, `predicted_mean`, `lo80`, ...) are in the range 0 to 1.
The schema is at `/api/openapi.json`.

## Pages
Dashboard (gate timeline, best clean, perturbed and forecast checkpoints, flywheel curve, queue), Plan
(`/docs/plan`), Runs, Datasets, Evals (checkpoint × task heatmap per suite), Flywheel, Forecast (sim vs forecast
with 80% interval and actual real), Jobs (queue + form with templates), Files, Docs, Gates, and Architecture
(`/architecture-plan/`, the self-contained page from `docs/site/architecture-plan/index.html`).

## Deploy and operate

```bash
portal/deploy.sh              # rsync to /opt/robo-portal, venv, systemd unit, (first run) secrets, restart
portal/deploy.sh --page-only  # re-sync docs/site/architecture-plan/index.html only; no restart needed
```

- Service `robo-portal.service`: uvicorn on 127.0.0.1:8970 with 1 worker, user `roboportal`, `MemoryMax=300M`.
  Caddy serves it as `robo.ianzhyy.com`, which is **public with the portal's own login** (no VPN check, no
  ian-gate). The block lives in the `PUBLIC_OWN_LOGIN` section of `/opt/ian-gate/gen_ianzhyy.py`.
- State: `/var/lib/robo-portal/portal.db` (SQLite, WAL) and `/var/lib/robo-portal/files/`.
- Secrets: `/etc/robo-portal/secrets.env` (root, 0600) on the server, copied to `.secrets/portal.env` (0600) here.
  They hold the team passcode, the admin token and the member tokens `ian`, `sim`, `perception` and `training`.
  Give each teammate their own `ROBO_TOKEN_<NAME>` as `RC_PORTAL_TOKEN` in their `.secrets/portal.env`.
  The database stores only hashes: PBKDF2 for the passcode, SHA-256 for the tokens.
- Settings: `/etc/robo-portal/portal.env`. Set `ARCH_PLAN_PUBLIC=1` to make `/architecture-plan` public, then
  `systemctl restart robo-portal`.
- Admin (on the server): `cd /opt/robo-portal && sudo -u roboportal env ROBO_STATE_DIR=/var/lib/robo-portal venv/bin/python manage.py members|add-member NAME --out FILE|rotate NAME --out FILE|set-passcode`.
  `set-passcode` reads the new passcode from stdin and signs everybody out.
- Login is rate-limited to 8 failures per client IP per 15 min (in memory; a restart clears it).

## Tests
```bash
. tools/env.sh && python -m pytest portal/tests -q     # 28 tests: auth, CRUD, jobs, docs, the real client + worker
```
