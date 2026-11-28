#!/bin/bash
# Portal worker for `train` jobs, run on Modal (docs/MODAL_TRAINING.md). Needs a Modal token (.venv/bin/modal token new)
# and a portal member token in .secrets/portal.env. Logs to $RC_STORE/logs/modal_worker.log.
#   nohup tools/modal_worker.sh > /dev/null 2>&1 &
cd "$(dirname "$0")/.." || exit 1
. tools/env.sh >/dev/null 2>&1
set -a; . .secrets/portal.env; set +a
.venv/bin/modal token info >/dev/null 2>&1 || { echo "no Modal token: run .venv/bin/modal token new" >&2; exit 1; }
exec .venv/bin/python -m rc.portal_client.cli worker --kinds train --name "${RC_WORKER_NAME:-ian-mac-modal}" \
    --cmd-template ".venv/bin/python tools/modal_job.py {spec_file} --result {result_file}" \
    >> "$RC_STORE/logs/modal_worker.log" 2>&1
