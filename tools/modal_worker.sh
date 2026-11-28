#!/bin/bash
# Portal worker for `train` jobs, run on Modal (docs/MODAL_TRAINING.md). Needs a Modal token (.venv/bin/modal token new)
# and a portal member token in .secrets/portal.env. Logs to $RC_STORE/logs/modal_worker.log.
#   nohup tools/modal_worker.sh > /dev/null 2>&1 &
# Runs from the checkout it lives in (use a dedicated `git worktree` so branch switches elsewhere don't change it);
# RC_VENV points at the Python env (default: this checkout's .venv), RC_SECRETS at the folder with portal.env.
cd "$(dirname "$0")/.." || exit 1
. tools/env.sh >/dev/null 2>&1
VENV="${RC_VENV:-$PWD/.venv}"
set -a; . "${RC_SECRETS:-.secrets}/portal.env"; set +a
"$VENV/bin/modal" token info >/dev/null 2>&1 || { echo "no Modal token: run $VENV/bin/modal token new" >&2; exit 1; }
exec "$VENV/bin/python" -m rc.portal_client.cli worker --kinds train --name "${RC_WORKER_NAME:-ian-mac-modal}" \
    --cmd-template "$VENV/bin/python tools/modal_job.py {spec_file} --result {result_file}" \
    >> "$RC_STORE/logs/modal_worker.log" 2>&1
