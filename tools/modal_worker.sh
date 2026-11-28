#!/bin/bash
# Portal worker for `train` jobs, run on Modal (docs/MODAL_TRAINING.md). Needs a Modal token (.venv/bin/modal token new)
# and a portal member token in .secrets/portal.env. Logs under $RC_STORE/logs/ (per worker name when indexed).
#   nohup tools/modal_worker.sh > /dev/null 2>&1 &
# Parallel workers: give each process a different RC_WORKER_INDEX (or RC_WORKER_NAME); the index is appended to
# the worker and log names. Runs from the checkout it lives in (use a dedicated `git worktree` so branch switches
# elsewhere don't change it); RC_VENV points at the Python env (default: this checkout's .venv), RC_SECRETS at
# the folder with portal.env.
cd "$(dirname "$0")/.." || exit 1
. tools/env.sh >/dev/null 2>&1
VENV="${RC_VENV:-$PWD/.venv}"
set -a; . "${RC_SECRETS:-.secrets}/portal.env"; set +a
"$VENV/bin/modal" token info >/dev/null 2>&1 || { echo "no Modal token: run $VENV/bin/modal token new" >&2; exit 1; }
INDEX="${RC_WORKER_INDEX:-}"
WORKER_NAME="${RC_WORKER_NAME:-ian-mac-modal${INDEX:+-$INDEX}}"
SAFE_NAME="$(printf %s "$WORKER_NAME" | tr -c 'A-Za-z0-9_.-' '-')"
mkdir -p "$RC_STORE/logs"
LOG="$RC_STORE/logs/modal_worker.log"
if [ "$WORKER_NAME" != "ian-mac-modal" ]; then
    LOG="$RC_STORE/logs/modal_worker_${SAFE_NAME}.log"
fi
exec "$VENV/bin/python" -m rc.portal_client.cli worker --kinds train --name "$WORKER_NAME" \
    --cmd-template "$VENV/bin/python tools/modal_job.py {spec_file} --result {result_file}" \
    >> "$LOG" 2>&1
