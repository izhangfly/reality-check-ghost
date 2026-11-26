#!/bin/bash
# Run the overnight self-improvement loop unattended: restart after a crash (resuming from state.json), stop for
# good when it finishes, hits the disk floor, or crashes too often. Everything is logged to $RC_LOGS.
#
#   nohup tools/overnight.sh configs/overnight.json > /dev/null 2>&1 &      # or inside tmux
#   python -m rc.flywheel.overnight status <name>                           # progress (also on the portal)
#   touch $RC_STORE/runs/overnight/<name>/STOP                              # stop after the current step
set -u
cfg="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; max_restarts="${2:-20}"
cd "$(dirname "$0")/.." || exit 1
. tools/env.sh || exit 1
[ -f .secrets/portal.env ] && { set -a; . .secrets/portal.env; set +a; }
name=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['name'])" "$cfg")
log="$RC_LOGS/overnight_$name.log"
n=0
echo "[supervisor $(date +%H:%M:%S)] start $name (config $cfg, log $log)" | tee -a "$log"
while :; do
  python -m rc.flywheel.overnight run --config "$cfg" --resume >> "$log" 2>&1; code=$?
  if [ $code -eq 0 ]; then echo "[supervisor $(date +%H:%M:%S)] finished" >> "$log"; break; fi
  if [ $code -eq 3 ]; then echo "[supervisor $(date +%H:%M:%S)] stopped at the disk floor" >> "$log"; break; fi
  n=$((n+1))
  if [ $n -ge "$max_restarts" ]; then echo "[supervisor $(date +%H:%M:%S)] gave up after $n restarts" >> "$log"; break; fi
  echo "[supervisor $(date +%H:%M:%S)] exit $code; restart $n/$max_restarts in 60 s (resumes from state.json)" >> "$log"
  sleep 60
done
