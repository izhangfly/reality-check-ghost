# Source me:  . tools/env.sh
# Puts heavy caches on the SD card (or ~/.rc-store) and activates the project venv.
_root="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
if [ -z "${RC_STORE:-}" ]; then
  if [ -d /Volumes/YES ]; then export RC_STORE=/Volumes/YES/rc; else export RC_STORE="$HOME/.rc-store"; fi
fi
mkdir -p "$RC_STORE/hf" "$RC_STORE/data" "$RC_STORE/runs" "$RC_STORE/cache"
export HF_HOME="$RC_STORE/hf"
export HF_LEROBOT_HOME="$RC_STORE/lerobot"
export TORCH_HOME="$RC_STORE/torch"
export PYTHONPATH="$_root${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL="${MUJOCO_GL:-cgl}"
[ -f "$_root/.venv/bin/activate" ] && . "$_root/.venv/bin/activate"
unset _root
