# Source me:  . tools/env.sh
# Every heavy or growing file for this project goes on RC_STORE (the SD card on Ian's Mac), never the
# internal disk: datasets, checkpoints, HF/torch/uv/pip caches, temp files, logs. On Ian's Mac the
# repo's .venv is itself a symlink to $RC_STORE/venv.
_root="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
if [ -z "${RC_STORE:-}" ]; then
  if [ -d /Volumes/YES ]; then
    export RC_STORE=/Volumes/YES/rc
  else
    echo "tools/env.sh: SD card /Volumes/YES is not mounted. Plug it in, or set RC_STORE to another" >&2
    echo "external location. Refusing to fall back to the internal disk." >&2
    unset _root
    return 1 2>/dev/null || exit 1
  fi
fi
mkdir -p "$RC_STORE/hf" "$RC_STORE/data" "$RC_STORE/runs" "$RC_STORE/cache" "$RC_STORE/logs" "$RC_STORE/tmp"
export HF_HOME="$RC_STORE/hf"
export HF_LEROBOT_HOME="$RC_STORE/lerobot"
export TORCH_HOME="$RC_STORE/torch"
export UV_CACHE_DIR="$RC_STORE/cache/uv"           # package installs for this project
export PIP_CACHE_DIR="$RC_STORE/cache/pip"
export XDG_CACHE_HOME="$RC_STORE/cache/xdg"        # matplotlib, numba and other ~/.cache users
export MPLCONFIGDIR="$RC_STORE/cache/matplotlib"
export TMPDIR="$RC_STORE/tmp/"                     # big temp files (video encoding, dataset staging)
export RC_LOGS="$RC_STORE/logs"                    # write run logs here, not /tmp
export PYTHONPATH="$_root${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL="${MUJOCO_GL:-cgl}"
[ -f "$_root/.venv/bin/activate" ] && . "$_root/.venv/bin/activate"
unset _root
