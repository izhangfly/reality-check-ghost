"""Run one portal job spec: `python tools/run_job.py <spec.json>` (the worker's --cmd-template).

Spec: {"module": "rc.runner.practice", "args": ["--weights", "...", "--seeds", "0-9"]}
Only the project's own entry points below may run, as `python -m <module> <args>` without a shell, so a job
queued on the portal can never become an arbitrary command on the worker machine. Start the worker from a
shell that sourced tools/env.sh, so RC_STORE / caches point at the SD card (or the GPU box's volume):

    . tools/env.sh && set -a && . .secrets/portal.env && set +a
    python -m rc.portal_client.cli worker --kinds train,eval,factory,forecast \
        --cmd-template "python tools/run_job.py {spec_file}"
"""
from __future__ import annotations

import json
import subprocess
import sys

ALLOWED = {
    "rc.train.train", "rc.train.package", "rc.train.phase_head",
    "rc.data.factory", "rc.runner.practice", "rc.robust.forecast", "rc.flywheel.round",
    "rc.perception.bench",
    "tools.pi05.modal_pi05_swarm",
}


def main(path: str) -> int:
    spec = json.load(open(path))
    spec = spec.get("spec", spec)                       # accept the job record or just its spec
    module = spec.get("module", "")
    if module not in ALLOWED:
        print(f"run_job: module {module!r} not allowed; allowed: {sorted(ALLOWED)}", file=sys.stderr)
        return 2
    args = spec.get("args", [])
    if not isinstance(args, list) or not all(isinstance(a, (str, int, float)) for a in args):
        print("run_job: args must be a list of strings/numbers", file=sys.stderr)
        return 2
    cmd = [sys.executable, "-m", module, *map(str, args)]
    print("run_job:", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
