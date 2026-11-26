"""Serve RCPolicy locally over the judged HTTP contract.

    python -m rc.runner.serve --weights <dir> [--port 8080] [--host 127.0.0.1]

Uses the organisers' rc_runtime server (the one the judged image runs: /healthz instant, /readyz
flips after load, /act echo + headers) when installed, else rc_sdk's PolicyServer.
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import threading


def make_server(host: str, port: int, weights: str | None, entry: str = "rc.policy.main:RCPolicy"):
    """Build (but do not start serving) a contract server around RCPolicy. Returns (server, kind)."""
    if weights:
        os.environ["RC_WEIGHTS_DIR"] = os.path.abspath(weights)
    mod, _, attr = entry.partition(":")

    def build():
        import importlib
        return getattr(importlib.import_module(mod), attr)()

    try:
        from rc_runtime import loader as rt_loader
        from rc_runtime.server import RuntimeServer

        def load_policy():
            policy = build()
            rt_loader.run_load(policy)
            return policy

        return RuntimeServer(host, port, load_policy), "rc_runtime"
    except ImportError:
        from rc_sdk.server import PolicyServer
        srv = PolicyServer(port, build())
        return srv, "rc_sdk"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rc.runner.serve")
    ap.add_argument("--weights", required=True, help="weights dir (what /weights holds in the container)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--entry", default="rc.policy.main:RCPolicy")
    a = ap.parse_args(argv)
    from rc.common.paths import setup_env
    setup_env()
    srv, kind = make_server(a.host, a.port, a.weights, a.entry)
    srv.start_load()
    print(f"[serve] {kind} serving contract v0 on http://{a.host}:{srv.server_address[1]} weights={a.weights}", flush=True)

    def _stop(signum, frame):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
