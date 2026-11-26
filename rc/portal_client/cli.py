"""Command line for the team portal (https://robo.ianzhyy.com).

    python -m rc.portal_client.cli health
    python -m rc.portal_client.cli post-eval report.json --checkpoint hf://team/smolvla-r3 --suite practice
    python -m rc.portal_client.cli post-dataset --name oracle-r0 --uri hf://team/oracle-r0 --source oracle --episodes 2000
    python -m rc.portal_client.cli push-doc plan PLAN.md
    python -m rc.portal_client.cli upload curve.png --caption "flywheel R3" --link run:12
    python -m rc.portal_client.cli gate G1 passed --evidence /datasets
    python -m rc.portal_client.cli queue-job --kind eval --spec '{"checkpoint": "hf://team/x", "suite": "clean"}'
    python -m rc.portal_client.cli worker --kinds train,eval --cmd-template "bash tools/run_job.sh {spec_file}"

Credentials: RC_PORTAL_URL / RC_PORTAL_TOKEN, else .secrets/portal.env. Output is JSON on stdout.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .client import DEFAULT_URL, PortalClient, PortalError
from .report import evals_from_report

KINDS = {"datasets", "runs", "evals", "rounds", "forecasts", "gates", "jobs", "files", "docs"}


def _json_arg(s: str | None):
    if s is None:
        return None
    if s.startswith("@"):
        s = Path(s[1:]).read_text()
    return json.loads(s)


def _csv(s: str | None) -> list[str] | None:
    return [x.strip() for x in s.split(",") if x.strip()] if s else None


def _ints(s: str | None) -> list[int] | None:
    return [int(x) for x in _csv(s)] if s else None


def _out(obj) -> None:
    json.dump(obj, sys.stdout, indent=2, ensure_ascii=False, default=str)
    sys.stdout.write("\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rc.portal_client.cli", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", help="portal base URL (default: RC_PORTAL_URL or https://robo.ianzhyy.com)")
    ap.add_argument("--env-file", help="env file with RC_PORTAL_TOKEN (default .secrets/portal.env)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("health")
    sub.add_parser("whoami")
    sub.add_parser("summary")

    p = sub.add_parser("post-eval", help="post a practice-runner / eval JSON report (one eval per task)")
    p.add_argument("report")
    p.add_argument("--checkpoint")
    p.add_argument("--suite", default="practice", choices=["clean", "perturbed", "practice", "leaderboard", "real", "other"])
    p.add_argument("--run-id", type=int)
    p.add_argument("--dry-run", action="store_true", help="print the records, post nothing")

    p = sub.add_parser("post-dataset")
    p.add_argument("--name", required=True)
    p.add_argument("--uri")
    p.add_argument("--source", choices=["oracle", "dagger", "teleop", "mixed", "other"])
    p.add_argument("--round", type=int)
    p.add_argument("--episodes", type=int)
    p.add_argument("--frames", type=int)
    p.add_argument("--tasks", help="comma-separated task ids")
    p.add_argument("--view-mode", choices=["raw", "painted-gt", "painted-sam3", "mixed"])
    p.add_argument("--notes", default="")

    p = sub.add_parser("post-run")
    p.add_argument("--backbone", required=True, choices=["smolvla", "pi05", "act", "geom", "other"])
    p.add_argument("--params", help="JSON or @file")
    p.add_argument("--status", default="queued")
    p.add_argument("--dataset-ids")
    p.add_argument("--gpu")
    p.add_argument("--name")

    p = sub.add_parser("update-run")
    p.add_argument("run_id", type=int)
    p.add_argument("--status")
    p.add_argument("--checkpoint")
    p.add_argument("--metrics", help="JSON or @file")
    p.add_argument("--cost", type=float)
    p.add_argument("--logs-file", help="send the last 64 KB of this file as logs_tail")

    p = sub.add_parser("post-round")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--after", required=True, help='JSON {task: rate} or @file')
    p.add_argument("--before", help='JSON {task: rate} or @file')
    p.add_argument("--human-labels", type=int, default=0)
    p.add_argument("--parent-run", type=int)
    p.add_argument("--series")
    p.add_argument("--notes", default="")

    p = sub.add_parser("forecast")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--mean", type=float, required=True)
    p.add_argument("--lo", type=float)
    p.add_argument("--hi", type=float)
    p.add_argument("--per-axis", help="JSON or @file")
    p.add_argument("--sim-clean", type=float)
    p.add_argument("--sim-perturbed", type=float)
    p.add_argument("--registered", action="store_true")

    p = sub.add_parser("actual-real", help="fill in the real score of a forecast")
    p.add_argument("forecast_id", type=int)
    p.add_argument("value", type=float)

    p = sub.add_parser("push-doc")
    p.add_argument("name")
    p.add_argument("file")
    p.add_argument("--title")

    p = sub.add_parser("upload")
    p.add_argument("file")
    p.add_argument("--caption")
    p.add_argument("--link", help="e.g. run:12")

    p = sub.add_parser("gate")
    p.add_argument("gate_id")
    p.add_argument("status", choices=["pending", "on-track", "at-risk", "passed", "missed"])
    p.add_argument("--evidence")
    p.add_argument("--notes")

    p = sub.add_parser("queue-job")
    p.add_argument("--kind", required=True, choices=["train", "eval", "factory", "forecast", "other"])
    p.add_argument("--spec", default="{}", help="JSON or @file")
    p.add_argument("--priority", type=int, default=0)
    p.add_argument("--notes")

    p = sub.add_parser("list")
    p.add_argument("kind", choices=sorted(KINDS))
    p.add_argument("filters", nargs="*", help="key=value")

    p = sub.add_parser("delete")
    p.add_argument("kind", choices=sorted(KINDS - {"gates"}))
    p.add_argument("id")

    p = sub.add_parser("worker", help="claim and run queued jobs")
    p.add_argument("--kinds", default="train,eval")
    p.add_argument("--cmd-template", required=True)
    p.add_argument("--name", help="worker name shown on the portal (default host:pid)")
    p.add_argument("--poll", type=float, default=15.0)
    p.add_argument("--heartbeat", type=float, default=20.0)
    p.add_argument("--once", action="store_true", help="handle at most one job, exit when the queue is empty")
    p.add_argument("--max-jobs", type=int, default=0)
    p.add_argument("--workdir")

    a = ap.parse_args(argv)
    try:
        pc = PortalClient.from_env(a.env_file)
    except RuntimeError as e:
        if a.cmd != "health":            # health needs no token
            print(e, file=sys.stderr)
            return 2
        pc = PortalClient(os.environ.get("RC_PORTAL_URL") or DEFAULT_URL)
    if a.url:
        pc.base_url = a.url.rstrip("/")

    try:
        return _dispatch(pc, a)
    except PortalError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


def _dispatch(pc: PortalClient, a) -> int:
    c = a.cmd
    if c == "health":
        _out(pc.health())
    elif c == "whoami":
        _out(pc.whoami())
    elif c == "summary":
        _out(pc.summary())
    elif c == "post-eval":
        report = json.loads(Path(a.report).read_text())
        recs = evals_from_report(report, a.checkpoint, a.suite, a.run_id, source=Path(a.report).name)
        if a.dry_run:
            _out(recs)
        else:
            res = pc.post_evals(recs)
            _out({**res, "tasks": [r["task_id"] for r in recs],
                  "mean_success": round(sum(r["success"] for r in recs) / len(recs), 4)})
    elif c == "post-dataset":
        _out(pc.create_dataset(a.name, a.uri, a.source, round=a.round, episodes=a.episodes, frames=a.frames,
                               tasks=_csv(a.tasks), view_mode=a.view_mode, notes=a.notes))
    elif c == "post-run":
        _out(pc.create_run(a.backbone, _json_arg(a.params) or {}, status=a.status, dataset_ids=_ints(a.dataset_ids),
                           gpu=a.gpu, **({"name": a.name} if a.name else {})))
    elif c == "update-run":
        logs = Path(a.logs_file).read_text(errors="replace")[-65536:] if a.logs_file else None
        _out(pc.update_run(a.run_id, status=a.status, checkpoint_uri=a.checkpoint, metrics=_json_arg(a.metrics),
                           logs_tail=logs, cost_usd=a.cost))
    elif c == "post-round":
        kw = {"series": a.series} if a.series else {}
        _out(pc.create_round(a.n, _json_arg(a.after), human_labels=a.human_labels, success_before=_json_arg(a.before),
                             parent_run=a.parent_run, notes=a.notes, **kw))
    elif c == "forecast":
        _out(pc.create_forecast(a.checkpoint, a.mean, a.lo, a.hi, _json_arg(a.per_axis), registered=a.registered,
                                sim_clean=a.sim_clean, sim_perturbed=a.sim_perturbed))
    elif c == "actual-real":
        _out(pc.set_actual_real(a.forecast_id, a.value))
    elif c == "push-doc":
        _out(pc.push_doc(a.name, Path(a.file).read_text(), title=a.title))
    elif c == "upload":
        _out(pc.upload(a.file, caption=a.caption, link=a.link))
    elif c == "gate":
        _out(pc.set_gate(a.gate_id, a.status, evidence=a.evidence, notes=a.notes))
    elif c == "queue-job":
        _out(pc.create_job(a.kind, _json_arg(a.spec), priority=a.priority, notes=a.notes))
    elif c == "list":
        filters = dict(f.split("=", 1) for f in a.filters)
        _out(pc.get(f"/api/{a.kind}", **filters))
    elif c == "delete":
        _out(pc.request("DELETE", f"/api/{a.kind}/{a.id}"))
    elif c == "worker":
        from .worker import run_worker
        n = run_worker(pc, _csv(a.kinds) or ["train", "eval"], a.cmd_template, name=a.name, poll_s=a.poll,
                       heartbeat_s=a.heartbeat, once=a.once, max_jobs=a.max_jobs, workdir=a.workdir)
        print(f"[worker] handled {n} job(s)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
