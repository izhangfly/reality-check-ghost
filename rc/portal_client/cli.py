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


def build_parser() -> argparse.ArgumentParser:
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

    # ---- generic access to every resource (agents: prefer these over the browser) ----------------------
    p = sub.add_parser("get", help="one record: datasets|runs|evals|rounds|forecasts|gates|jobs|docs|files ID")
    p.add_argument("kind", choices=sorted(KINDS))
    p.add_argument("id")

    p = sub.add_parser("create", help="create a record from JSON: datasets|runs|rounds|forecasts|jobs|evals")
    p.add_argument("kind", choices=["datasets", "runs", "rounds", "forecasts", "jobs", "evals"])
    p.add_argument("--json", required=True, help="JSON object (evals: object or list) or @file")

    p = sub.add_parser("patch", help="update fields of a record: datasets|runs|rounds|forecasts|gates ID --json")
    p.add_argument("kind", choices=["datasets", "runs", "rounds", "forecasts", "gates"])
    p.add_argument("id")
    p.add_argument("--json", required=True, help="JSON object of fields or @file")

    p = sub.add_parser("job", help="job queue by hand: show|claim|heartbeat|finish|cancel|requeue")
    jsub = p.add_subparsers(dest="job_cmd", required=True)
    q = jsub.add_parser("show"); q.add_argument("id", type=int)
    q = jsub.add_parser("claim", help="claim the next queued job (prints null when the queue is empty)")
    q.add_argument("--kinds", default="train,eval,factory,forecast,other")
    q.add_argument("--worker", help="worker name (default host:pid)")
    q = jsub.add_parser("heartbeat"); q.add_argument("id", type=int)
    q.add_argument("--log-file", help="send the last 16 KB as log_tail"); q.add_argument("--progress", help="JSON")
    q = jsub.add_parser("finish"); q.add_argument("id", type=int)
    q.add_argument("--status", default="done", choices=["done", "failed"])
    q.add_argument("--result", help="JSON or @file"); q.add_argument("--log-file")
    q = jsub.add_parser("cancel"); q.add_argument("id", type=int)
    q = jsub.add_parser("requeue", help="put a done/failed/cancelled job back in the queue"); q.add_argument("id", type=int)

    p = sub.add_parser("doc", help="team docs: list | get NAME [--out FILE] (push with push-doc)")
    dsub = p.add_subparsers(dest="doc_cmd", required=True)
    dsub.add_parser("list")
    q = dsub.add_parser("get"); q.add_argument("name"); q.add_argument("--out", help="write the markdown here")

    p = sub.add_parser("download", help="download an uploaded file by id")
    p.add_argument("id", type=int)
    p.add_argument("--out", help="path (default: the file's own name in the current directory)")

    p = sub.add_parser("member", help="team members and API tokens (admin token): list|add|rotate|remove")
    msub = p.add_subparsers(dest="member_cmd", required=True)
    msub.add_parser("list")
    q = msub.add_parser("add", help="new member; prints its token ONCE"); q.add_argument("name")
    q.add_argument("--role", default="member", choices=["member", "admin"])
    q = msub.add_parser("rotate", help="new token for a member; prints it ONCE"); q.add_argument("name")
    q = msub.add_parser("remove"); q.add_argument("name")

    p = sub.add_parser("api", help="raw call to any endpoint, e.g. api GET /api/summary (covers future routes)")
    p.add_argument("method", choices=["GET", "POST", "PUT", "PATCH", "DELETE"])
    p.add_argument("path", help="starts with /api/")
    p.add_argument("--json", help="JSON body or @file")
    p.add_argument("--param", action="append", default=[], help="query parameter key=value (repeatable)")

    p = sub.add_parser("guide", help="print the agent guide (from the portal, else the repo copy)")
    p.add_argument("--local", action="store_true", help="print the repo copy without contacting the portal")

    p = sub.add_parser("describe", help="machine-readable list of commands and the API routes they cover")
    p.add_argument("--markdown", action="store_true", help="the agent guide's generated reference (docs/PORTAL_CLI.md)")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.cmd == "describe":
        sys.stdout.write(describe_markdown(ap) if a.markdown else json.dumps(describe(ap), indent=2) + "\n")
        return 0
    if a.cmd == "guide" and a.local:
        print(GUIDE_PATH.read_text())
        return 0
    try:
        pc = PortalClient.from_env(a.env_file)
    except RuntimeError as e:
        if a.cmd not in ("health", "guide"):  # these work without a token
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
    elif c == "get":
        _out(pc.request("GET", f"/api/{a.kind}/{a.id}"))
    elif c == "create":
        _out(pc.request("POST", f"/api/{a.kind}", json_body=_json_arg(a.json)))
    elif c == "patch":
        _out(pc.request("PATCH", f"/api/{a.kind}/{a.id}", json_body=_json_arg(a.json)))
    elif c == "job":
        _job(pc, a)
    elif c == "doc":
        if a.doc_cmd == "list":
            _out(pc.list_docs())
        else:
            d = pc.get_doc(a.name)
            md = d.get("markdown", d.get("content", "")) if isinstance(d, dict) else str(d)
            if a.out:
                Path(a.out).write_text(md)
                _out({"name": a.name, "written": a.out, "bytes": len(md.encode())})
            else:
                sys.stdout.write(md if md.endswith("\n") else md + "\n")
    elif c == "download":
        meta = pc.request("GET", f"/api/files/{a.id}")
        data = pc.request_bytes("GET", f"/api/files/{a.id}/content")
        out = Path(a.out or Path(meta["name"]).name)
        out.write_bytes(data)
        _out({"id": a.id, "written": str(out), "bytes": len(data)})
    elif c == "member":
        m = a.member_cmd
        if m == "list":
            _out(pc.request("GET", "/api/members"))
        elif m == "add":
            _out(pc.request("POST", "/api/members", json_body={"name": a.name, "role": a.role}))
        elif m == "rotate":
            _out(pc.request("POST", f"/api/members/{a.name}/rotate"))
        else:
            _out(pc.request("DELETE", f"/api/members/{a.name}"))
    elif c == "api":
        if not a.path.startswith("/api/"):
            print("error: path must start with /api/", file=sys.stderr)
            return 2
        params = dict(kv.split("=", 1) for kv in a.param)
        _out(pc.request(a.method, a.path, json_body=_json_arg(a.json), params=params or None))
    elif c == "guide":
        try:
            sys.stdout.write(pc.request("GET", "/api/guide"))
        except PortalError:
            sys.stdout.write(GUIDE_PATH.read_text())
    return 0


def _job(pc: PortalClient, a) -> None:
    import socket
    j = a.job_cmd
    tail = lambda f: Path(f).read_text(errors="replace")[-16384:] if f else None   # noqa: E731
    if j == "show":
        _out(pc.get_job(a.id))
    elif j == "claim":
        _out(pc.claim_job(_csv(a.kinds) or [], worker=a.worker or f"{socket.gethostname()}:{os.getpid()}"))
    elif j == "heartbeat":
        _out(pc.heartbeat(a.id, log_tail=tail(a.log_file), progress=_json_arg(a.progress)))
    elif j == "finish":
        _out(pc.finish_job(a.id, status=a.status, result=_json_arg(a.result), log_tail=tail(a.log_file)))
    elif j == "cancel":
        _out(pc.cancel_job(a.id))
    else:
        _out(pc.request("POST", f"/api/jobs/{a.id}/requeue"))


# ============================================================================ coverage + generated reference
# Every API route the portal serves -> the CLI command that drives it. tests/test_portal_cli_coverage.py
# fails when the server gains a route that is not listed here, and when docs/PORTAL_CLI.md is stale.
ROUTES: dict[str, str] = {
    "GET /api/health": "health",
    "GET /api/whoami": "whoami",
    "GET /api/summary": "summary",
    "GET /api/guide": "guide",
    **{f"{m} /api/{k}{suffix}": cmd for k in ("datasets", "runs", "rounds", "forecasts") for m, suffix, cmd in (
        ("POST", "", f"create {k} --json ..."), ("GET", "", f"list {k} [key=value ...]"),
        ("GET", "/{rid}", f"get {k} ID"), ("PATCH", "/{rid}", f"patch {k} ID --json ..."),
        ("DELETE", "/{rid}", f"delete {k} ID"))},
    "POST /api/evals": "post-eval REPORT.json | create evals --json ...",
    "GET /api/evals": "list evals [key=value ...]",
    "GET /api/evals/{rid}": "get evals ID",
    "DELETE /api/evals/{rid}": "delete evals ID",
    "GET /api/gates": "list gates",
    "GET /api/gates/{gid}": "get gates G1",
    "PATCH /api/gates/{gid}": "gate G1 STATUS [--evidence ...] | patch gates G1 --json ...",
    "PUT /api/gates/{gid}": "gate G1 STATUS",
    "DELETE /api/gates/{gid}": "api DELETE /api/gates/G1",
    "POST /api/jobs": "queue-job --kind KIND --spec JSON | create jobs --json ...",
    "GET /api/jobs": "list jobs [status=queued ...]",
    "POST /api/jobs/claim": "job claim [--kinds ...] | worker ...",
    "POST /api/jobs/{jid}/heartbeat": "job heartbeat ID",
    "POST /api/jobs/{jid}/finish": "job finish ID --status done|failed",
    "POST /api/jobs/{jid}/cancel": "job cancel ID",
    "POST /api/jobs/{jid}/requeue": "job requeue ID",
    "GET /api/jobs/{jid}": "job show ID | get jobs ID",
    "DELETE /api/jobs/{jid}": "delete jobs ID",
    "PUT /api/docs/{name}": "push-doc NAME FILE.md",
    "GET /api/docs": "doc list",
    "GET /api/docs/{name}": "doc get NAME [--out FILE]",
    "DELETE /api/docs/{name}": "delete docs NAME",
    "POST /api/files": "upload FILE [--caption ...] [--link run:12]",
    "GET /api/files": "list files",
    "GET /api/files/{fid}": "get files ID",
    "GET /api/files/{fid}/content": "download ID [--out PATH]",
    "DELETE /api/files/{fid}": "delete files ID",
    "GET /api/members": "member list",
    "POST /api/members": "member add NAME [--role admin]",
    "POST /api/members/{name}/rotate": "member rotate NAME",
    "DELETE /api/members/{name}": "member remove NAME",
}
GUIDE_PATH = Path(__file__).resolve().parents[2] / "docs" / "PORTAL_CLI.md"
GUIDE_INTRO = Path(__file__).with_name("guide_intro.md")


def _commands(ap: argparse.ArgumentParser) -> list[tuple[str, argparse.ArgumentParser]]:
    out = []
    for act in ap._actions:                                   # argparse has no public walk API
        if isinstance(act, argparse._SubParsersAction):
            for name, sp in act.choices.items():
                nested = [x for x in sp._actions if isinstance(x, argparse._SubParsersAction)]
                if nested:
                    out += [(f"{name} {n}", s) for n, s in nested[0].choices.items()]
                else:
                    out.append((name, sp))
    return out


def describe(ap: argparse.ArgumentParser) -> dict:
    cmds = []
    for name, sp in _commands(ap):
        args = [{"name": "/".join(x.option_strings) or x.dest, "required": bool(x.required or not x.option_strings),
                 "help": x.help or "", **({"choices": list(x.choices)} if x.choices else {})}
                for x in sp._actions if not isinstance(x, argparse._HelpAction)]
        cmds.append({"command": name, "usage": sp.format_usage().replace("usage: ", "").strip(),
                     "help": sp.description or "", "args": args})
    return {"cli": "python -m rc.portal_client.cli", "portal": DEFAULT_URL, "commands": cmds, "routes": ROUTES}


def describe_markdown(ap: argparse.ArgumentParser) -> str:
    L = [GUIDE_INTRO.read_text().rstrip(), "", "## Every command", "",
         "Generated by `python -m rc.portal_client.cli describe --markdown`; do not edit by hand.", ""]
    for name, sp in _commands(ap):
        L += [f"### `{name}`", "", "```", sp.format_usage().replace("usage: ", "").strip(), "```", ""]
        for x in sp._actions:
            if isinstance(x, argparse._HelpAction):
                continue
            flag = ", ".join(x.option_strings) or x.dest
            bits = [x.help or ""]
            if x.choices:
                bits.append("one of: " + ", ".join(map(str, x.choices)))
            if x.option_strings and x.default not in (None, False, argparse.SUPPRESS):
                bits.append(f"default {x.default}")
            L.append(f"- `{flag}`: " + "; ".join(b for b in bits if b))
        L.append("")
    L += ["## API route → command", "", "| Route | Command |", "|---|---|"]
    L += [f"| `{r}` | `{c}` |" for r, c in ROUTES.items()]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
