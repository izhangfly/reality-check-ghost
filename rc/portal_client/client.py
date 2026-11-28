"""PortalClient: typed helpers for every portal API call. Standard library only (urllib), so it runs anywhere.

    from rc.portal_client import PortalClient
    pc = PortalClient.from_env()          # RC_PORTAL_URL / RC_PORTAL_TOKEN, else .secrets/portal.env
    run = pc.create_run("smolvla", {"steps": 20000}, status="running", gpu="H100")
    pc.update_run(run["id"], status="done", checkpoint_uri="hf://team/ckpt", metrics={"loss": 0.12})

Every create/update method returns the stored record as a dict (with "id"). Extra keyword arguments that
are not columns go into the record's JSON field (`extra`, `params` or `metrics`, as noted per method).
"""
from __future__ import annotations

import json
import mimetypes
import os
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterable

DEFAULT_URL = "https://robo.ianzhyy.com"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = REPO_ROOT / ".secrets" / "portal.env"
USER_AGENT = "rc-portal-client/1.0"


class PortalError(RuntimeError):
    def __init__(self, status: int, detail: Any, method: str = "", path: str = ""):
        self.status, self.detail = status, detail
        super().__init__(f"{method} {path} -> HTTP {status}: {detail}")


def read_env_file(path: str | os.PathLike) -> dict[str, str]:
    out: dict[str, str] = {}
    p = Path(path)
    if not p.is_file():
        return out
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
            v = v[1:-1]
        out[k] = v
    return out


def _split(kw: dict, known: Iterable[str]) -> tuple[dict, dict]:
    known = set(known)
    a = {k: v for k, v in kw.items() if k in known}
    b = {k: v for k, v in kw.items() if k not in known}
    return a, b


def _clean(d: dict) -> dict:
    return {k: v for k, v in d.items() if v is not None}


class PortalClient:
    def __init__(self, base_url: str = DEFAULT_URL, token: str | None = None, timeout: float = 30.0, retries: int = 2):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.retries = retries

    def __repr__(self) -> str:                      # never show the token
        return f"PortalClient({self.base_url!r}, token={'set' if self.token else 'none'})"

    @classmethod
    def from_env(cls, env_file: str | os.PathLike | None = None, **kw) -> "PortalClient":
        """RC_PORTAL_URL / RC_PORTAL_TOKEN from the environment, else from the env file
        (RC_PORTAL_ENV or <repo>/.secrets/portal.env). Raises if no token is found."""
        url, token = os.environ.get("RC_PORTAL_URL"), os.environ.get("RC_PORTAL_TOKEN")
        path = env_file or os.environ.get("RC_PORTAL_ENV") or DEFAULT_ENV_FILE
        if not (url and token):
            env = read_env_file(path)
            url = url or env.get("RC_PORTAL_URL")
            token = token or env.get("RC_PORTAL_TOKEN")
        if not token:
            raise RuntimeError(f"no portal token: set RC_PORTAL_TOKEN or put RC_PORTAL_TOKEN=... in {path}")
        return cls(url or DEFAULT_URL, token, **kw)

    # ------------------------------------------------------------------ transport
    def request(self, method: str, path: str, *, json_body: Any = None, data: bytes | None = None,
                content_type: str | None = None, params: dict | None = None, auth: bool = True) -> Any:
        url = self.base_url + path
        if params:
            q = {k: v for k, v in params.items() if v is not None}
            if q:
                url += "?" + urllib.parse.urlencode(q)
        headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
        if auth and self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if json_body is not None:
            data = json.dumps(json_body).encode()
            content_type = "application/json"
        if content_type:
            headers["Content-Type"] = content_type
        idempotent = method in ("GET", "PUT", "PATCH", "DELETE", "HEAD") or path.endswith("/heartbeat")
        attempt = 0
        while True:
            req = urllib.request.Request(url, data=data, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = resp.read()
                    if resp.status == 204 or not body:
                        return None
                    if "json" in resp.headers.get("Content-Type", ""):
                        return json.loads(body)
                    return body.decode("utf-8", "replace")
            except urllib.error.HTTPError as e:
                body = e.read()
                try:
                    detail = json.loads(body).get("detail", body.decode("utf-8", "replace"))
                except Exception:
                    detail = body.decode("utf-8", "replace")[:500]
                if e.code in (502, 503, 504) and attempt < self.retries:
                    attempt += 1
                    time.sleep(1.5 * attempt)
                    continue
                raise PortalError(e.code, detail, method, path) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if idempotent and attempt < self.retries:
                    attempt += 1
                    time.sleep(1.5 * attempt)
                    continue
                raise PortalError(0, f"network error: {getattr(e, 'reason', e)}", method, path) from None

    def request_bytes(self, method: str, path: str) -> bytes:
        """Raw response body (file downloads). Same auth and error handling as request()."""
        req = urllib.request.Request(self.base_url + path, method=method,
                                     headers={"User-Agent": USER_AGENT, **({"Authorization": f"Bearer {self.token}"}
                                                                           if self.token else {})})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            body = e.read()
            try:
                detail = json.loads(body).get("detail", "")
            except Exception:
                detail = body.decode("utf-8", "replace")[:500]
            raise PortalError(e.code, detail, method, path) from None

    def get(self, path, **params):
        return self.request("GET", path, params=params or None)

    # ------------------------------------------------------------------ identity
    def health(self) -> dict:
        return self.request("GET", "/api/health", auth=False)

    def whoami(self) -> dict:
        return self.get("/api/whoami")

    def summary(self) -> dict:
        return self.get("/api/summary")

    # ------------------------------------------------------------------ datasets (extra kwargs -> extra)
    def create_dataset(self, name: str, uri: str | None, source: str | None, round: int | None = None,
                       episodes: int | None = None, frames: int | None = None, tasks: list | None = None,
                       view_mode: str | None = None, notes: str = "", **extra) -> dict:
        body = _clean({"name": name, "uri": uri, "source": source, "round": round, "episodes": episodes,
                       "frames": frames, "tasks": tasks, "view_mode": view_mode, "notes": notes or None})
        if extra:
            body["extra"] = extra
        return self.request("POST", "/api/datasets", json_body=body)

    def list_datasets(self, **filters) -> list[dict]:
        return self.get("/api/datasets", **filters)

    def get_dataset(self, dataset_id: int) -> dict:
        return self.get(f"/api/datasets/{dataset_id}")

    def update_dataset(self, dataset_id: int, **fields) -> dict:
        return self.request("PATCH", f"/api/datasets/{dataset_id}", json_body=fields)

    def delete_dataset(self, dataset_id: int) -> dict:
        return self.request("DELETE", f"/api/datasets/{dataset_id}")

    # ------------------------------------------------------------------ runs
    RUN_FIELDS = ("name", "notes", "job_id", "checkpoint_uri", "cost_usd", "metrics", "logs_tail",
                  "started_at", "finished_at")

    def create_run(self, backbone: str, params: dict | None = None, status: str = "queued",
                   dataset_ids: list[int] | None = None, gpu: str | None = None, **kw) -> dict:
        """Extra kwargs that are run columns (name, notes, job_id, checkpoint_uri, cost_usd, metrics, ...)
        are stored as such; anything else is merged into `params`."""
        cols, rest = _split(kw, self.RUN_FIELDS)
        body = _clean({"backbone": backbone, "params": {**(params or {}), **rest} or None, "status": status,
                       "dataset_ids": dataset_ids, "gpu": gpu, **cols})
        return self.request("POST", "/api/runs", json_body=body)

    def update_run(self, run_id: int, status: str | None = None, checkpoint_uri: str | None = None,
                   metrics: dict | None = None, logs_tail: str | None = None, cost_usd: float | None = None,
                   **kw) -> dict:
        """Extra kwargs that are run columns (name, notes, gpu, params, job_id, ...) are set as such;
        anything else is merged into `metrics` (on top of the run's current metrics)."""
        cols, rest = _split(kw, ("name", "notes", "gpu", "params", "job_id", "dataset_ids", "started_at", "finished_at"))
        body = _clean({"status": status, "checkpoint_uri": checkpoint_uri, "logs_tail": logs_tail,
                       "cost_usd": cost_usd, **cols})
        if metrics is not None or rest:
            current = {}
            if rest:
                current = (self.get_run(run_id).get("metrics") or {})
                if not isinstance(current, dict):
                    current = {}
            body["metrics"] = {**current, **(metrics or {}), **rest}
        return self.request("PATCH", f"/api/runs/{run_id}", json_body=body)

    def get_run(self, run_id: int) -> dict:
        return self.get(f"/api/runs/{run_id}")

    def list_runs(self, **filters) -> list[dict]:
        return self.get("/api/runs", **filters)

    def delete_run(self, run_id: int) -> dict:
        return self.request("DELETE", f"/api/runs/{run_id}")

    # ------------------------------------------------------------------ evals
    EVAL_FIELDS = ("run_id", "checkpoint", "suite", "task_id", "seeds", "success", "n", "mean_steps",
                   "latency_p50", "latency_p95", "extra")

    def post_evals(self, records: list[dict]) -> dict:
        """Bulk insert. Each record: checkpoint (or run_id), suite, task_id, success (0..1), and optionally
        seeds, n, mean_steps, latency_p50, latency_p95, extra. Unknown keys go into `extra`.
        Returns {"count", "ids", "id"} where "id" is the first new id."""
        out = []
        for r in records:
            cols, rest = _split(r, self.EVAL_FIELDS)
            if rest:
                cols["extra"] = {**(cols.get("extra") or {}), **rest}
            out.append(_clean(cols))
        res = self.request("POST", "/api/evals", json_body=out)
        res["id"] = res["ids"][0] if res.get("ids") else None
        return res

    def post_eval(self, **record) -> dict:
        return self.post_evals([record])

    def list_evals(self, **filters) -> list[dict]:
        return self.get("/api/evals", **filters)

    def delete_eval(self, eval_id: int) -> dict:
        return self.request("DELETE", f"/api/evals/{eval_id}")

    # ------------------------------------------------------------------ flywheel rounds (extra kwargs -> extra)
    def create_round(self, n: int, success_after: dict, human_labels: int = 0, success_before: dict | None = None,
                     parent_run: int | None = None, dataset_delta: dict | None = None, notes: str = "", **kw) -> dict:
        cols, rest = _split(kw, ("series", "run_id", "dataset_id"))
        body = _clean({"n": n, "success_after": success_after, "human_labels": human_labels,
                       "success_before": success_before, "parent_run_id": parent_run, "dataset_delta": dataset_delta,
                       "notes": notes or None, **cols})
        if rest:
            body["extra"] = rest
        return self.request("POST", "/api/rounds", json_body=body)

    def list_rounds(self, **filters) -> list[dict]:
        return self.get("/api/rounds", **filters)

    def update_round(self, round_id: int, **fields) -> dict:
        return self.request("PATCH", f"/api/rounds/{round_id}", json_body=fields)

    def delete_round(self, round_id: int) -> dict:
        return self.request("DELETE", f"/api/rounds/{round_id}")

    # ------------------------------------------------------------------ forecasts (extra kwargs -> extra)
    def create_forecast(self, checkpoint: str, predicted_mean: float, lo80: float | None, hi80: float | None,
                        per_axis: dict | None, registered: bool = False, extra: dict | None = None, **kw) -> dict:
        """kwargs run_id, sim_clean, sim_perturbed, actual_real, notes are columns; anything else joins `extra`."""
        cols, rest = _split(kw, ("run_id", "sim_clean", "sim_perturbed", "actual_real", "notes"))
        ex = {**(extra or {}), **rest}
        body = _clean({"checkpoint": checkpoint, "predicted_mean": predicted_mean, "lo80": lo80, "hi80": hi80,
                       "per_axis": per_axis, "registered": bool(registered), "extra": ex or None, **cols})
        return self.request("POST", "/api/forecasts", json_body=body)

    def update_forecast(self, forecast_id: int, **fields) -> dict:
        return self.request("PATCH", f"/api/forecasts/{forecast_id}", json_body=fields)

    def set_actual_real(self, forecast_id: int, actual_real: float) -> dict:
        return self.update_forecast(forecast_id, actual_real=actual_real)

    def list_forecasts(self, **filters) -> list[dict]:
        return self.get("/api/forecasts", **filters)

    def delete_forecast(self, forecast_id: int) -> dict:
        return self.request("DELETE", f"/api/forecasts/{forecast_id}")

    # ------------------------------------------------------------------ gates
    def set_gate(self, gate_id: str, status: str, evidence: str | None = None, notes: str | None = None) -> dict:
        return self.request("PATCH", f"/api/gates/{gate_id}",
                            json_body=_clean({"status": status, "evidence": evidence, "notes": notes}))

    def list_gates(self) -> list[dict]:
        return self.get("/api/gates")

    # ------------------------------------------------------------------ docs
    def push_doc(self, name: str, markdown: str, title: str | None = None) -> dict:
        return self.request("PUT", f"/api/docs/{name}", json_body=_clean({"markdown": markdown, "title": title}))

    def get_doc(self, name: str) -> dict:
        return self.get(f"/api/docs/{name}")

    def list_docs(self) -> list[dict]:
        return self.get("/api/docs")

    def delete_doc(self, name: str) -> dict:
        return self.request("DELETE", f"/api/docs/{name}")

    # ------------------------------------------------------------------ files
    def upload(self, path: str | os.PathLike, caption: str | None = None, link: str | None = None) -> dict:
        p = Path(path)
        boundary = "rcportal" + secrets.token_hex(12)
        ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        parts = []
        for k, v in (("caption", caption), ("link", link)):
            if v:
                parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
        fname = p.name.replace('"', "_")
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{fname}"\r\n'
                     f"Content-Type: {ctype}\r\n\r\n".encode() + p.read_bytes() + b"\r\n")
        parts.append(f"--{boundary}--\r\n".encode())
        return self.request("POST", "/api/files", data=b"".join(parts),
                            content_type=f"multipart/form-data; boundary={boundary}")

    def list_files(self) -> list[dict]:
        return self.get("/api/files")

    def delete_file(self, file_id: int) -> dict:
        return self.request("DELETE", f"/api/files/{file_id}")

    # ------------------------------------------------------------------ jobs
    def create_job(self, kind: str, spec: dict | None = None, priority: int = 0, run_id: int | None = None,
                   notes: str | None = None) -> dict:
        return self.request("POST", "/api/jobs", json_body=_clean({"kind": kind, "spec": spec, "priority": priority,
                                                                   "run_id": run_id, "notes": notes}))

    queue_job = create_job

    def claim_job(self, kinds: Iterable[str], worker: str) -> dict | None:
        return self.request("POST", "/api/jobs/claim", json_body={"kinds": list(kinds), "worker": worker})

    def heartbeat(self, job_id: int, log_tail: str | None = None, progress: Any = None,
                  worker: str | None = None) -> dict:
        return self.request("POST", f"/api/jobs/{job_id}/heartbeat",
                            json_body=_clean({"log_tail": log_tail, "progress": progress, "worker": worker}))

    def finish_job(self, job_id: int, status: str = "done", result: dict | None = None, log_tail: str | None = None,
                   run_id: int | None = None, worker: str | None = None) -> dict:
        return self.request("POST", f"/api/jobs/{job_id}/finish",
                            json_body=_clean({"status": status, "result": result, "log_tail": log_tail, "run_id": run_id,
                                              "worker": worker}))

    def cancel_job(self, job_id: int) -> dict:
        return self.request("POST", f"/api/jobs/{job_id}/cancel")

    def get_job(self, job_id: int) -> dict:
        return self.get(f"/api/jobs/{job_id}")

    def list_jobs(self, **filters) -> list[dict]:
        return self.get("/api/jobs", **filters)

    def delete_job(self, job_id: int) -> dict:
        return self.request("DELETE", f"/api/jobs/{job_id}")
