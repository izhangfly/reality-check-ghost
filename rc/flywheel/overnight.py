"""Unattended overnight self-improvement (the RSI loop), built to run 8-10 hours while the team sleeps.

    tools/overnight.sh <config.json>                         # supervisor: restarts on crash, resumes, logs
    python -m rc.flywheel.overnight run --config <config.json> [--resume]
    python -m rc.flywheel.overnight status <name>            # where it is, champion, history
    touch $RC_STORE/runs/overnight/<name>/STOP               # stop cleanly after the current step

One cycle. Every heavy step is a subprocess, so a crash or out-of-memory kill fails only that step, and the
supervisor resumes from the last finished step:
  1. data     fresh scripted-expert demos, more for the weakest tasks (GUILD). Data volume first: in rehearsal
              60 -> 199 demos took cup lift from 1/20 to 7/20.
  2. round    correction round (SimPT / DAgger: the champion drives, the expert labels and recovers), only for
              tasks where the champion already succeeds >= min_success_for_rounds (rehearsal: one round on a
              student that never reaches the object gained nothing)
  3. merge    one dataset of everything so far (the previous merge is deleted to save disk)
  4. train    fine-tune a challenger from the champion
  5. eval     fixed held-out seeds per task, never used for data
  6. promote  the challenger replaces the champion only if its 80% Wilson lower bound is higher
  7. report   portal: the evals and a live "overnight-<name>" doc; state.json is written after every step
It stops at the deadline (and never starts a cycle that can't finish before it), on the STOP file, after
max_cycles, or when free disk drops below min_free_gb. The champion's weights dir is always ready to submit.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from rc.common.paths import runs_dir, setup_env, store

STEPS = ("data", "round", "merge", "train", "eval", "promote")
DEFAULTS = {
    "tasks": ["cup_lift_v0"], "base_datasets": [], "champion": "", "backbone": "act", "views": "ghost",
    "train_steps": 3000, "batch_size": 8, "train_args": [],
    "demos_per_cycle": 200, "factory_dr": "default", "factory_workers": 2, "factory_slip": 0.2, "factory_dart": 0.003,
    "views_backend": "gt", "env": "",
    "round_episodes": 40, "min_success_for_rounds": 0.3, "student_perception": "policy",
    "eval_seeds": "50-69", "eval_perception": "policy", "eval_budget_s": 600,
    "deadline": "", "max_cycles": 100, "min_free_gb": 20, "min_free_system_gb": 3, "keep_weights": 3,
}


# ============================================================================ helpers
def wilson(k: int, n: int, z: float = 1.2816) -> tuple[float, float, float]:
    if n == 0:
        return 0.0, 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def _log(msg: str) -> None:
    print(f"[overnight {datetime.now():%H:%M:%S}] {msg}", flush=True)


def _sh(cmd: list[str], log: Path, env: dict | None = None) -> int:
    _log("$ " + " ".join(cmd))
    with open(log, "a") as fh:
        fh.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} $ {' '.join(cmd)}\n")
        fh.flush()
        return subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})})


def _free_gb(path: str) -> float:
    return shutil.disk_usage(path).free / 1e9


def _deadline(cfg: dict) -> float | None:
    d = cfg.get("deadline")
    if not d:
        return None
    if len(d) <= 5:                                     # "07:30": the next such time
        now = datetime.now()
        t = now.replace(hour=int(d[:2]), minute=int(d[3:5]), second=0, microsecond=0)
        return t.timestamp() + (86400 if t <= now else 0)
    return datetime.fromisoformat(d).timestamp()


class Run:
    def __init__(self, cfg: dict):
        self.cfg = {**DEFAULTS, **cfg}
        self.name = self.cfg["name"]
        self.dir = runs_dir("overnight", self.name)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "state.json"
        self.steplog = Path(os.environ.get("RC_LOGS", str(store() / "logs"))) / f"overnight_{self.name}_steps.log"
        self.steplog.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ state
    def load(self, resume: bool) -> dict:
        if resume and self.state_path.exists():
            st = json.loads(self.state_path.read_text())
            st["config"] = self.cfg                      # a restart may carry an edited config (e.g. a new deadline)
            return st
        champ = str(Path(self.cfg["champion"]).resolve()) if self.cfg["champion"] else ""
        return {"config": self.cfg, "started": time.time(), "cycle": 0, "done": [], "datasets":
                [str(Path(p).resolve()) for p in self.cfg["base_datasets"]], "merged": "",
                "champion": {"weights": champ, "eval": None, "cycle": 0}, "challenger": {}, "history": []}

    def save(self, st: dict) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, indent=2, default=str))
        tmp.replace(self.state_path)                     # atomic: a kill never leaves half a state file

    # ------------------------------------------------------------------ steps
    def eval_weights(self, weights: str, tag: str) -> dict:
        out = self.dir / f"eval_{tag}.json"
        cmd = [sys.executable, "-m", "rc.runner.practice", "--weights", weights, "--tasks", ",".join(self.cfg["tasks"]),
               "--seeds", self.cfg["eval_seeds"], "--budget", str(self.cfg["eval_budget_s"]), "--out", str(out)]
        if self.cfg["eval_perception"] != "policy":
            cmd += ["--gt-grounding", "--gt-mode", self.cfg["eval_perception"]]
        if self.cfg["env"]:
            cmd += ["--env", self.cfg["env"]]
        if _sh(cmd, self.steplog) != 0 or not out.exists():
            raise RuntimeError(f"eval of {weights} failed")
        rep = json.loads(out.read_text())
        eps = rep.get("episodes", [])
        per_task = {}
        for t in self.cfg["tasks"]:
            e = [x for x in eps if x.get("task_id") == t]
            per_task[t] = {"k": sum(bool(x.get("success")) for x in e), "n": len(e)}
        k, n = sum(v["k"] for v in per_task.values()), sum(v["n"] for v in per_task.values())
        m, lo, hi = wilson(k, n)
        res = {"k": k, "n": n, "mean": m, "lo80": lo, "hi80": hi, "per_task": per_task, "report": str(out),
               "violations": rep.get("summary", {}).get("violations")}
        self._post_eval(out, weights, tag)
        return res

    def step_data(self, st: dict, c: int) -> None:
        succ = self._task_success(st)
        alloc = self._alloc(succ, self.cfg["demos_per_cycle"])
        for t, n in alloc.items():
            if n <= 0:
                continue
            name = f"{self.name}_c{c}_demo_{t}"
            seed0 = 1_000_000 + c * 10_000 + self.cfg["tasks"].index(t) * 1_000   # never overlaps eval seeds
            cmd = [sys.executable, "-m", "rc.data.factory", "--tasks", t, "--seeds", f"{seed0}-{seed0 + n - 1}",
                   "--dr", self.cfg["factory_dr"], "--slip", str(self.cfg["factory_slip"]), "--dart",
                   str(self.cfg["factory_dart"]), "--out", name, "--workers", str(self.cfg["factory_workers"]),
                   "--transform", "rc.flywheel.views:factory_transform"]
            if self.cfg["env"]:
                cmd += ["--env", self.cfg["env"]]
            if _sh(cmd, self.steplog, {"RC_VIEWS_BACKEND": self.cfg["views_backend"]}) != 0:
                raise RuntimeError(f"factory failed for {t}")
            root = str(store() / "lerobot" / name)
            if root not in st["datasets"]:
                st["datasets"].append(root)
        st["history_pending"] = {**st.get("history_pending", {}), "demos": alloc}

    def step_round(self, st: dict, c: int) -> None:
        succ = self._task_success(st)
        ready = [t for t in self.cfg["tasks"] if succ.get(t, 0.0) >= self.cfg["min_success_for_rounds"]]
        if not ready or self.cfg["round_episodes"] <= 0:
            _log(f"round: skipped (no task at >= {self.cfg['min_success_for_rounds']:.0%} yet; more demos instead)")
            st["history_pending"] = {**st.get("history_pending", {}), "round": "skipped"}
            return
        out = self.dir / f"round_c{c}.json"
        cmd = [sys.executable, "-m", "rc.flywheel.overnight", "_round", "--state", str(self.state_path),
               "--cycle", str(c), "--tasks", ",".join(ready), "--out", str(out)]
        if _sh(cmd, self.steplog, {"RC_ENV": self.cfg["env"]} if self.cfg["env"] else None) != 0 or not out.exists():
            raise RuntimeError("correction round failed")
        summ = json.loads(out.read_text())
        for key in ("dagger", "recovery", "recap"):
            p = summ.get("datasets", {}).get(key)
            if p and Path(p, "meta", "info.json").exists() and p not in st["datasets"]:
                st["datasets"].append(p)
        st["history_pending"] = {**st.get("history_pending", {}), "round": {
            k: summ.get(k) for k in ("episodes", "dagger_frames", "recoveries", "student_success_mean")}}

    def step_merge(self, st: dict, c: int) -> None:
        name = f"{self.name}_c{c}_merged"
        out = self.dir / f"merge_c{c}.txt"
        roots = [p for p in st["datasets"] if Path(p, "meta", "info.json").exists()]
        cmd = [sys.executable, "-m", "rc.flywheel.overnight", "_merge", "--name", name, "--out", str(out), *roots]
        if _sh(cmd, self.steplog) != 0 or not out.exists():
            raise RuntimeError("merge failed")
        old = st.get("merged")
        st["merged"] = out.read_text().strip()
        if old and old != st["merged"] and Path(old).exists():
            shutil.rmtree(old, ignore_errors=True)        # only the latest merge is kept

    def step_train(self, st: dict, c: int) -> None:
        champ = st["champion"]["weights"]
        tdir = self.dir / f"train_c{c}"
        shutil.rmtree(tdir, ignore_errors=True)
        cmd = [sys.executable, "-m", "rc.train.train", "--backbone", self.cfg["backbone"], "--dataset", st["merged"],
               "--repo-id", f"local/{Path(st['merged']).name}", "--views", self.cfg["views"], "--steps",
               str(self.cfg["train_steps"]), "--batch-size", str(self.cfg["batch_size"]), "--out", str(tdir),
               *[str(a) for a in self.cfg["train_args"]]]
        if champ and Path(champ, "policy").exists():
            cmd += ["--init-from", str(Path(champ, "policy"))]
        if _sh(cmd, self.steplog) != 0:
            raise RuntimeError("training failed")
        ckpt = tdir / "checkpoints" / "last" / "pretrained_model"
        if not (ckpt / "model.safetensors").exists():
            raise RuntimeError(f"no checkpoint at {ckpt}")
        from rc.flywheel.pipeline import make_weights
        w = make_weights(champ, str(ckpt), self.dir / f"weights_c{c}") if champ else self._package(ckpt, c)
        shutil.rmtree(tdir / "checkpoints", ignore_errors=True)   # the weights dir holds the copy
        st["challenger"] = {"weights": w, "cycle": c}

    def step_eval(self, st: dict, c: int) -> None:
        st["challenger"]["eval"] = self.eval_weights(st["challenger"]["weights"], f"c{c}")

    def step_promote(self, st: dict, c: int) -> None:
        ch, cp = st["challenger"], st["champion"]
        ce, pe = ch["eval"], cp.get("eval") or {"lo80": -1.0, "mean": -1.0}
        promoted = (ce["lo80"], ce["mean"]) > (pe["lo80"], pe["mean"])
        if promoted:
            st["champion"] = {"weights": ch["weights"], "eval": ce, "cycle": c}
            link = self.dir / "champion"
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(ch["weights"])
        row = {"cycle": c, "challenger": f"{ce['k']}/{ce['n']}", "lo80": round(ce["lo80"], 3),
               "champion_before": f"{pe.get('k', '-')}/{pe.get('n', '-')}", "promoted": promoted,
               "datasets": len(st["datasets"]), "finished": datetime.now().isoformat(timespec="seconds"),
               "minutes": round((time.time() - st.get("cycle_started", time.time())) / 60, 1),
               **st.pop("history_pending", {})}
        st["history"].append(row)
        _log(f"cycle {c}: challenger {ce['k']}/{ce['n']} (lo80 {ce['lo80']:.2f}) -> "
             f"{'PROMOTED' if promoted else 'kept champion'} {st['champion']['eval']['k']}/{st['champion']['eval']['n']}")
        self._prune(st)
        self._report(st)

    # ------------------------------------------------------------------ policy helpers
    def _task_success(self, st: dict) -> dict:
        ev = (st["champion"].get("eval") or {}).get("per_task", {})
        return {t: (v["k"] / v["n"] if v.get("n") else 0.0) for t, v in ev.items()} or {t: 0.0 for t in self.cfg["tasks"]}

    def _alloc(self, succ: dict, total: int) -> dict:
        from rc.flywheel.round import guild_allocation
        if len(self.cfg["tasks"]) == 1:
            return {self.cfg["tasks"][0]: total}
        return guild_allocation({t: succ.get(t, 0.0) for t in self.cfg["tasks"]}, total)

    def _package(self, ckpt: Path, c: int) -> str:
        from rc.train.package import make_weights_dir
        return make_weights_dir(str(ckpt), str(self.dir / f"weights_c{c}"), self.cfg["backbone"], self.cfg["views"])

    def _prune(self, st: dict) -> None:
        keep = {st["champion"]["weights"]}
        ws = sorted(self.dir.glob("weights_c*"), key=lambda p: int(p.name.split("_c")[1]))
        keep |= {str(p) for p in ws[-self.cfg["keep_weights"]:]}
        for p in ws:
            if str(p) not in keep and str(p.resolve()) not in keep:
                shutil.rmtree(p, ignore_errors=True)

    # ------------------------------------------------------------------ portal (never fatal)
    def _post_eval(self, report: Path, weights: str, tag: str) -> None:
        try:
            from rc.portal_client.client import PortalClient
            from rc.portal_client.report import evals_from_report
            pc = PortalClient.from_env()
            pc.post_evals(evals_from_report(json.loads(report.read_text()), f"overnight {self.name} {tag}: {weights}",
                                            "practice", None, source=report.name))
        except Exception as exc:  # noqa: BLE001
            _log(f"portal: eval post skipped ({exc})")

    def _report(self, st: dict) -> None:
        cp = st["champion"]
        e = cp.get("eval") or {}
        L = [f"# Overnight run `{self.name}`", "",
             f"Updated {datetime.now():%a %H:%M}. Champion: cycle {cp.get('cycle')}, {e.get('k')}/{e.get('n')} on the "
             f"held-out seeds (80% interval {e.get('lo80', 0):.0%}–{e.get('hi80', 0):.0%}).",
             f"Champion weights: `{cp.get('weights')}`", "",
             "| Cycle | Challenger | Lower bound | Champion before | Promoted | Demos | Round | Minutes |",
             "|---|---|---|---|---|---|---|---|"]
        for h in st["history"]:
            rnd = h.get("round")
            rnd = rnd if isinstance(rnd, str) else (f"{rnd.get('episodes')} eps" if rnd else "-")
            L.append(f"| {h['cycle']} | {h['challenger']} | {h['lo80']:.2f} | {h['champion_before']} | "
                     f"{'yes' if h['promoted'] else 'no'} | {sum((h.get('demos') or {}).values())} | {rnd} | {h['minutes']} |")
        L += ["", "Stop it: `touch " + str(self.dir / "STOP") + "`. Status: `python -m rc.flywheel.overnight status "
              + self.name + "`."]
        (self.dir / "REPORT.md").write_text("\n".join(L) + "\n")
        try:
            from rc.portal_client.client import PortalClient
            PortalClient.from_env().push_doc(f"overnight-{self.name}", "\n".join(L) + "\n", title=f"Overnight: {self.name}")
        except Exception as exc:  # noqa: BLE001
            _log(f"portal: report skipped ({exc})")

    # ------------------------------------------------------------------ main loop
    def stop_reason(self, st: dict) -> str | None:
        if (self.dir / "STOP").exists():
            return "STOP file"
        if st["cycle"] >= self.cfg["max_cycles"] and not st["done"]:
            return f"max_cycles ({self.cfg['max_cycles']})"
        for p, floor in ((str(store()), self.cfg["min_free_gb"]), ("/", self.cfg["min_free_system_gb"])):
            if _free_gb(p) < floor:
                return f"disk: {p} has {_free_gb(p):.1f} GB free (< {floor})"
        dl = _deadline(self.cfg)
        if dl is not None:
            last = [h["minutes"] for h in st["history"][-3:]]
            need = 60 * (max(last) if last else 0) * 1.1
            if not st["done"] and time.time() + need > dl:
                return "deadline (no time for another full cycle)"
            if time.time() > dl:
                return "deadline"
        return None

    def run(self, resume: bool) -> int:
        setup_env()
        st = self.load(resume)
        _log(f"run {self.name}: cycle {st['cycle']}, done {st['done']}, champion {st['champion']['weights']}")
        if st["champion"]["weights"] and st["champion"].get("eval") is None:
            st["champion"]["eval"] = self.eval_weights(st["champion"]["weights"], "c0_champion")
            self.save(st)
            self._report(st)
        while True:
            why = self.stop_reason(st)
            if why:
                _log(f"stopping: {why}. Champion: {st['champion']['weights']}")
                self._report(st)
                return 3 if why.startswith("disk") else 0
            if not st["done"]:
                st["cycle"] += 1
                st["cycle_started"] = time.time()
                self.save(st)
            c = st["cycle"]
            for step in STEPS:
                if step in st["done"]:
                    continue
                if (self.dir / "STOP").exists():
                    _log("STOP file: stopping before " + step)
                    return 0
                _log(f"cycle {c}: {step}")
                getattr(self, f"step_{step}")(st, c)
                st["done"].append(step)
                self.save(st)
            st["done"] = []
            self.save(st)


# ============================================================================ subprocess entry points
def _round_main(a) -> int:
    st = json.loads(Path(a.state).read_text())
    cfg = {**DEFAULTS, **st["config"]}
    from rc.flywheel.pipeline import _env_factory, _oracle_factory
    from rc.flywheel.round import InProcessStudent, RoundConfig, guild_allocation, run_round
    from rc.flywheel.sink import LeRobotSink
    from rc.flywheel.views import GhostViewMaker
    tasks = a.tasks.split(",")
    per = (st["champion"].get("eval") or {}).get("per_task", {})
    succ = {t: (per[t]["k"] / per[t]["n"] if per.get(t, {}).get("n") else 0.5) for t in tasks}
    alloc = {tasks[0]: cfg["round_episodes"]} if len(tasks) == 1 else guild_allocation(succ, cfg["round_episodes"])
    rc = RoundConfig(name=f"{cfg['name']}_c{a.cycle}", round=a.cycle, tasks=tasks, alloc=alloc,
                     seed_base=2_000_000 + a.cycle * 10_000)
    student = InProcessStudent(st["champion"]["weights"], perception=cfg["student_perception"])
    summ = run_round(rc, _env_factory, _oracle_factory, student, lambda n: LeRobotSink(n, with_ghost=True),
                     views_factory=lambda: GhostViewMaker(backend=cfg["views_backend"], seed=a.cycle))
    Path(a.out).write_text(json.dumps(summ, default=str))
    return 0


def _merge_main(a) -> int:
    from rc.flywheel.pipeline import aggregate
    out = aggregate(a.roots, a.name)
    Path(a.out).write_text(out)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rc.flywheel.overnight", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--config", required=True)
    p.add_argument("--resume", action="store_true", help="continue from state.json if it exists")
    p = sub.add_parser("status")
    p.add_argument("name")
    p = sub.add_parser("_round")
    p.add_argument("--state", required=True); p.add_argument("--cycle", type=int, required=True)
    p.add_argument("--tasks", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("_merge")
    p.add_argument("--name", required=True); p.add_argument("--out", required=True); p.add_argument("roots", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return Run(json.loads(Path(a.config).read_text())).run(a.resume)
    if a.cmd == "status":
        d = runs_dir("overnight", a.name)
        st = json.loads((d / "state.json").read_text())
        print(json.dumps({"cycle": st["cycle"], "done": st["done"], "champion": st["champion"],
                          "history": st["history"][-10:], "stop_file": (d / "STOP").exists()}, indent=2, default=str))
        return 0
    if a.cmd == "_round":
        return _round_main(a)
    return _merge_main(a)


if __name__ == "__main__":
    sys.exit(main())
