"""RSI loop for the small washer-on-bolt ACT: teacher demos -> train -> in-process eval -> hardest-failure
re-datagen -> retrain. Design and commands: docs/RSI_ACT.md. Data and checkpoints live under
$RC_STORE/rsi/<name>/ (never in git).

    python tools/rsi_act.py record  --name wob --round 0 --seeds 0-63          # teacher demos (episode tars)
    python tools/rsi_act.py build   --name wob --round 0                       # all rounds so far -> LeRobot v3
    python tools/rsi_act.py train   --name wob --round 0 --where local|modal   # round > 0 fine-tunes round-1
    python tools/rsi_act.py eval    --name wob --round 0 --seeds 5000-5015     # student rollouts, privileged stages
    python tools/rsi_act.py mine    --name wob --round 0                       # failures -> next round's plan
    python tools/rsi_act.py correct --name wob --round 1                       # run the plan (DAgger + DART demos)
    python tools/rsi_act.py loop    --name wob --rounds 3 --where modal        # all of the above, repeated

Needs RC_ENGINE (contestant pack engine/) and RC_STORE. The student sees cameras + proprio only; the teacher and
the stage labels read simulator truth (training-side only; nothing here ships in a submission).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PACK = "configs/fastener_tasks_v3"
TASKS = "cov_washer_on_bolt"
STAGES = ("start", "lifted", "over_target", "placed")


def root(name: str) -> Path:
    p = Path(os.environ.get("RC_STORE", str(Path.home() / ".rc-store"))) / "rsi" / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def rdir(name: str, rnd: int) -> Path:
    p = root(name) / f"r{rnd}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in str(text).split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def sh(cmd: list[str], log: Path | None = None, env: dict | None = None) -> None:
    print("[rsi] $ " + " ".join(str(c) for c in cmd), flush=True)
    e = {**os.environ, "PYTHONPATH": str(ROOT), **(env or {})}
    if log:
        with log.open("a") as f:
            subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT, env=e, stdout=f, stderr=subprocess.STDOUT)
    else:
        subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT, env=e)


# ------------------------------------------------------------------ student
class ActStudent:
    """A LeRobot ACT checkpoint driven exactly as trained: 3 cameras (resized like rc.data.import_episodes) +
    20-d proprio in, ABSOLUTE joint target + gripper out; joint_delta = target - current joint command."""

    def __init__(self, checkpoint: str, device: str = "cpu"):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        self.torch = torch
        pcfg = PreTrainedConfig.from_pretrained(checkpoint)
        pcfg.device = device
        self.policy = get_policy_class(pcfg.type).from_pretrained(checkpoint, config=pcfg).to(device).eval()
        self.pre, self.post = make_pre_post_processors(
            self.policy.config, pretrained_path=checkpoint,
            preprocessor_overrides={"device_processor": {"device": device}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}})
        feats = self.policy.config.input_features
        self.shapes = {k: tuple(f.shape) for k, f in feats.items() if k.startswith("observation.images.")}

    def reset(self, seed: int) -> None:
        self.torch.manual_seed(seed)
        self.policy.reset()

    def act(self, obs, q_cmd: np.ndarray) -> tuple[np.ndarray, float]:
        from PIL import Image
        torch = self.torch
        batch = {"observation.state": torch.from_numpy(np.asarray(obs.proprio.vector(), np.float32))[None],
                 "task": [obs.instruction]}
        for key, (_, h, w) in self.shapes.items():
            im = Image.fromarray(np.asarray(obs.images[key.rsplit(".", 1)[1]], np.uint8)).resize((w, h), Image.BILINEAR)
            batch[key] = torch.from_numpy(np.asarray(im).transpose(2, 0, 1).copy()).float()[None] / 255.0
        with torch.inference_mode():
            a = self.post(self.policy.select_action(self.pre(batch)))
        a = np.nan_to_num(torch.as_tensor(a).float().cpu().numpy().reshape(-1))
        from rc.oracle.fastener_geom import STEP_SAFE
        from rc.oracle.fastener_safety import govern
        # the teacher's safety governor (flange speed cap, safety box, joint margins) on the student's step
        dq = govern(np.asarray(q_cmd, float), a[:6] - q_cmd, 0.45, step_max=STEP_SAFE)
        return np.asarray(dq, float), float(np.clip(a[6], 0.0, 1.0))


class Progress:
    """Privileged progress graph for one goal part: start -> lifted -> over_target -> placed."""

    def __init__(self, cell):
        from rc.oracle.fastener_state import TruthSource
        self.truth = TruthSource(cell)
        s = self.truth.observe(0)
        self.goal = s.goals[0]
        self.z0 = float(s.parts[self.goal.part].pos[2])
        self.stage, self.stage_step, self.min_xy, self.max_lift = 0, 0, 9.9, 0.0

    def update(self, step: int, success: bool) -> None:
        s = self.truth.observe(step)
        p = s.parts[self.goal.part].pos
        tgt = s.parts[self.goal.on].pos[:2] if self.goal.on else s.seats[self.goal.seat].xy
        d = float(np.linalg.norm(np.asarray(p[:2]) - np.asarray(tgt)))
        lift = float(p[2]) - self.z0
        self.min_xy, self.max_lift = min(self.min_xy, d), max(self.max_lift, lift)
        stage = 3 if success else 2 if (lift > 0.015 and d < 0.02) else 1 if lift > 0.015 else 0
        if stage > self.stage:
            self.stage, self.stage_step = stage, step


_W: dict = {}


def _worker_cell(pack: str):
    if "cell" not in _W:
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ.setdefault(k, "1")
        import torch  # noqa: F401  before the GL context: importing it afterwards segfaults under GLFW
        from rc.sim.tabletop_env import TabletopCell
        from tools.fastener_pack import register_pack
        register_pack(str(ROOT / pack))
        _W["cell"] = TabletopCell(render=True)
    return _W["cell"]


def _worker_student(checkpoint: str) -> ActStudent:
    if _W.get("ck") != checkpoint:
        import torch
        torch.set_num_threads(1)
        _W["student"], _W["ck"] = ActStudent(checkpoint), checkpoint
    return _W["student"]


def rollout(job: dict) -> dict:
    """Student drives `handover` steps (None = whole episode); then the teacher takes over and, when `out` is set,
    the teacher's part is recorded as a correction episode (kept only if it succeeds)."""
    from rc.common.types import JointDelta
    # torch must be imported before the GL context exists (importing it afterwards segfaults under GLFW)
    student = _worker_student(job["checkpoint"]) if job.get("checkpoint") else None
    cell = _worker_cell(job["pack"])
    task, seed, max_steps = job["task"], job["seed"], job.get("max_steps", 400)
    handover = job.get("handover")
    t0 = time.time()
    obs = cell.reset(task, seed, nudge=False)
    prog = Progress(cell)
    res, steps, stall, speed_max = None, 0, 0, 0.0
    if student is not None and handover != 0:
        student.reset(seed)
        limit = max_steps if handover is None else min(handover, max_steps)
        for steps in range(1, limit + 1):
            dq, g = student.act(obs, cell.joint_command())
            res = cell.step(JointDelta(dq, g))
            obs = res.obs
            speed_max = max(speed_max, float(res.info.get("speed", 0.0)))
            prog.update(steps, bool(res.success))
            stall = stall + 1 if float(np.abs(dq).max()) < 2e-4 else 0
            if res.done or (handover is None and stall >= 60):
                break
    row = {"task": task, "seed": seed, "student_steps": steps, "success": bool(res.success) if res else False,
           "score": float(res.info.get("score", 0.0)) if res else 0.0, "stage": STAGES[prog.stage],
           "stage_step": prog.stage_step, "min_xy_mm": round(prog.min_xy * 1e3, 1),
           "max_lift_mm": round(prog.max_lift * 1e3, 1), "stalled": stall >= 60, "speed_max": round(speed_max, 3),
           "limits": (res.info.get("limits") if res else None), "handover": handover}
    if handover is not None and not (res and res.done):
        from rc.oracle.fastener_record import TarRecorder
        from rc.oracle.fastener_sim import SimRobot
        from rc.oracle.fastener_state import TruthSource
        from rc.oracle.fastener_teacher import Teacher, TeacherConfig
        cfg = TeacherConfig(noise_std=job.get("noise", 0.0), noise_prob=job.get("noise_prob", 0.0))
        teacher = Teacher(TruthSource(cell), SimRobot(cell.env), cfg, rng=np.random.default_rng(seed + 7919))
        rec = TarRecorder(Path(job["out"]), keep_failures=False) if job.get("out") else None
        if rec:
            rec.begin(cell, obs, task, job.get("save_as", seed))
        gen, t_steps, err = teacher.actions(), 0, None
        try:
            for t_steps in range(1, 1200 - steps + 1):
                dq, g = next(gen)
                res = cell.step(JointDelta(np.asarray(dq, float), float(g)))
                if rec:
                    rec.add(dq, g, res, teacher.phase, dq_clean=teacher.last_clean)
                if res.done:
                    break
        except Exception as exc:  # noqa: BLE001  a teacher that cannot recover is a dropped correction
            err = f"{type(exc).__name__}: {exc}"
        ok = bool(res.success) if res else False
        if rec:
            rec.end({"success": ok, "score": float(res.info.get("score", 0.0)) if res else 0.0,
                     "quality": float(res.info.get("quality", 0.0)) if res else 0.0,
                     "noise": {"std": cfg.noise_std, "prob": cfg.noise_prob}})
        row.update({"teacher_steps": t_steps, "teacher_success": ok, "teacher_error": err})
    row["wall_s"] = round(time.time() - t0, 1)
    return row


def run_jobs(jobs: list[dict], workers: int, timeout_s: float = 900.0) -> list[dict]:
    """A worker that dies (a GL or torch crash) never returns its job, so each job gets a deadline and a lost
    one is reported instead of hanging the pool."""
    rows, lost = [], 0
    with get_context("spawn").Pool(max(1, min(workers, len(jobs)))) as pool:
        pending = [(j, pool.apply_async(rollout, (j,))) for j in jobs]
        deadline = time.time() + timeout_s
        for i, (j, fut) in enumerate(pending, 1):
            try:
                r = fut.get(timeout=max(1.0, deadline - time.time()))
                deadline = max(deadline, time.time() + timeout_s / 3)
            except Exception as exc:  # noqa: BLE001  timeout or a job that raised
                lost += 1
                print(f"[rsi] [{i}/{len(jobs)}] LOST {j['task']} seed {j['seed']}: {type(exc).__name__} {exc}", flush=True)
                continue
            rows.append(r)
            print(f"[rsi] [{i}/{len(jobs)}] {json.dumps(r)}", flush=True)
    if lost:
        print(f"[rsi] {lost}/{len(jobs)} jobs lost", flush=True)
    return sorted(rows, key=lambda r: (r["task"], r["seed"], r.get("handover") or 0))


def checkpoint(name: str, rnd: int) -> str:
    return str(rdir(name, rnd) / "train" / "checkpoints" / "last" / "pretrained_model")


# ------------------------------------------------------------------ stages
def cmd_record(a) -> None:
    out = rdir(a.name, a.round) / "episodes"
    sh([sys.executable, "tools/teacher_fastener.py", "record", "--pack", a.pack, "--tasks", a.tasks, "--seeds",
        a.seeds, "--workers", a.workers, "--no-nudge", "--out", out, "--noise", a.noise, "--noise-prob", a.noise_prob],
       env={"RC_MAX_WORKERS": str(a.workers)})


def cmd_build(a) -> Path:
    """Aggregate every round's archives (r0..round) into one LeRobot v3 dataset (DAgger aggregation)."""
    agg = rdir(a.name, a.round) / "agg"
    n = 0
    for r in range(a.round + 1):
        for tar in sorted((rdir(a.name, r) / "episodes").glob("*/*.tar")):
            dst = agg / tar.parent.name / f"r{r}_{tar.name}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                dst.symlink_to(tar)
            n += 1
    ds = rdir(a.name, a.round) / f"{a.name}_r{a.round}"
    if (ds / "meta" / "info.json").exists() and not a.force:
        print(f"[rsi] dataset {ds} exists (use --force to rebuild)")
        return ds
    sh([sys.executable, "-m", "rc.data.import_episodes", "--src", agg, "--out", ds, "--action-source", "teacher",
        "--workers", a.workers, "--vcodec", a.vcodec])
    print(f"[rsi] dataset {ds}: {n} archives from rounds 0..{a.round}")
    return ds


def cmd_train(a) -> dict:
    ds = rdir(a.name, a.round) / f"{a.name}_r{a.round}"
    out = rdir(a.name, a.round) / "train"
    done = rdir(a.name, a.round) / "train_result.json"
    if done.exists() and not a.force:
        print(f"[rsi] round {a.round} already trained (use --force to retrain)")
        return json.loads(done.read_text())
    if out.exists():
        import shutil
        shutil.rmtree(out)
    init = checkpoint(a.name, a.round - 1) if a.round > 0 and not a.scratch else None
    steps = a.steps if a.round == 0 or a.scratch else a.ft_steps
    if a.where == "local":
        spec = {"backbone": "act", "dataset_root": str(ds), "dataset_repo_id": f"local/{ds.name}", "views": "auto",
                "steps": steps, "batch_size": a.batch_size, "chunk_size": a.chunk, "n_action_steps": a.n_action_steps,
                "output_dir": str(out), "device": a.device, "num_workers": 4, "save_freq": steps, "init_from": init,
                "val_frac": a.val_frac}
        sp = rdir(a.name, a.round) / "train_spec.json"
        sp.write_text(json.dumps(spec, indent=2))
        sh([sys.executable, "rc/train/act_ddp_entry.py", sp], log=rdir(a.name, a.round) / "train.log")
        res = json.loads((out / "ghost_train_result.json").read_text())
        if res.get("val_episodes"):
            from rc.train.act_val import val_loss
            res.update(val_loss(res["checkpoint"], str(ds), res["val_episodes"], f"local/{ds.name}", device=a.device))
    else:
        run = f"act-{a.name}-r{a.round}-{time.strftime('%H%M%S', time.gmtime())}"
        vol_ds = f"lerobot/rsi/{a.name}_r{a.round}"
        sh(["modal", "volume", "put", "ghost-store", ds, "/" + vol_ds, "--force"])
        spec = {"dataset_volume_path": vol_ds, "name": run, "steps": steps, "batch_size": a.batch_size,
                "chunk_size": a.chunk, "n_action_steps": a.n_action_steps, "val_frac": a.val_frac,
                "num_gpus": a.num_gpus}
        if init:
            prev = json.loads((rdir(a.name, a.round - 1) / "train_result.json").read_text())
            spec["init_from"] = f"/store/runs/{prev['name']}/checkpoints/last/pretrained_model"
        sh(["modal", "run", "rc/train/modal_act.py", "--spec-json", json.dumps(spec)],
           log=rdir(a.name, a.round) / "train.log")
        (out / "checkpoints" / "last").mkdir(parents=True, exist_ok=True)     # `last` on the volume is a symlink
        sh(["modal", "volume", "get", "ghost-store", f"runs/{run}/checkpoints/{steps:06d}/pretrained_model",
            out / "checkpoints" / "last", "--force"])
        sh(["modal", "volume", "get", "ghost-store", f"runs/{run}/ghost_train_result.json", out, "--force"])
        res = json.loads((out / "ghost_train_result.json").read_text())
    res.pop("spec", None)
    (rdir(a.name, a.round) / "train_result.json").write_text(json.dumps(res, indent=2))
    print("[rsi] train: " + json.dumps(res))
    return res


def cmd_eval(a) -> dict:
    jobs = [{"pack": a.pack, "task": t, "seed": s, "checkpoint": checkpoint(a.name, a.round), "max_steps": a.max_steps}
            for t in a.tasks.split(",") for s in parse_seeds(a.eval_seeds)]
    rows = run_jobs(jobs, a.workers)
    n, ok = len(rows), sum(r["success"] for r in rows)
    summary = {"round": a.round, "n": n, "success": ok, "rate": round(ok / max(n, 1), 3),
               "mean_score": round(float(np.mean([r["score"] for r in rows])), 2),
               "by_stage": {s: sum(r["stage"] == s for r in rows) for s in STAGES},
               "median_min_xy_mm": float(np.median([r["min_xy_mm"] for r in rows])),
               "stops": sum(bool((r["limits"] or {}).get("protective_stop")) for r in rows)}
    (rdir(a.name, a.round) / "eval.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print("[rsi] eval: " + json.dumps(summary))
    return summary


def cmd_mine(a) -> dict:
    """Failure-targeted plan for round+1. Hardest first = failures that got least far in the progress graph.
    Per failed seed: DAgger hand-overs (student drives to just before, and to half of, the step where its last
    stage was reached; the teacher finishes and only its part is recorded) + DART-noise teacher demos of the same
    scene. Budget is split by stage weakness (GUILD-style), and every round adds a few fresh seeds."""
    ev = json.loads((rdir(a.name, a.round) / "eval.json").read_text())
    fails = sorted((r for r in ev["rows"] if not r["success"]),
                   key=lambda r: (STAGES.index(r["stage"]), -r["min_xy_mm"]))
    jobs: list[dict] = []
    for r in fails[: a.max_fail]:
        last = r["stage_step"] if r["stage"] != "start" else min(r["student_steps"], 40)
        for h in sorted({max(0, last - a.back), max(0, last // 2)}):
            jobs.append({"task": r["task"], "seed": r["seed"], "handover": h, "kind": "dagger"})
        for k in range(a.dart):
            jobs.append({"task": r["task"], "seed": r["seed"], "handover": 0, "kind": "dart", "noise": 0.01,
                         "noise_prob": 0.05, "variant": k})
    fresh = [{"task": t, "seed": a.fresh_base + 1000 * (a.round + 1) + i, "handover": 0, "kind": "fresh"}
             for t in a.tasks.split(",") for i in range(a.fresh)]
    plan = {"from_round": a.round, "failures": len(fails), "targeted": len(fails[: a.max_fail]),
            "hardest": [{k: r[k] for k in ("task", "seed", "stage", "min_xy_mm")} for r in fails[:8]],
            "jobs": jobs + fresh}
    (rdir(a.name, a.round + 1) / "plan.json").write_text(json.dumps(plan, indent=2))
    print(f"[rsi] mine: {len(fails)} failures -> {len(jobs)} targeted + {len(fresh)} fresh jobs for round {a.round + 1}")
    return plan


def cmd_correct(a) -> list[dict]:
    plan = json.loads((rdir(a.name, a.round) / "plan.json").read_text())
    out = rdir(a.name, a.round) / "episodes"
    jobs = []
    for i, j in enumerate(plan["jobs"]):
        jobs.append({**j, "pack": a.pack, "out": str(out), "save_as": f"{j['seed']}_{j['kind']}{i}",
                     "checkpoint": checkpoint(a.name, a.round - 1) if j["handover"] else None})
    rows = run_jobs(jobs, a.workers)
    kept = sum(bool(r.get("teacher_success")) for r in rows)
    (rdir(a.name, a.round) / "correct.json").write_text(json.dumps({"kept": kept, "rows": rows}, indent=2))
    print(f"[rsi] correct: {kept}/{len(rows)} correction episodes kept in {out}")
    return rows


def cmd_loop(a) -> None:
    ledger = root(a.name) / "ledger.jsonl"
    for rnd in range(a.start, a.start + a.rounds):
        a.round = rnd
        t0 = time.time()
        if rnd == 0:
            if not any((rdir(a.name, 0) / "episodes").glob("*/*.tar")):
                cmd_record(a)
        else:
            cmd_correct(a)
        cmd_build(a)
        tr = cmd_train(a)
        ev = cmd_eval(a)
        plan = cmd_mine(a)
        row = {"round": rnd, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "eval": ev,
               "train": {k: tr.get(k) for k in ("checkpoint", "wall_s", "val_loss", "val_l1", "train_episodes", "name")},
               "next_jobs": len(plan["jobs"]), "wall_s": round(time.time() - t0, 1), "human_labels": 0}
        with ledger.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print("[rsi] ledger: " + json.dumps(row), flush=True)
        if ev["rate"] >= a.target:
            break


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["record", "build", "train", "eval", "mine", "correct", "loop"])
    ap.add_argument("--name", default="wob")
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--pack", default=PACK)
    ap.add_argument("--tasks", default=TASKS)
    ap.add_argument("--seeds", default="0-63", help="round-0 teacher demo seeds")
    ap.add_argument("--eval-seeds", default="5000-5015", help="held-out student rollout seeds (same every round)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--vcodec", default="libsvtav1", help="dataset video codec (h264_nvenc needs an NVIDIA GPU)")
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--noise-prob", type=float, default=0.0)
    ap.add_argument("--where", default="local", choices=["local", "modal"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--ft-steps", type=int, default=1500, help="fine-tune steps for rounds > 0")
    ap.add_argument("--force", action="store_true", help="redo build/train stages that already have results")
    ap.add_argument("--scratch", action="store_true", help="retrain from scratch on the aggregate each round")
    ap.add_argument("--batch-size", type=int, default=32, help="per GPU")
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--n-action-steps", type=int, default=8)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--max-steps", type=int, default=400, help="student rollout cap (teacher needs ~120)")
    ap.add_argument("--max-fail", type=int, default=16, help="failed seeds targeted per round")
    ap.add_argument("--back", type=int, default=15, help="hand over this many steps before the last stage reached")
    ap.add_argument("--dart", type=int, default=1, help="DART-noise teacher demos per failed seed")
    ap.add_argument("--fresh", type=int, default=4, help="fresh-seed teacher demos per task per round")
    ap.add_argument("--fresh-base", type=int, default=100000)
    ap.add_argument("--target", type=float, default=0.9, help="stop the loop at this student success rate")
    a = ap.parse_args()
    a.workers = int(a.workers)
    {"record": cmd_record, "build": cmd_build, "train": cmd_train, "eval": cmd_eval, "mine": cmd_mine,
     "correct": cmd_correct, "loop": cmd_loop}[a.cmd](a)


if __name__ == "__main__":
    main()
