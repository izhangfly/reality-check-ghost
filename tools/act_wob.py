"""Washer-on-bolt ACT spike: teacher demos -> small state-based ACT -> in-engine smoke eval.

One specialist skill (a washer dropped over a standing bolt), learned from `rc/oracle/fastener_teacher.py`
in the in-process engine. State-based, no images: the policy reads the 20-d proprio plus the washer and
bolt poses (truth here; at judge time they would come from perception, like the teacher's FastenerState).

    export RC_ENGINE=$RC_STORE/org/reality-check-practice/engine
    python tools/act_wob.py gen   --seeds 0-79 --workers 4 --out $RC_STORE/data/act_wob/demos.npz
    python tools/act_wob.py train --data $RC_STORE/data/act_wob/demos.npz --out $RC_STORE/runs/act_wob/v0 --steps 6000
    python tools/act_wob.py export --data a.npz,b.npz --out $RC_STORE/lerobot/act_wob_state_v1   # LeRobot v3, no videos
    python tools/act_wob.py check --root $RC_STORE/lerobot/act_wob_state_v1                     # dataset validity smoke
    python tools/act_wob.py eval  --ckpt $RC_STORE/runs/act_wob/v0/act_wob.pt --seeds 1000-1007 --teacher

Heavy outputs (demos, checkpoints) go under RC_STORE, never in the repo.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PACK = str(ROOT / "configs" / "fastener_tasks_v3")
TASKS = "cov_washer_on_bolt,cov3_washer_m16_on_bolt"
STATE_DIM, ENV_DIM, ACT_DIM = 20, 15, 7
DQ_MAX = 0.05          # the engine's per-step joint clamp


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


_CELL = None


def _cell():
    global _CELL
    if _CELL is None:
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ.setdefault(k, "1")
        from rc.sim.tabletop_env import TabletopCell
        from tools.fastener_pack import register_pack
        register_pack(PACK)
        _CELL = TabletopCell(render=False)
    return _CELL


def env_features(truth, step: int, proprio: np.ndarray) -> np.ndarray:
    """washer pos, bolt pos, bolt axis, ee - washer, ee - bolt (observation frame), from a StateSource."""
    s = truth.observe(step)
    g = next(g for g in s.goals if g.on)
    w, b = s.parts[g.part], s.parts[g.on]
    ee = np.asarray(proprio[13:16], float)
    return np.concatenate([w.pos, b.pos, b.axis, ee - w.pos, ee - b.pos]).astype(np.float32)


class NpzRecorder:
    """Same begin/add/end hooks as rc.oracle.fastener_record.TarRecorder, state only."""

    def __init__(self):
        self.episode = None

    def begin(self, cell, obs, task_id, seed):
        from rc.oracle.fastener_state import TruthSource
        self.cell, self.truth = cell, TruthSource(cell)
        p = np.asarray(obs.proprio.vector(), np.float32)
        self.state, self.env = [p], [env_features(self.truth, 0, p)]
        self.action, self.phase = [], []
        self._prev = np.asarray(cell.joint_command(), float).copy()

    def add(self, dq, grip, res, phase, dq_clean=None):
        clean = np.clip(np.asarray(dq if dq_clean is None else dq_clean, float), -DQ_MAX, DQ_MAX)
        # label = absolute joint target the teacher intended from the command it was at (DART under noise)
        self.action.append(np.concatenate([self._prev + clean, [grip]]).astype(np.float32))
        self._prev = np.asarray(self.cell.joint_command(), float).copy()
        p = np.asarray(res.obs.proprio.vector(), np.float32)
        self.state.append(p)
        self.env.append(env_features(self.truth, len(self.action), p))
        self.phase.append(phase)

    def end(self, result):
        if result["success"]:
            n = len(self.action)
            self.episode = {"state": np.stack(self.state[:n]), "env": np.stack(self.env[:n]),
                            "action": np.stack(self.action)}


def _gen_job(args):
    task, seed, noise, noise_prob = args
    from rc.oracle.fastener_teacher import TeacherConfig, run_episode
    rec = NpzRecorder()
    try:
        r = run_episode(_cell(), task, seed, nudge=False, recorder=rec,
                        cfg=TeacherConfig(noise_std=noise, noise_prob=noise_prob))
    except Exception as exc:  # noqa: BLE001
        r = {"success": False, "score": 0.0, "steps": 0, "error": f"{type(exc).__name__}: {exc}"}
    row = {"task": task, "seed": seed, "success": bool(r["success"]), "score": float(r["score"]),
           "steps": int(r["steps"]), "quality": float(r.get("quality", 0.0)), "error": r.get("error")}
    return row, rec.episode


def cmd_gen(a):
    jobs = [(t, s, a.noise, a.noise_prob) for t in a.tasks.split(",") for s in parse_seeds(a.seeds)]
    rows, eps = [], []
    t0 = time.time()
    with get_context("spawn").Pool(a.workers) as pool:
        for i, (row, ep) in enumerate(pool.imap_unordered(_gen_job, jobs, chunksize=1)):
            rows.append(row)
            if ep is not None:
                eps.append((row, ep))
            print(f"[{i + 1}/{len(jobs)}] {row['task']} seed {row['seed']}: {'OK ' if row['success'] else 'FAIL'} "
                  f"{row['score']:.1f} pts {row['steps']} steps {row['error'] or ''}", flush=True)
    eps.sort(key=lambda e: (e[0]["task"], e[0]["seed"]))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lens = np.array([len(e["action"]) for _, e in eps])
    np.savez_compressed(out, state=np.concatenate([e["state"] for _, e in eps]),
                        env=np.concatenate([e["env"] for _, e in eps]),
                        action=np.concatenate([e["action"] for _, e in eps]), lengths=lens,
                        meta=json.dumps({"rows": [r for r, _ in eps], "noise": a.noise, "noise_prob": a.noise_prob}))
    print(f"{len(eps)}/{len(jobs)} successful episodes, {int(lens.sum())} frames, mean {lens.mean():.0f} steps, "
          f"{time.time() - t0:.0f}s -> {out}")


ENV_NAMES = ([f"washer.{a}" for a in "xyz"] + [f"bolt.{a}" for a in "xyz"] + [f"bolt_axis.{a}" for a in "xyz"]
             + [f"ee_minus_washer.{a}" for a in "xyz"] + [f"ee_minus_bolt.{a}" for a in "xyz"])
INSTRUCTION = {"cov_washer_on_bolt": "Put the washer onto the standing bolt.",
               "cov3_washer_m16_on_bolt": "Put the small washer onto the standing bolt."}


def cmd_export(a):
    """State-only npz demos -> LeRobot v3 dataset (no videos): observation.state, observation.environment_state, action."""
    import shutil

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from rc.data.import_episodes import ACT_NAMES, STATE_NAMES
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    feats = {"observation.state": {"dtype": "float32", "shape": (STATE_DIM,), "names": STATE_NAMES},
             "observation.environment_state": {"dtype": "float32", "shape": (ENV_DIM,), "names": ENV_NAMES},
             "action": {"dtype": "float32", "shape": (ACT_DIM,), "names": ACT_NAMES}}
    ds = LeRobotDataset.create(repo_id=f"local/{out.name}", fps=20, features=feats, root=out,
                               robot_type="ur12e_2f140", use_videos=False)
    n = frames = 0
    with (out / "episodes_meta.jsonl").open("w") as mf:
        for path in a.data.split(","):
            d = np.load(path)
            meta = json.loads(str(d["meta"]))
            i = 0
            for row, T in zip(meta["rows"], d["lengths"]):
                if a.limit and n >= a.limit:
                    break
                for t in range(i, i + int(T)):
                    ds.add_frame({"observation.state": d["state"][t], "observation.environment_state": d["env"][t],
                                  "action": d["action"][t], "task": INSTRUCTION.get(row["task"], row["task"])})
                ds.save_episode()
                mf.write(json.dumps({"episode_index": n, "source": path, "noise": meta["noise"], **row}) + "\n")
                i += int(T)
                n += 1
                frames += int(T)
    ds.finalize()
    print(json.dumps({"episodes": n, "frames": frames, "root": str(out)}))


def cmd_check(a):
    """Dataset validity smoke: load with LeRobotDataset, read frames from every episode end, check shapes and labels."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(f"local/{Path(a.root).name}", root=a.root)
    info = {"episodes": ds.num_episodes, "frames": ds.num_frames, "fps": ds.fps,
            "features": {k: list(v["shape"]) for k, v in ds.features.items() if k.startswith(("observation", "action"))}}
    rng = np.random.default_rng(0)
    idx = sorted({0, ds.num_frames - 1, *rng.integers(0, ds.num_frames, a.samples).tolist()})
    worst = 0.0
    for i in idx:
        it = ds[i]
        for k, v in it.items():
            if k.startswith(("observation", "action")):
                assert np.isfinite(np.asarray(v)).all(), (i, k)
        # the absolute joint target is one clamped step from the measured joints
        worst = max(worst, float(np.abs(np.asarray(it["action"][:6]) - np.asarray(it["observation.state"][:6])).max()))
        assert 0.0 <= float(it["action"][6]) <= 1.0, (i, float(it["action"][6]))
    info.update({"sampled": len(idx), "max_abs_target_minus_joint_rad": round(worst, 4),
                 "image_keys": [k for k in ds.features if k.startswith("observation.images")]})
    assert worst < 0.5, worst
    print(json.dumps(info, indent=1))
    print("DATASET OK")


def make_policy(cfg: dict, device: str = "cpu"):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    conf = ACTConfig(
        input_features={"observation.state": PolicyFeature(FeatureType.STATE, (STATE_DIM,)),
                        "observation.environment_state": PolicyFeature(FeatureType.ENV, (ENV_DIM,))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (ACT_DIM,))},
        chunk_size=cfg["chunk"], n_action_steps=cfg["chunk"], dim_model=cfg["dim"], n_heads=4,
        dim_feedforward=4 * cfg["dim"], n_encoder_layers=cfg["enc"], n_decoder_layers=cfg["dec"],
        use_vae=False, dropout=0.0, device=device)
    return ACTPolicy(conf)


def cmd_train(a):
    import torch
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    ds = [np.load(p) for p in a.data.split(",")]
    state, env, action, lens = (np.concatenate([d[k] for d in ds]) for k in ("state", "env", "action", "lengths"))
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    ends = starts + lens
    ep_end = np.repeat(ends, lens)                       # per frame: end index of its episode
    stats = {k: (v.mean(0), np.maximum(v.std(0), 1e-4)) for k, v in (("state", state), ("env", env), ("action", action))}
    S = torch.tensor((state - stats["state"][0]) / stats["state"][1], dtype=torch.float32, device=dev)
    E = torch.tensor((env - stats["env"][0]) / stats["env"][1], dtype=torch.float32, device=dev)
    A = torch.tensor((action - stats["action"][0]) / stats["action"][1], dtype=torch.float32, device=dev)
    ep_end_t = torch.tensor(ep_end, device=dev)
    cfg = {"chunk": a.chunk, "dim": a.dim, "enc": a.enc, "dec": a.dec}
    policy = make_policy(cfg, dev).to(dev)
    policy.train()
    n_params = sum(p.numel() for p in policy.parameters())
    opt = torch.optim.AdamW(policy.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    offs = torch.arange(a.chunk, device=dev)
    print(f"{len(lens)} episodes, {len(S)} frames, {n_params / 1e6:.2f} M params, chunk {a.chunk}, device {dev}", flush=True)
    t0, run = time.time(), 0.0

    def save():
        torch.save({"model": {k: v.cpu() for k, v in policy.state_dict().items()}, "cfg": cfg,
                    "stats": {k: [m.tolist(), s.tolist()] for k, (m, s) in stats.items()},
                    "data": str(a.data), "steps": step}, out / "act_wob.pt")

    for step in range(1, a.steps + 1):
        idx = torch.randint(0, len(S), (a.batch,), device=dev)
        j = idx[:, None] + offs[None]
        pad = j >= ep_end_t[idx][:, None]
        j = torch.minimum(j, ep_end_t[idx][:, None] - 1)
        batch = {"observation.state": S[idx] + a.state_noise * torch.randn(a.batch, STATE_DIM, device=dev),
                 "observation.environment_state": E[idx] + a.state_noise * torch.randn(a.batch, ENV_DIM, device=dev),
                 "action": A[j], "action_is_pad": pad}
        loss, _ = policy.forward(batch)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        opt.step()
        sched.step()
        run = loss.item() if step == 1 else 0.98 * run + 0.02 * loss.item()
        if step % a.log == 0 or step == a.steps:
            print(f"step {step}/{a.steps} l1 {run:.4f} {step / (time.time() - t0):.1f} it/s", flush=True)
        if step % a.save == 0 or step == a.steps:
            save()
    print("saved", out / "act_wob.pt")


class ActRunner:
    """Chunked receding-horizon execution of a checkpoint: predict `chunk` targets, run `execute`, re-plan."""

    def __init__(self, ckpt: str, execute: int = 4):
        import torch
        self.torch = torch
        torch.set_num_threads(1)
        c = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.policy = make_policy(c["cfg"])
        self.policy.load_state_dict(c["model"])
        self.policy.eval()
        self.stats = {k: (np.array(m, np.float32), np.array(s, np.float32)) for k, (m, s) in c["stats"].items()}
        self.execute = execute
        self.queue: list[np.ndarray] = []

    def reset(self):
        self.queue = []

    def act(self, proprio: np.ndarray, env: np.ndarray) -> np.ndarray:
        if not self.queue:
            t = self.torch
            n = lambda v, k: t.tensor((v - self.stats[k][0]) / self.stats[k][1], dtype=t.float32)[None]  # noqa: E731
            with t.no_grad():
                chunk = self.policy.predict_action_chunk({"observation.state": n(proprio, "state"),
                                                          "observation.environment_state": n(env, "env")})[0].numpy()
            chunk = chunk * self.stats["action"][1] + self.stats["action"][0]
            self.queue = list(chunk[:self.execute])
        return self.queue.pop(0)


_RUNNER = None


def _eval_job(args):
    task, seed, ckpt, execute, max_steps, teacher = args
    cell = _cell()
    if teacher:
        from rc.oracle.fastener_teacher import run_episode
        r = run_episode(cell, task, seed, nudge=False, max_steps=max_steps)
        return {"task": task, "seed": seed, "who": "teacher", "success": bool(r["success"]),
                "score": float(r["score"]), "steps": int(r["steps"]), "quality": float(r.get("quality", 0.0))}
    global _RUNNER
    if _RUNNER is None:
        _RUNNER = ActRunner(ckpt, execute)
    from rc.common.types import JointDelta
    from rc.oracle.fastener_state import TruthSource
    obs = cell.reset(task, seed, nudge=False)
    truth = TruthSource(cell)
    _RUNNER.reset()
    res, steps, err = None, 0, None
    p = np.asarray(obs.proprio.vector(), np.float32)
    try:
        for steps in range(1, max_steps + 1):
            a = _RUNNER.act(p, env_features(truth, steps - 1, p))
            dq = np.clip(a[:6] - np.asarray(cell.joint_command(), float), -DQ_MAX, DQ_MAX)
            res = cell.step(JointDelta(dq, float(np.clip(a[6], 0.0, 1.0))))
            p = np.asarray(res.obs.proprio.vector(), np.float32)
            if res.done:
                break
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    info = res.info if res is not None else {}
    e = env_features(truth, steps, p)
    return {"task": task, "seed": seed, "who": "act", "success": bool(res.success) if res else False,
            "score": float(info.get("score", 0.0)), "steps": steps, "quality": float(info.get("quality", 0.0)),
            "washer_bolt_xy_mm": round(float(np.linalg.norm(e[0:2] - e[3:5])) * 1000, 1),
            "washer_z_mm": round(float(e[2]) * 1000, 1), "error": err}


def cmd_eval(a):
    seeds = parse_seeds(a.seeds)
    jobs = [(t, s, a.ckpt, a.execute, a.max_steps, False) for t in a.tasks.split(",") for s in seeds]
    if a.teacher:
        jobs += [(t, s, a.ckpt, a.execute, a.max_steps, True) for t in a.tasks.split(",") for s in seeds]
    rows = []
    with get_context("spawn").Pool(a.workers) as pool:
        for r in pool.imap_unordered(_eval_job, jobs, chunksize=1):
            rows.append(r)
            print(json.dumps(r), flush=True)
    summary = {}
    for who in ("act", "teacher"):
        for t in a.tasks.split(","):
            rs = [r for r in rows if r["who"] == who and r["task"] == t]
            if rs:
                ok = [r for r in rs if r["success"]]
                summary[f"{who}:{t}"] = {"success": f"{len(ok)}/{len(rs)}",
                                         "mean_score": round(float(np.mean([r["score"] for r in rs])), 2),
                                         "mean_steps_success": round(float(np.mean([r["steps"] for r in ok])), 1) if ok else None,
                                         "mean_quality_success": round(float(np.mean([r["quality"] for r in ok])), 3) if ok else None}
    print(json.dumps(summary, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"summary": summary, "rows": sorted(rows, key=lambda r: (r["who"], r["task"], r["seed"])),
                                           "args": vars(a)}, indent=1, default=str))
        print("wrote", a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--tasks", default=TASKS)
    g.add_argument("--seeds", default="0-79")
    g.add_argument("--workers", type=int, default=4)
    g.add_argument("--noise", type=float, default=0.0, help="joint-delta noise std (rad), bursts; labels stay clean")
    g.add_argument("--noise-prob", type=float, default=0.0)
    g.add_argument("--out", required=True)
    g.set_defaults(fn=cmd_gen)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True, help="demos.npz[,more.npz]")
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=6000)
    t.add_argument("--batch", type=int, default=256)
    t.add_argument("--lr", type=float, default=5e-4)
    t.add_argument("--chunk", type=int, default=16)
    t.add_argument("--dim", type=int, default=256)
    t.add_argument("--enc", type=int, default=2)
    t.add_argument("--dec", type=int, default=1)
    t.add_argument("--state-noise", type=float, default=0.0, help="Gaussian noise on normalised inputs")
    t.add_argument("--threads", type=int, default=6)
    t.add_argument("--device", default="auto")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--log", type=int, default=200)
    t.add_argument("--save", type=int, default=1000)
    t.set_defaults(fn=cmd_train)
    e = sub.add_parser("eval")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--tasks", default=TASKS)
    e.add_argument("--seeds", default="1000-1007")
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--execute", type=int, default=4, help="actions run from each predicted chunk before re-planning")
    e.add_argument("--max-steps", type=int, default=1200)
    e.add_argument("--teacher", action="store_true", help="also run the scripted teacher on the same seeds")
    e.add_argument("--out", default="")
    e.set_defaults(fn=cmd_eval)
    x = sub.add_parser("export")
    x.add_argument("--data", required=True, help="demos.npz[,more.npz]")
    x.add_argument("--out", required=True, help="absolute dataset root (outside the repo)")
    x.add_argument("--limit", type=int, default=0)
    x.set_defaults(fn=cmd_export)
    c = sub.add_parser("check")
    c.add_argument("--root", required=True, help="LeRobot v3 dataset root")
    c.add_argument("--samples", type=int, default=64)
    c.set_defaults(fn=cmd_check)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
