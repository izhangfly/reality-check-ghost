"""Closed-loop evaluation of a trained SmolVLA checkpoint in the real-cell engine, official points, on Modal CPU.

The policy runs every step exactly as it would behind /act: three 640x360 views resized to the training size, the
20-d proprio, the instruction; SmolVLA's queue serves n_action_steps actions per inference. Actions are absolute
joint targets (as imported by rc.data.import_episodes); the policy keeps its own command (start pose + the deltas it
sent, which is what the training labels were relative to) and sends target - command, clipped to 0.05 rad.

    modal run --detach tools/modal_eval_vla.py --run vla-a-8xh100 --out $RC_STORE/runs/vla/vla_a_eval.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ.get("RC_ENGINE", "/Volumes/YES/rc/org/reality-check-contestants/engine"))
IGNORE = [".git", ".board", ".secrets", "**/__pycache__", "**/*.pyc", ".venv", "results", "_plan", "**/.DS_Store",
          "**/*.mp4", "docs", "portal"]
MAX_DELTA = 0.05
TCP_STEP = 0.40 * 0.05     # speed governor: at most 0.40 m/s at the tool per 50 ms step (engine stop at 0.6)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .uv_pip_install("lerobot[smolvla]==0.7.0", "transformers==5.22.2", "mujoco==4.0.1", "pyyaml", "scipy",
                    "opencv-python-headless", "huggingface_hub")
    .env({"RC_ENGINE": "/engine", "RC_STORE": "/tmp/rc", "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa",
          "HF_HOME": "/vol/hf", "PYTHONPATH": "/repo"})
    .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)
vol = modal.Volume.from_name("ghost-store", create_if_missing=True)
app = modal.App("ghost-eval-vla", image=image)


def find_checkpoint(run: str, step: str = "") -> Path:
    runs = sorted(p for p in Path("/vol/runs").glob(f"{run}__*") if (p / "checkpoints").is_dir())
    if not runs:
        raise FileNotFoundError(f"no run {run}__* with checkpoints under /vol/runs")
    ck = runs[-1] / "checkpoints"
    steps = sorted((p for p in ck.iterdir() if p.name.isdigit()), key=lambda p: int(p.name))
    pick = next((p for p in steps if p.name == step.zfill(6)), steps[-1]) if step else steps[-1]
    return pick / "pretrained_model"


@app.function(cpu=8, memory=16384, timeout=3600, volumes={"/vol": vol}, max_containers=64, retries=1)
def episode(job: dict) -> dict:
    sys.path[:0] = ["/repo", "/repo/tools", "/repo/submission/teacher"]
    import numpy as np
    import torch
    from ghost.arm import NumpyArm
    from PIL import Image

    torch.set_num_threads(8)
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    from rc.common.types import JointDelta
    from rc.sim.tabletop_env import TabletopCell

    global _CTX
    if "_CTX" not in globals():
        from tools.fastener_pack import register_pack
        register_pack(Path("/repo/configs/fastener_tasks_v3"))
        path = find_checkpoint(job["run"], job.get("step", ""))
        policy = SmolVLAPolicy.from_pretrained(str(path)).eval()
        pre, post = make_pre_post_processors(policy.config, pretrained_path=str(path),
                                             preprocessor_overrides={"device_processor": {"device": "cpu"}})
        keys = [k for k in policy.config.input_features if k.startswith("observation.images.")]
        hw = tuple(policy.config.input_features[keys[0]].shape[1:])
        _CTX = (TabletopCell(render=True), policy, pre, post, keys, hw, str(path), NumpyArm())
    cell, policy, pre, post, keys, (h, w), path, arm = _CTX

    t0 = time.time()
    obs = cell.reset(job["task"], job["seed"])
    policy.reset()
    cmd = np.asarray(obs.proprio.joint_pos, float).copy()
    res, steps, infer_s, governed = None, 0, 0.0, 0
    for _ in range(cell.episode_length):
        batch = {k: torch.from_numpy(np.asarray(Image.fromarray(obs.images[k.rsplit(".", 1)[1]]).resize((w, h), Image.BILINEAR),
                                                np.float32).transpose(2, 0, 1) / 255.0) for k in keys}
        batch["observation.state"] = torch.as_tensor(obs.proprio.vector(), dtype=torch.float32)
        batch["task"] = obs.instruction or job["task"]
        ti = time.time()
        with torch.inference_mode():
            a = post(policy.select_action(pre(batch)))
        infer_s += time.time() - ti
        a = torch.as_tensor(a).float().reshape(-1).numpy()
        delta = np.clip(a[:6] - cmd, -MAX_DELTA, MAX_DELTA)
        move = float(np.linalg.norm(arm.fk(cmd + delta)[0] - arm.fk(cmd)[0]))
        if move > TCP_STEP:
            delta = delta * (TCP_STEP / move)
            governed += 1
        grip = float(np.clip(a[6], 0.0, 1.0))
        res = cell.step(JointDelta([float(v) for v in delta], grip))
        cmd = cell.joint_command() if hasattr(cell, "joint_command") else cmd + delta
        obs, steps = res.obs, steps + 1
        if res.done:
            break
    ev = cell.evaluation()
    return {**job, "success": bool(res.success), "points": round(float(res.info["score"]), 2), "steps": steps,
            "goals_met": int(sum(bool(g.met) for g in ev.goals)), "goals": len(ev.goals),
            "protective_stop": str(getattr(cell.env, "protective_stop", None) or ""),
            "governed_steps": governed, "wall_s": round(time.time() - t0, 1), "infer_s": round(infer_s, 1), "checkpoint": path}


STANDINS = ["cov_bolt_m16_tray", "cov_nut_m30_pocket", "cov_bolt_m24_hole", "cov_washer_tray", "cov_nut_tray",
            "cov2_clutter_to_tray", "cov_washer_over_bore_m30", "cov_two_bolts_ordered"]


@app.local_entrypoint()
def main(run: str, step: str = "", seeds: str = "9000-9011", out: str = "", standin_seed: int = 9100):
    a, b = (int(x) for x in seeds.split("-"))
    jobs = [{"run": run, "step": step, "task": t, "seed": s, "slice": "public"}
            for t in ("bolt_to_tray", "bolt_and_nut_to_fixture") for s in range(a, b + 1)]
    jobs += [{"run": run, "step": step, "task": t, "seed": standin_seed, "slice": "standin"} for t in STANDINS]
    print(f"[eval-vla] {len(jobs)} episodes, run {run}", flush=True)
    rows = []
    for r in episode.map(jobs, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            print(f"[eval-vla] error: {r!r}"[:400], flush=True)
            continue
        rows.append(r)
        print(f"[{len(rows)}/{len(jobs)}] {r['slice']:7s} {r['task']:26s} s{r['seed']} ok={r['success']} "
              f"{r['points']:6.1f} pts goals {r['goals_met']}/{r['goals']} {r['steps']} st {r['protective_stop']} "
              f"infer {r['infer_s']} s", flush=True)
    summary = {}
    for sl in ("public", "standin"):
        rs = [r for r in rows if r["slice"] == sl]
        if rs:
            summary[sl] = {"n": len(rs), "success": sum(r["success"] for r in rs),
                           "mean_points": round(sum(r["points"] for r in rs) / len(rs), 2)}
    for t in ("bolt_to_tray", "bolt_and_nut_to_fixture"):
        rs = [r for r in rows if r["task"] == t]
        if rs:
            summary[t] = {"n": len(rs), "success": sum(r["success"] for r in rs),
                          "mean_points": round(sum(r["points"] for r in rs) / len(rs), 2)}
    print("[eval-vla] SUMMARY " + json.dumps(summary), flush=True)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
        print("wrote", out)
