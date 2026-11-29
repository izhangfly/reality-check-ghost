"""Closed-loop evaluation of a trained pi0.5 checkpoint (rc/train, LeRobot 0.7) in the real-cell engine, official points,
on a Modal GPU. Adapted from tools/modal_eval_vla.py (SmolVLA, CPU): same loop, scoring and output.
The PaliGemma tokenizer is read from the volume (/vol/hf/paligemma-tokenizer, rc/train/modal_prep.py).


The policy runs every step exactly as it would behind /act: three 640x360 views resized to the training size, the
20-d proprio, the instruction; SmolVLA's queue serves n_action_steps actions per inference. Actions are absolute
joint targets (as imported by rc.data.import_episodes); the policy keeps its own command (start pose + the deltas it
sent, which is what the training labels were relative to) and sends target - command, clipped to 0.05 rad.

    modal run --detach tools/modal_eval_pi05.py --run pi05-corpusv1-b --step 002000 --out $RC_STORE/runs/vla/pi05_b_2k.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ.get("RC_ENGINE", "/Volumes/YES/rc/org/reality-check-contestants/engine"))
IGNORE = [".git", ".board", ".secrets", "**/__pycache__", "**/*.pyc", ".venv", "results", "_plan", "**/.DS_Store",
          "**/*.mp4", "docs", "portal"]
MAX_DELTA = 0.05

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
    .uv_pip_install("lerobot[pi,smolvla]==0.7.0", "transformers==5.22.2", "mujoco==4.0.1", "pyyaml", "scipy",
                    "opencv-python-headless", "huggingface_hub")
    .env({"RC_ENGINE": "/engine", "RC_STORE": "/tmp/rc", "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa",
          "HF_HOME": "/vol/hf", "PYTHONPATH": "/repo"})
    .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)
vol = modal.Volume.from_name("ghost-store", create_if_missing=True)
app = modal.App("ghost-eval-pi05", image=image)
TOKENIZER = "/vol/hf/paligemma-tokenizer"


def find_checkpoint(run: str, step: str = "", root: Path = Path("/vol/runs")) -> Path:
    """Accept an exact run directory or the latest run with a matching name."""
    if not run or Path(run).name != run or run in {".", ".."}:
        raise ValueError("run must be a run name or directory name under /vol/runs")
    if step and not step.isdecimal():
        raise ValueError(f"checkpoint step must be numeric: {step!r}")
    ck = root / run / "checkpoints"
    if not ck.is_dir():
        runs = sorted(p for p in root.iterdir() if p.name.startswith(run + "__") and (p / "checkpoints").is_dir())
        if not runs:
            raise FileNotFoundError(f"no run {run!r} with checkpoints under {root}")
        ck = runs[-1] / "checkpoints"
    steps = [p for p in ck.iterdir() if p.is_dir() and p.name.isdecimal()
             and (not step or int(p.name) == int(step))]
    if not steps:
        raise FileNotFoundError(f"no checkpoint step {step or '(latest)'} in {ck}")
    path = max(steps, key=lambda p: int(p.name)) / "pretrained_model"
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"missing checkpoint config at {path}")
    return path


@app.function(volumes={"/vol": vol})
def pin_checkpoint(run: str, step: str) -> str:
    vol.reload()
    return str(find_checkpoint(run, step))


@lru_cache(maxsize=1)
def load_context(checkpoint: str):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from rc.sim.tabletop_env import TabletopCell
    from tools.fastener_pack import register_pack

    if not (Path(checkpoint) / "config.json").is_file():
        vol.reload()
    register_pack(Path("/repo/configs/fastener_tasks_v3"))
    import torch
    policy = PI05Policy.from_pretrained(checkpoint).to("cuda").eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=checkpoint,
                                         preprocessor_overrides={"device_processor": {"device": "cuda"},
                                                                 "tokenizer_processor": {"tokenizer_name": TOKENIZER}})
    keys = [k for k in policy.config.input_features if k.startswith("observation.images.")]
    hw = tuple(policy.config.input_features[keys[0]].shape[1:])
    return TabletopCell(render=True), policy, pre, post, keys, hw


@app.function(gpu="L40S", cpu=4, memory=32768, timeout=3600, volumes={"/vol": vol}, max_containers=12, retries=1)
def episode(job: dict) -> dict:
    sys.path[:0] = ["/repo", "/repo/tools", "/repo/submission/teacher"]
    import numpy as np
    import torch
    from ghost.fastener_safety import govern
    from PIL import Image

    torch.set_num_threads(8)
    from rc.common.types import JointDelta

    path = job["checkpoint"]
    cell, policy, pre, post, keys, (h, w) = load_context(path)
    t0 = time.time()
    obs = cell.reset(job["task"], job["seed"])
    policy.reset()
    cmd = np.asarray(obs.proprio.joint_pos, float).copy()
    res, steps, infer_s, governed, prev = None, 0, 0.0, 0, np.zeros(6)
    for _ in range(cell.episode_length):
        batch = {k: torch.from_numpy(np.asarray(Image.fromarray(obs.images[k.rsplit(".", 1)[1]]).resize((w, h), Image.BILINEAR),
                                                np.float32).transpose(2, 0, 1) / 255.0) for k in keys}
        batch["observation.state"] = torch.as_tensor(obs.proprio.vector(), dtype=torch.float32)
        batch["task"] = obs.instruction or job["task"]
        ti = time.time()
        with torch.inference_mode():
            a = post(policy.select_action(pre(batch)))
        infer_s += time.time() - ti
        a = torch.as_tensor(a).float().reshape(-1).cpu().numpy()
        delta = np.clip(a[:6] - cmd, -MAX_DELTA, MAX_DELTA)
        safe = govern(cmd, delta, q_live=np.asarray(obs.proprio.joint_pos, float), dq_prev=prev)
        governed += int(np.abs(safe - delta).max() > 1e-6)
        delta = prev = safe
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
    if b < a:
        raise ValueError("seed range must be ascending")
    checkpoint = pin_checkpoint.remote(run, step)
    for job in jobs:
        job["checkpoint"] = checkpoint
    print(f"[eval-vla] {len(jobs)} episodes, checkpoint {checkpoint}", flush=True)
    rows = []
    try:
        # Ordered delivery preserves the episode identity even for exceptions without a return payload.
        results = episode.map(jobs, order_outputs=True, return_exceptions=True)
        for job, result in zip(jobs, results, strict=True):
            if isinstance(result, Exception):
                row = {**job, "error": repr(result)[:500]}
            elif not isinstance(result, dict) or any(result.get(k) != v for k, v in job.items()):
                row = {**job, "error": "worker returned a different checkpoint or job identity"}
            else:
                row = result
            rows.append(row)
            prefix = f"[{len(rows)}/{len(jobs)}] {row['slice']:7s} {row['task']:26s} s{row['seed']}"
            if "error" in row:
                print(f"{prefix} ERROR {row['error']}", flush=True)
            else:
                print(f"{prefix} ok={row['success']} {row['points']:6.1f} pts goals {row['goals_met']}/{row['goals']} "
                      f"{row['steps']} st {row['protective_stop']} infer {row['infer_s']} s", flush=True)
    except Exception as exc:
        if len(rows) == len(jobs):
            raise
        rows.extend({**job, "error": f"no worker result: {exc!r}"[:500]} for job in jobs[len(rows):])
    summary = {}
    for key in ("slice", "task"):
        for name in dict.fromkeys(r[key] for r in rows):
            group = [r for r in rows if r[key] == name]
            complete = [r for r in group if "error" not in r]
            summary[name] = {"n": len(group), "completed": len(complete), "errors": len(group) - len(complete),
                             "success": sum(r["success"] for r in complete),
                             "mean_points": (round(sum(r["points"] for r in complete) / len(group), 2)
                                             if len(complete) == len(group) else None)}
    errors = sum("error" in r for r in rows)
    print("[eval-vla] SUMMARY " + json.dumps(summary), flush=True)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps({"checkpoint": checkpoint, "complete": errors == 0,
                                         "summary": summary, "rows": rows}, indent=1))
        print("wrote", out)
    if errors:
        raise RuntimeError(f"incomplete evaluation: {errors}/{len(rows)} episodes have no valid result")
