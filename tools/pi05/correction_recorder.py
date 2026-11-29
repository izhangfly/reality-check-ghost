"""RSI correction recorder: roll out a trained pi05 policy, teacher takes over on failure.

Mirrors record_teacher_corpus.py primitives exactly. Per episode: run the
learned policy; watch failure signals (step budget vs teacher pace, joint
freeze, protective stop). On failure, instantiate the truth-mode teacher
mid-episode and let it finish. Every frame is recorded with the actually-
executed action as its label; frames after takeover get task suffix
":correction" so training can upweight them.

    python tools/pi05/correction_recorder.py --pack /path/probes \
        --tasks probe_m30_to_hole --seeds 0-3 \
        --policy /path/to/pi05_checkpoint --out /data/pi05_corrections_r1

--policy None = pure teacher (smoke test). Untested end-to-end until a pi05
checkpoint exists; the takeover path is exercised by construction.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] if Path(__file__).resolve().parent.name == 'pi05' else Path(__file__).resolve().parents[1]
SUB = ROOT / "submission" / "teacher"
for p in (str(ROOT), str(ROOT / "tools"), str(SUB)):
    if p not in sys.path:
        sys.path.insert(0, p)

from fastener_pack import register_pack  # noqa: E402

CAMS = ("wrist", "left", "right")


def record_one_mixed(cell, task, seed, dataset, policy, processors, max_policy_steps, freeze_window) -> dict:
    from eval_fastener import _actions
    from eval_teacher_submission import _TruthPerception
    from policy.teacher import TeacherPolicy
    from rc.common.types import obs_to_envelope
    from rc_engine.embodiment import HOME_Q

    if policy is not None:
        # chunked policy: flush leftover queued actions from the previous episode
        policy.reset()
    pol = TeacherPolicy()
    pol.load()
    cell._get(task).profile = "public"
    obs = cell.reset(task, seed, nudge=False)
    cell.peak_flange = 0.0
    tp = _TruthPerception(cell, plan=False)
    tp.start()
    pol._perception = tp

    instruction = getattr(getattr(cell.env, "episode", None), "instruction", "") or task
    q_cmd = np.array(HOME_Q, dtype=float)          # physical command integral (labels)
    q_tracked = np.array(HOME_Q, dtype=float)      # pi05 delta conversion reference
    eid = f"{task}-{seed}"
    step, res = 0, None
    correction = False
    q_hist: list[np.ndarray] = []
    teacher_started = False

    while step < cell.episode_length:
        import cv2 as _cv2
        frame_images = {c: _cv2.resize(np.asarray(obs.images[c]), (256, 144), interpolation=_cv2.INTER_AREA) for c in CAMS if c in obs.images}
        state = np.concatenate([np.asarray(obs.proprio.joint_pos, dtype=np.float32),
                                np.asarray(obs.proprio.joint_vel, dtype=np.float32),
                                np.array([obs.proprio.gripper], dtype=np.float32),
                                np.asarray(obs.proprio.ee_pos, dtype=np.float32),
                                np.asarray(obs.proprio.ee_quat, dtype=np.float32)])
        label_task = instruction + (":correction" if correction else "")

        if not correction and policy is not None:
            import torch
            batch = {f"observation.images.{c}": torch.from_numpy(frame_images[c]).permute(2, 0, 1)[None].float() / 255.0
                     for c in CAMS if c in frame_images}
            batch["observation.state"] = torch.from_numpy(state)[None]
            pre, post = processors
            device = next(policy.parameters()).device
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            if pre is not None:
                batch = pre(batch)
            with torch.no_grad():
                pred = policy.select_action(batch)
            if post is not None:
                pred = post(pred)
            pred = pred[0].cpu().numpy() if pred.ndim == 2 else pred.cpu().numpy()
            # absolute target -> delta vs tracked command (starter example clips absolutes; wrong)
            dq = np.clip(pred[:6].astype(float) - q_tracked, -0.05, 0.05)
            q_tracked = q_tracked + dq
            grip = float(np.clip(pred[6], 0.0, 1.0))
            from rc.sim.tabletop_env import JointDelta
            acts = [JointDelta(values=list(dq), gripper=grip)]
        else:
            if policy is not None and not teacher_started:
                teacher_started = True
                print(f"step {step}: teacher takeover", flush=True)
            env_d = obs_to_envelope(obs, eid, cameras=CAMS, goal_camera=None)
            acts = _actions(pol.act(env_d))

        for a in acts:
            res = cell.step(a)
            obs, step = res.obs, step + 1
            q_cmd = q_cmd + np.asarray(a.values[:6], dtype=float)
            action = np.concatenate([q_cmd.astype(np.float32),
                                     np.array([a.gripper], dtype=np.float32)])
            dataset.add_frame({
                "observation.images.wrist": frame_images.get("wrist"),
                "observation.images.left": frame_images.get("left"),
                "observation.images.right": frame_images.get("right"),
                "observation.state": state,
                "action": action,
                "task": label_task,
            })
            state = np.concatenate([np.asarray(obs.proprio.joint_pos, dtype=np.float32),
                                    np.asarray(obs.proprio.joint_vel, dtype=np.float32),
                                    np.array([obs.proprio.gripper], dtype=np.float32),
                                    np.asarray(obs.proprio.ee_pos, dtype=np.float32),
                                    np.asarray(obs.proprio.ee_quat, dtype=np.float32)])
            q_hist.append(np.asarray(obs.proprio.joint_pos, dtype=float))
            if len(q_hist) > freeze_window:
                q_hist.pop(0)
            if res.done:
                break
            if not correction and policy is not None:
                frozen = (len(q_hist) == freeze_window and
                          float(np.abs(np.diff(np.stack(q_hist), axis=0)).max()) < 1e-4)
                stopped = getattr(cell, "protective_stop", None)
                if step > max_policy_steps or frozen or stopped:
                    correction = True
                    break
        if res is not None and res.done:
            break

    dataset.save_episode()
    n_corr = 0  # exact count lives in meta/tasks parquet; report steps for ops
    return {"task": task, "seed": seed, "success": bool(res.success) if res else False,
            "steps": step, "correction": correction,
            "points": round(float((res.info or {}).get("score", 0.0)), 2) if res else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default=str(ROOT / "configs" / "fastener_tasks"))
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--policy", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo-id", default="ghost/pi05-corrections")
    ap.add_argument("--max-policy-steps", type=int, default=500)
    ap.add_argument("--freeze-window", type=int, default=60)
    ap.add_argument("--stats-root", default=None,
                    help="merged training corpus root; meta/stats.json feeds the pi05 preprocessor")
    args = ap.parse_args()

    from rc.sim.tabletop_env import TabletopCell
    register_pack(args.pack)
    seeds = []
    for part in args.seeds.split(","):
        if "-" in part:
            a, b = part.split("-")
            seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(part))

    policy, processors = None, (None, None)
    if args.policy:
        import json as _json
        import torch
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        device = "cuda" if torch.cuda.is_available() else "cpu"
        policy = PI05Policy.from_pretrained(args.policy).to(device)
        policy.eval()
        # the checkpoint's own normalization pipeline; bypassing it silently
        # shifts inputs/actions vs training distribution
        try:
            from lerobot.policies.factory import make_pre_post_processors
            stats = None
            if args.stats_root:
                stats = _json.load(open(Path(args.stats_root) / "meta" / "stats.json"))
            processors = make_pre_post_processors(
                policy_cfg=policy.config, pretrained_path=args.policy,
                dataset_stats=stats)
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"warning": f"pre/postprocessors unavailable: {exc!r}; running raw"}), flush=True)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    features = {
        "observation.images.wrist": {"dtype": "video", "shape": (144, 256, 3), "names": ["height", "width", "channels"]},
        "observation.images.left": {"dtype": "video", "shape": (144, 256, 3), "names": ["height", "width", "channels"]},
        "observation.images.right": {"dtype": "video", "shape": (144, 256, 3), "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (20,)},
        "action": {"dtype": "float32", "shape": (7,)},
    }
    dataset = LeRobotDataset.create(repo_id=args.repo_id, fps=20, features=features,
                                    root=Path(args.out), robot_type="ur12e", use_videos=True)

    cell = TabletopCell()
    rows = []
    for task in args.tasks.split(","):
        for seed in seeds:
            t0 = time.time()
            try:
                r = record_one_mixed(cell, task, seed, dataset, policy, processors,
                                     args.max_policy_steps, args.freeze_window)
                r["wall_s"] = round(time.time() - t0, 1)
                rows.append(r)
                print(json.dumps(r), flush=True)
            except Exception as exc:  # noqa: BLE001
                print(json.dumps({"task": task, "seed": seed, "error": repr(exc)}), flush=True)
    print(f"TOTAL {len(rows)} episodes -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
