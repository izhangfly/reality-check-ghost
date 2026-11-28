"""Paired first-approach probe, for simulation only. The teacher supplies the scoring pose.

Each arm starts from the same teacher prefix. The first window starts at approach entry.
The terminal window starts 16 ticks before the teacher first acquires the hover (or
16 ticks before descent if it never does). Neither the scoring pose nor the instance
label is an input to the readout. Gripper commands come from the recorded teacher.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rc.common.types import JointDelta
from rc.oracle.fastener_engine import SimRobot
from rc.oracle.fastener_state import TruthSource
from rc.oracle.fastener_teacher import Teacher, TeacherConfig
from rc.sim.tabletop_env import TabletopCell
from tools.fastener_pack import _engine

ROOT = Path(__file__).resolve().parents[1]
HORIZON = 16
SETTLE_TICKS = 8
KITS = {
    16: ("bolt_m16x50", "bolt_m24x70"),
    24: ("bolt_m24x70", "bolt_m30x100"),
    30: ("bolt_m30x100", "bolt_m16x50"),
}


def register_scene(size, swap):
    """Change only the two spawn centres in a swap pair. Both use the same task ID and seed."""
    engine = _engine()
    path = ROOT / "configs/fastener_tasks_v3/cov_bolt_m16_tray.json"
    doc = json.loads(path.read_text())
    doc["task_id"] = f"alpha_hover_m{size}"
    doc["spawn_swap"] = False
    doc["instructions"] = [f"Put the {'larger' if size == 30 else 'smaller'} bolt in the tray."]
    a, b = doc["parts"]
    a["part"], b["part"] = KITS[size]
    for part in (a, b):
        part["spawn"]["pose"] = {"lying": 1}
    if swap:
        a["spawn"]["xy"], b["spawn"]["xy"] = b["spawn"]["xy"], a["spawn"]["xy"]
    engine.TASKS[doc["task_id"]] = engine.TableTask.from_pack(doc, path.parent)
    return doc["task_id"]


class HoverTeacher(Teacher):
    hover = None

    def go_high(self, grip, p_next=None, R_next=None):
        if self.hover is None and self.phase.startswith("approach:") and p_next is not None:
            self.hover = (p_next.copy(), R_next.copy())
        yield from super().go_high(grip, p_next, R_next)


def pose_error(robot, hover):
    p, rot = robot.site_live()
    goal_p, goal_rot = hover
    angle = np.degrees(np.arccos(np.clip((np.trace(rot.T @ goal_rot) - 1) / 2, -1, 1)))
    return (p - goal_p) * 1000, float(angle)


def at_hover(xyz_mm, angle_deg):
    return bool(np.linalg.norm(xyz_mm) <= 10 and angle_deg <= 10)


def step(cell, dq, grip):
    return cell.step(JointDelta(np.asarray(dq), float(grip)))


def record(cell, task, seed):
    obs = cell.reset(task, seed)
    q_initial = obs.proprio.joint_pos.copy()
    source, robot = TruthSource(cell), SimRobot(cell.env)
    teacher = HoverTeacher(source, robot, TeacherConfig(safety=True), rng=np.random.default_rng(seed + 7919))
    target_name = source.observe(0).goals[0].part
    init = source.observe(0).parts
    actions, applied, clean, poses, commands = [], [], [], [], []
    first = None
    for dq, grip in teacher.actions():
        if first is None and teacher.phase == f"approach:{target_name}" and teacher.hover is not None:
            first = len(actions)
        if first is not None and teacher.phase != f"approach:{target_name}":
            break
        before = cell.joint_command()
        commands.append(before)
        result = step(cell, dq, grip)
        actions.append((dq.copy(), grip))
        applied.append(cell.joint_command() - before)
        clean.append(teacher.last_clean.copy())
        poses.append(None if first is None else pose_error(robot, teacher.hover))
        if result.done or len(actions) >= 200:
            break
    if first is None or len(actions) - first < HORIZON:
        raise ValueError(f"{task} seed {seed}: no complete first approach window")
    first_hit = next((i + 1 for i in range(first, len(actions)) if at_hover(*poses[i])), len(actions))
    starts = {"first": first, "terminal": max(first, first_hit - HORIZON)}
    # Match the float32 recorder and importer's absolute label exactly. Compare to the
    # independent simulator command delta, including any teacher/engine governance.
    applied32 = np.asarray(applied, np.float32).astype(float)
    before = q_initial.astype(np.float32) + np.cumsum(applied32, axis=0) - applied32
    clean32 = np.asarray(clean, np.float32)
    absolute = (before + clean32).astype(np.float32)
    return {
        "actions": actions,
        "applied": applied,
        "starts": starts,
        "hover": teacher.hover,
        "target": target_name,
        "positions": {k: v.pos.tolist() for k, v in init.items()},
        "initial_pose": init[target_name].cls(),
        "absolute": absolute,
        "command_reconstruction_error": float(np.max(np.abs(before - commands))),
        "decoded_minus_applied": absolute - np.asarray(commands) - np.asarray(applied),
        "target_decode_error": float(np.max(np.abs(absolute - before - clean32))),
        "clean_vs_applied": float(np.max(np.abs(clean32 - applied32))),
    }


def replay(cell, task, seed, trace, start):
    cell.reset(task, seed)
    for dq, grip in trace["actions"][:start]:
        step(cell, dq, grip)


def features(pred, anchor, proprio, use_model):
    state = np.r_[anchor, proprio[:6] - anchor, proprio[6:12]]
    feat = np.broadcast_to(state, (HORIZON, len(state)))
    if use_model:
        feat = np.column_stack((feat, pred - anchor, pred - pred[0]))
    return feat


def fit_readout(samples, use_model, ridge=2.0):
    """One standardized ridge regression per chunk index. Labels are offsets from q_cmd."""
    x = np.stack([features(p, q, s, use_model) for p, q, s, _ in samples])
    y = np.stack([y for _, _, _, y in samples])
    mean, scale, bias = x.mean(0), np.maximum(x.std(0), 0.005), y.mean(0)
    design = ((x - mean) / scale).transpose(1, 0, 2)
    xt = design.transpose(0, 2, 1)
    weights = np.linalg.solve(xt @ design + ridge * np.eye(x.shape[-1]), xt @ (y - bias).transpose(1, 0, 2))
    return {"mean": mean, "scale": scale, "bias": bias, "weights": weights}


def offsets(head, pred, q, state, use_model):
    x = (features(pred, q, state, use_model) - head["mean"]) / head["scale"]
    return np.einsum("tf,tfa->ta", x, head["weights"]) + head["bias"]


def score_arm(cell, task, seed, trace, start, targets=None, *, max_delta=None):
    if targets is not None:
        from ghost.fastener_safety import govern

        if max_delta is None:
            raise ValueError("learned requests require the evaluator joint clip")
    replay(cell, task, seed, trace, start)
    robot = SimRobot(cell.env)
    start_err, _ = pose_error(robot, trace["hover"])
    acquired, steps, modified = False, [], 0
    prev = trace["actions"][start - 1][0] if start else np.zeros(6)
    for i, (teacher_dq, grip) in enumerate(trace["actions"][start : start + HORIZON]):
        q = cell.joint_command()
        if targets is None:
            requested = sent = teacher_dq
        else:
            requested = targets[i] - q
            clipped = np.clip(requested, -max_delta, max_delta)
            sent = govern(q, clipped, q_live=robot.joint_pos(), dq_prev=prev)
        res = step(cell, sent, grip)
        applied = cell.joint_command() - q
        prev = sent
        modified += int(np.max(np.abs(sent - requested)) > 1e-5)
        steps.append({"requested": requested.tolist(), "governed": sent.tolist(), "applied": applied.tolist()})
        err, angle = pose_error(robot, trace["hover"])
        acquired |= at_hover(err, angle)
        if res.done:
            break
    p = robot.site_live()[0]
    nearest = min(trace["positions"], key=lambda key: np.linalg.norm(p[:2] - trace["positions"][key][:2]))
    near_mm = 1000 * np.linalg.norm(p[:2] - trace["positions"][nearest][:2])
    # Give every arm an identical fixed-command dwell to separate servo lag from targeting error.
    settled_err, settled_angle = err, angle
    for _ in range(SETTLE_TICKS):
        if res.done:
            break
        res = step(cell, np.zeros(6), grip)
        settled_err, settled_angle = pose_error(robot, trace["hover"])
    return {
        "acquired": acquired,
        "final_xyz_error_mm": err.tolist(),
        "angle_deg": angle,
        "settled_hit": at_hover(settled_err, settled_angle),
        "settled_xyz_mm": settled_err.tolist(),
        "settled_angle_deg": settled_angle,
        "settled_distance_mm": float(np.linalg.norm(settled_err)),
        "start_distance_mm": float(np.linalg.norm(start_err)),
        "end_distance_mm": float(np.linalg.norm(err)),
        "distance_change_mm": float(np.linalg.norm(err) - np.linalg.norm(start_err)),
        "nearest_xy_part": nearest,
        "over_decoy_xy": bool(nearest != trace["target"] and near_mm <= 30),
        "nearest_xy_mm": float(near_mm),
        "modified": modified,
        "stop": cell.env.protective_stop,
        "steps": steps,
    }


def observe_model(cell, predict, seed):
    env = cell.env
    frames = {cam.name: env._grab(env.data, cam.name, (cam.width, cam.height)) for cam in env.spec.cameras}
    obs = cell.observe()
    pred = predict(frames, obs.proprio.vector(), obs.instruction, seed)
    return pred, cell.joint_command(), obs.proprio.vector()


def cases(size, swap, seeds, predict, heads=None, *, max_delta=None):
    task = register_scene(size, swap)
    cell = TabletopCell(render=False)
    rows, samples = [], []
    try:
        for seed in seeds:
            trace = record(cell, task, seed)
            for window, start in trace["starts"].items():
                replay(cell, task, seed, trace, start)
                # Preserve the fit noise schedule. Paired tests share noise across kit and swap.
                noise_seed = seed * 256 + start if heads is None else seed * 2 + int(window == "terminal")
                pred, q, state = observe_model(cell, predict, noise_seed)
                if heads is None:
                    label = np.cumsum(trace["applied"][start : start + HORIZON], axis=0)
                    samples.append((pred, q, state, label))
                    continue
                arms = {"teacher": None, "b2": pred}
                for name, head in heads.items():
                    arms[name] = q + offsets(head, pred, q, state, name == "relative")
                scores = {
                    k: score_arm(cell, task, seed, trace, start, tgt, max_delta=max_delta)
                    for k, tgt in arms.items()
                }
                rows.append(
                    {
                        "size": size,
                        "swap": swap,
                        "seed": seed,
                        "window": window,
                        "start": start,
                        "pose": trace["initial_pose"],
                        "positions": trace["positions"],
                        "anchor": q.tolist(),
                        "input_state": state.tolist(),
                        "instruction": cell.observe().instruction,
                        "teach_abs": np.column_stack(
                            (
                                trace["absolute"][start : start + HORIZON],
                                [g for _, g in trace["actions"][start : start + HORIZON]],
                            )
                        ).tolist(),
                        "label_minus_executed_rad": trace["decoded_minus_applied"][
                            start : start + HORIZON
                        ].tolist(),
                        "command_reconstruction_error": trace["command_reconstruction_error"],
                        "target_decode_error": trace["target_decode_error"],
                        "clean_vs_applied": trace["clean_vs_applied"],
                        "scores": scores,
                    }
                )
    finally:
        for env in cell._envs.values():
            env.close()
    return samples, rows


def summarize(rows):
    """Count every paired window. The two windows from one scene are reported separately."""
    summaries = []
    for window in ("first", "terminal"):
        for size in (None, *KITS):
            group = [r for r in rows if r["window"] == window and (size is None or r["size"] == size)]
            for name in ("teacher", "b2", "relative", "state_only"):
                scores = [r["scores"][name] for r in group]
                base = [r["scores"]["teacher"]["settled_hit"] for r in group]
                hits = [s["settled_hit"] for s in scores]
                steps = [a for s in scores for a in s["steps"]]
                summaries.append(
                    {
                        "window": window,
                        "size": size,
                        "arm": name,
                        "n": len(group),
                        "end_median_mm": float(np.median([s["end_distance_mm"] for s in scores])),
                        "mean_signed_xyz_mm": np.mean([s["final_xyz_error_mm"] for s in scores], axis=0).tolist(),
                        "change_median_mm": float(np.median([s["distance_change_mm"] for s in scores])),
                        "settled_median_mm": float(np.median([s["settled_distance_mm"] for s in scores])),
                        "settled_hits": sum(hits),
                        "rescues": sum(h and not b for h, b in zip(hits, base, strict=True)),
                        "losses": sum(b and not h for h, b in zip(hits, base, strict=True)),
                        "over_decoy_xy": sum(s["over_decoy_xy"] for s in scores),
                        "stops": sum(bool(s["stop"]) for s in scores),
                        "modified_steps": sum(s["modified"] for s in scores),
                        "total_steps": len(steps),
                        "applied_nonzero": sum(bool(np.max(np.abs(a["applied"])) > 1e-6) for a in steps),
                    }
                )
    return summaries
