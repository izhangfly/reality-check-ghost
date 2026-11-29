#!/usr/bin/env python3
"""Capture the packaged teacher's first and final wrist re-looks before its first grasp.

Run from the repository with the practice engine, packed detector weights and stand-ins:
    . tools/env.sh
    "$RC_STORE/venv/bin/python" tools/gen_sam3_washer_frames.py \
      --pack "$RC_STORE/wt-sub95/configs/sweep/b4_standins" \
      --out "$RC_STORE/runs/sam13/frames" --limit 3

Set RC_ENGINE and RC_WEIGHTS_DIR to the intended engine and weights before running.
The packaged teacher acts on standard JPEG envelopes alone. The observer records its
actual association, then renders segmentation from the unchanged simulator state after
act() returns. Consumers performing inference should receive only the inputs directory.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest.mock import patch


@dataclass(frozen=True)
class Case:
    task: str
    seed: int
    split: str
    expected_kit: str

    @property
    def id(self):
        return f"{self.task}-{self.seed}"


M12 = "s6_09_tray_washer_m12"
M16 = "s6_10_tray_washer_m16"
M20 = "s6_11_tray_washer_m20"
M33 = "s6_12_tray_washer_m33"
M20_CLUTTER = "s6_36_size_washer"
CASES = (
    Case(M20, 9817161, "calibration", "washer_m20"),
    Case(M12, 9817162, "calibration", "washer_m12"),
    Case(M20_CLUTTER, 9817163, "calibration", "washer_m20"),
    Case(M33, 9817164, "calibration", "washer_m33"),
    Case(M16, 9817165, "calibration", "washer_m16"),
    Case(M20_CLUTTER, 9817166, "calibration", "washer_m20"),
    Case(M12, 9817181, "confirm", "washer_m12"),
    Case(M16, 9817182, "confirm", "washer_m16"),
    Case(M20, 9817183, "confirm", "washer_m20"),
    Case(M33, 9817184, "confirm", "washer_m33"),
    Case(M20_CLUTTER, 9817185, "confirm", "washer_m20"),
    Case(M12, 9817186, "confirm", "washer_m12"),
    Case(M16, 9817187, "confirm", "washer_m16"),
    Case(M20, 9817188, "confirm", "washer_m20"),
    Case(M33, 9817189, "confirm", "washer_m33"),
    Case(M20_CLUTTER, 9817190, "confirm", "washer_m20"),
)
ROOT = Path(__file__).resolve().parents[1]


def write_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_metadata(pack):
    engine = Path(os.environ["RC_ENGINE"]).resolve()
    weights = Path(os.environ["RC_WEIGHTS_DIR"]).resolve()
    engine_files = {f"rc_engine/{name}": sha256(engine / "rc_engine" / name)
                    for name in ("schema.py", "tasks/tabletop.py", "tasks/variation.py")}
    teacher_files = {name: sha256(ROOT / "submission/teacher" / name)
                     for name in ("policy/teacher.py", "ghost/fastener_teacher.py", "ghost/controller.py",
                                  "ghost/perception/__init__.py")}
    pack_files = {x.task: sha256(pack / f"{x.task}.json") for x in CASES}
    return {
        "policy_git_head": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "policy_file_sha256": teacher_files,
        "practice_pack_commit": (engine.parent / "PUBLISHED_FROM").read_text().strip()
        if (engine.parent / "PUBLISHED_FROM").is_file() else None,
        "engine_file_sha256": engine_files,
        "pack_file_sha256": pack_files,
        "detector_sha256": sha256(weights / "perception/detector.pt"),
        "cell_sha256": sha256(weights / "perception/cell.json"),
        "profile": "public",
        "jpeg_quality": 90,
    }


def projected_xy(camera, world):
    import numpy as np

    u, v, depth = camera.project(np.asarray(world, dtype=float))
    if float(depth) <= 0 or not all(np.isfinite((u, v))):
        return None
    return [float(u), float(v)]


def clipped_box(box, w, h):
    x0, y0, x1, y1 = box
    clipped = [max(0.0, x0), max(0.0, y0), min(float(w), x1), min(float(h), y1)]
    return clipped if clipped[0] < clipped[2] and clipped[1] < clipped[3] else None


def parts_truth(cell, target, h, w):
    """Visible geom pixels, accounting for the table, fingers, background and other parts."""
    import mujoco
    import numpy as np

    env = cell.env
    with mujoco.Renderer(env.model, h, w) as renderer:
        renderer.enable_segmentation_rendering()
        renderer.update_scene(env.data, camera="wrist")
        seg = renderer.render()
    gid = seg[..., 0]
    is_geom = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (gid >= 0)
    body = np.where(is_geom, env.model.geom_bodyid[np.clip(gid, 0, env.model.ngeom - 1)], -1)
    washers, masks = {}, {}
    camera_pos = cell._camera("wrist")["T_world_cam"][:3, 3]
    for name in sorted(env.part_body):
        part = env._parts[name].part
        if part.shape != "washer":
            continue
        pos, rot = env.part_pose(name)
        active = pos[2] > -0.10
        if not active and name != target:
            continue
        # The local z-axis is normal to the faces. Use the face toward the camera for image scoring.
        toward = 1.0 if float((camera_pos - pos) @ rot[:, 2]) >= 0 else -1.0
        top = pos + rot[:, 2] * (0.5 * part.thickness * toward)
        uv, in_front = cell.project("wrist", np.array([top]))
        mask = body == env.part_body[name]
        yy, xx = np.nonzero(mask)
        box = [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)] if xx.size else None
        uri = f"mask-{len(masks):02d}.png"
        washers[name] = {
            "kit": part.part_id, "active": bool(active), "mask": uri, "visible_pixels": int(xx.size),
            "center_xy": uv[0].tolist() if bool(in_front[0]) else None, "bbox_xyxy": box,
            "position_world": pos.tolist(), "top_position_world": top.tolist(),
            "outer_diameter_mm": float(part.outer_diameter * 1000),
        }
        masks[uri] = mask
    return washers, masks


class WristObserver:
    def __init__(self, policy, cell, case, build):
        self.policy = policy
        self.cell = cell
        self.case = case
        self.build = build
        self.pending = []
        self.attempt = []
        self.hook_args = []
        self.earlier_hooks = []
        self.descend_step = None

    @property
    def phase(self):
        return self.policy.ctrl.teacher.phase if self.policy.ctrl is not None else ""

    def sampler(self, image, bbox, camera, top_z, detector_xy, segmenter):
        """Observe the exact SAM arguments and return the baseline action path."""
        self.hook_args.append((image, tuple(bbox), camera, float(top_z), detector_xy.copy()))
        return detector_xy, {"reason": "capture_identity"}

    def relook(self, original, obs, step, name, **kwargs):
        est = self.policy._perception._EST
        hooks_before = len(self.hook_args)
        if self.phase != f"approach:{name}" or est.state.parts[name].shape != "washer":
            matched = original(obs, step, name, **kwargs)
            if len(self.hook_args) != hooks_before:
                self.earlier_hooks.append({"step": step, "track": name, "phase": self.phase})
            return matched
        prior = est.state.parts[name]
        detections = []
        measure = est._measure_kit

        def record_measure(cur, cls, pts, det=None, wh=None):
            detections.append((det, pts[0] is not None))
            return measure(cur, cls, pts, det, wh)

        with patch.object(est, "_measure_kit", record_measure):
            matched = original(obs, step, name, **kwargs)
        hooks = self.hook_args[hooks_before:]
        self.pending.append((obs, step, name, prior, est.state.parts[name], est.state.table_z,
                             detections, bool(matched), hooks))
        return matched

    def frame(self, event, target):
        import numpy as np

        obs, step, name, prior, baseline, table_z, detections, matched, hooks = event
        estimator = self.policy._perception._EST
        wrist = obs["images"]["wrist"]
        rgb = self.policy._perception._decode(wrist)
        h, w = rgb.shape[:2]
        if (h, w) != self.cell.mask_size:
            raise RuntimeError(f"wrist observation shape {(h, w)} differs from segmentation {self.cell.mask_size}")
        if (matched and (len(detections) != 1 or detections[0][0] is None)) or (not matched and detections):
            raise RuntimeError(f"unexpected detector selection at step {step}: matched={matched}, hits={len(detections)}")
        det, has_center_kpt = detections[0] if matched else (None, False)
        cam = estimator.D.make_wrist_camera(proprio=obs["proprio"], width=w, height=h)
        top_z = float(table_z + prior.kit.thickness)
        if len(hooks) > 1:
            raise RuntimeError(f"multiple SAM hook calls in one wrist re-look at step {step}")
        sam3_detector_xy = None
        if hooks:
            hook_rgb, hook_bbox, cam, top_z, detector_xy = hooks[0]
            if det is None or hook_bbox != tuple(det.xyxy) or not np.array_equal(hook_rgb, rgb):
                raise RuntimeError(f"SAM hook disagrees with the selected detector or JPEG at step {step}")
            sam3_detector_xy = detector_xy.tolist()
        prior_px = projected_xy(cam, [*prior.pos[:2], top_z])
        baseline_px = projected_xy(cam, [*baseline.pos[:2], top_z])
        top_point = np.array([*prior.pos[:2], top_z])
        offsets = np.array([[0.001, 0.0, 0.0], [0.0, 0.001, 0.0]])
        adjacent = [projected_xy(cam, top_point + offset) for offset in offsets]
        px_per_mm_xy = [float(np.linalg.norm(np.subtract(p, prior_px))) for p in adjacent] if (
            prior_px is not None and all(p is not None for p in adjacent)) else None
        if det is not None:
            bbox = clipped_box(det.xyxy, w, h)
            roi_source = "selected_live_detector"
        elif prior_px is not None and px_per_mm_xy is not None:
            u, v = prior_px
            r = prior.kit.width * 500 * max(px_per_mm_xy)
            bbox = clipped_box((u - r, v - r, u + r, v + r), w, h)
            roi_source = "projected_track_fallback"
        else:
            bbox = None
            roi_source = "unavailable"
        if bbox is None:
            roi_source = "unavailable"

        inputs = {
            "case_id": self.case.id, "task": self.case.task, "seed": self.case.seed, "split": self.case.split,
            "target_kit": prior.kit_id, "track": name, "step": step, "instruction": obs["instruction"],
            "image": "wrist.png", "jpeg": "wrist.jpg", "bbox_xyxy": bbox, "roi_source": roi_source,
            "prior_center_xy": prior_px, "baseline_center_xy": baseline_px,
            "baseline_position_world": baseline.pos.tolist(), "prior_position_world": prior.pos.tolist(),
            "camera": {"name": cam.name, "pos": cam.pos.tolist(), "mat": cam.mat.tolist(),
                       "fovy_deg": cam.fovy_deg, "width": cam.width, "height": cam.height},
            "top_z": top_z, "px_per_mm": float(np.mean(px_per_mm_xy)) if px_per_mm_xy is not None else None,
            "px_per_mm_xy": px_per_mm_xy, "baseline_kit": baseline.kit_id,
            "sam3_hook_called": bool(hooks), "sam3_detector_xy": sam3_detector_xy,
            "detector_center_usable": has_center_kpt,
            "detector": ({"kit": det.class_name, "confidence": float(det.conf),
                          "bbox_xyxy": list(det.xyxy), "keypoints_xy": det.kpts_xy.tolist(),
                          "keypoints_confidence": det.kpts_conf.tolist()} if det is not None else None),
            "build": self.build,
        }
        washers, masks = parts_truth(self.cell, target, h, w)
        if target not in washers or washers[target]["kit"] != self.case.expected_kit:
            raise RuntimeError(f"physical target {target!r} differs from expected {self.case.expected_kit}")
        nearest = min(washers, key=lambda key: float(np.linalg.norm(
            np.subtract(washers[key]["position_world"][:2], baseline.pos[:2]))))
        truth = {
            "case_id": self.case.id, "step": step, "target": target, "target_kit": self.case.expected_kit,
            "target_center_xy": washers[target]["center_xy"], "target_mask": washers[target]["mask"],
            "target_position_world": washers[target]["position_world"],
            "baseline_nearest_washer": nearest, "washers": washers,
            "active_clutter": list(self.cell.env.active_clutter),
            "room": getattr(self.cell.env.episode, "room", None),
        }
        return inputs, truth, base64.b64decode(wrist), rgb, masks

    def act(self, envelope, target):
        previous = self.phase
        self.pending.clear()
        self.hook_args.clear()
        action = self.policy.act(envelope)
        phase = self.phase
        if self.policy.errors:
            raise RuntimeError(f"packed policy reported {self.policy.errors} errors at step {envelope['step']}")
        if previous != phase and phase.startswith("approach:"):
            self.attempt.clear()
        # A failed match can repeat after a tripod refresh. The last invocation on the image governs the baseline.
        if self.pending:
            if self.descend_step is not None:
                raise RuntimeError("found an approach-phase wrist re-look after the selected descent")
            if len({(ev[1], ev[2]) for ev in self.pending}) != 1:
                raise RuntimeError("ambiguous wrist re-look step or track")
            first_match = next((ev for ev in self.pending if ev[-1]), None)
            if not self.attempt and first_match is not None and first_match is not self.pending[-1]:
                self.attempt.append(self.frame(first_match, target))
            self.attempt.append(self.frame(self.pending[-1], target))
        if previous != phase and phase.startswith("descend:"):
            self.descend_step = int(envelope["step"])
        return action


def capture(case, cell, out, build, cap):
    from eval_fastener import _actions
    from eval_teacher_submission import _official_step
    from ghost import perception
    from policy.teacher import TeacherPolicy
    from rc.common.types import obs_to_envelope

    policy = TeacherPolicy()
    offline_stub = SimpleNamespace(device="observation-only")
    with patch.object(perception.Estimator, "_load_sam3_washer", return_value=offline_stub):
        policy.load()
    detector = policy._perception._EST.D.get_detector()
    if detector is None or detector.device != "cpu":
        raise RuntimeError(f"expected packed detector on CPU, got {getattr(detector, 'device', None)!r}")
    cell.peak_flange = 0.0
    cell._get(case.task).profile = "public"
    obs = cell.reset(case.task, case.seed, nudge=False)
    goals = cell.goals()
    if len(goals) != 1 or goals[0][1] != "tray":
        raise RuntimeError(f"expected one tray goal, got {goals!r}")
    target = goals[0][0]
    observer = WristObserver(policy, cell, case, build)
    estimator = policy._perception._EST
    if not estimator._sam3_washer_enabled or perception.RELOOK_MOVE_GATE_M != 0.0:
        raise RuntimeError("benchmark requires the exact SAM hook and the package's default zero re-look move gate")
    original = estimator._wrist_relook
    common = {"case_id": case.id, **asdict(case)}
    with (patch.object(estimator, "_wrist_relook", lambda *args, **kw: observer.relook(original, *args, **kw)),
          patch.object(estimator, "_load_sam3_washer", return_value=offline_stub),
          patch.object(perception, "refine_washer_xy", observer.sampler)):
        for _ in range(cap):
            envelope = obs_to_envelope(obs, case.id, cameras=("wrist", "left", "right"), goal_camera="goal")
            action = observer.act(envelope, target)
            if observer.phase.startswith("close:"):
                if observer.descend_step is None or not observer.attempt:
                    return {**common, "status": "capture_missing", "last_phase": observer.phase, "step": obs.step}
                track = observer.phase.split(":", 1)[1]
                eligible = [x for x in observer.attempt if x[0]["sam3_hook_called"]]
                if len(eligible) > 1:
                    raise RuntimeError("the candidate would infer more than once in this grasp approach")
                first = eligible[0] if eligible else None
                final = observer.attempt[-1]
                if final[0]["track"] != track or (first is not None and first[0]["track"] != track):
                    raise RuntimeError("wrist re-look track differs from closed track")
                if not final[0]["step"] <= observer.descend_step < obs.step:
                    raise RuntimeError("wrist re-look was outside the grasp's pre-close approach")
                control = {"descend_step": observer.descend_step, "close_step": obs.step, "close_track": track}
                if first is not None:
                    save_frame(out, case.id, first, "first_eligible_relook", control, subdir="first")
                save_frame(out, case.id, final, "final_preclose_relook", control)
                return {
                    **common, "status": "ok", "step": final[0]["step"], **control,
                    "first_eligible_step": first[0]["step"] if first is not None else None,
                    "hooks_outside_grasp_approach": observer.earlier_hooks,
                    "final_roi_source": final[0]["roi_source"],
                    "target_visible_pixels": final[1]["washers"][target]["visible_pixels"],
                    "visible_other_washers": sum(bool(w["visible_pixels"]) for k, w in final[1]["washers"].items()
                                                if k != target),
                    "baseline_nearest_washer_correct": final[1]["baseline_nearest_washer"] == target,
                }
            actions = list(_actions(action))
            if len(actions) != 1:
                raise RuntimeError(f"expected one packed joint action, got {len(actions)}")
            result = _official_step(cell, actions[0])
            obs = result.obs
            if result.done:
                return {**common, "status": "episode_ended_before_close", "step": obs.step,
                        "reason": result.info.get("protective_stop"), "last_phase": observer.phase}
    return {**common, "status": "step_cap_before_close", "step": obs.step, "last_phase": observer.phase}


def save_frame(out, case_id, frame, role, control, subdir=""):
    from PIL import Image

    inputs, truth, jpeg, rgb, masks = frame
    idir = out / "inputs" / case_id / subdir
    tdir = out / "truth" / case_id / subdir
    idir.mkdir(parents=True, exist_ok=True)
    tdir.mkdir(parents=True, exist_ok=True)
    for name, mask in masks.items():
        Image.fromarray(mask.astype("uint8") * 255).save(tdir / name)
    (idir / "wrist.jpg").write_bytes(jpeg)
    Image.fromarray(rgb).save(idir / "wrist.png")
    write_json(tdir / "truth.json", {**truth, "role": role})
    write_json(idir / "input.json", {**inputs, **control, "role": role})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pack", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--limit", type=int, default=len(CASES))
    cli.add_argument("--split", choices=("calibration", "confirm"))
    cli.add_argument("--case")
    cli.add_argument("--max-steps", type=int, default=450)
    args = cli.parse_args()
    if args.limit < 1 or args.max_steps < 1:
        cli.error("--limit and --max-steps must be positive")
    cases = [c for c in CASES if (args.split is None or c.split == args.split)
             and (args.case is None or c.id == args.case)][:args.limit]
    if not cases:
        cli.error("no case matches these arguments")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["RC_GHOST_TRACE"] = "0"
    os.environ["RC_DETERMINISTIC"] = "1"
    os.environ["RC_SAM3_WASHER"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("YOLO_CONFIG_DIR", str(args.out.resolve().parent / "yolo"))

    # These imports load NumPy and the packed policy after the CPU-only environment is pinned.
    from eval_fast import install_lazy_envelope
    import eval_teacher_submission as scorer

    out, pack = args.out.resolve(), args.pack.resolve()
    (out / "cases").mkdir(parents=True, exist_ok=True)
    build = build_metadata(pack)
    scorer._init("perception", str(pack), render=True)
    install_lazy_envelope()
    cell = scorer._W["cell"]
    for case in cases:
        print(f"running {case.id} ({case.split})", flush=True)
        path = out / "cases" / f"{case.id}.json"
        try:
            result = capture(case, cell, out, build, args.max_steps)
        except Exception as exc:
            write_json(path, {"case_id": case.id, **asdict(case), "status": "error", "error": str(exc)})
            raise
        write_json(path, result)
        text = json.dumps(result, allow_nan=False)
        print(text, flush=True)
        if result["status"] == "capture_missing":
            raise RuntimeError(f"missing wrist re-look on an actual grasp: {text}")


if __name__ == "__main__":
    main()
