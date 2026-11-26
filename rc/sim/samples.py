"""Write sample renders for the perception agent.

    python -m rc.sim.samples [--seeds 0-4] [--width 320 --height 240]

Per task/seed folder $RC_STORE/cache/samples/<task_id>_<seed>/:
  <cam>.png (overhead/left/right/wrist), goal_<cam>.png (third-person), masks.npz ("<cam>/<name>" -> HxW bool,
  names = active objects + "robot"), spec.json (TaskSpec, objects, goal poses, cameras K / T_world_cam
  in OpenCV convention, stage). Writes READY when done.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict

import numpy as np
from PIL import Image

from rc.common.paths import cache_dir
from rc.common.types import TASK_IDS


def parse_range(s: str) -> list[int]:
    out: list[int] = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def dump(env, out_dir) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    obs = env.observe()
    for c, img in obs.images.items():
        Image.fromarray(img).save(out_dir / f"{c}.png")
    for c, img in obs.goal_images.items():
        Image.fromarray(img).save(out_dir / f"goal_{c}.png")
    priv = env.privileged(masks=True)
    all_masks = dict(priv.masks)
    if hasattr(env, "goal_masks"):
        all_masks.update(env.goal_masks())            # "goal_<cam>/<name>", read by rc.perception.samples
    np.savez_compressed(out_dir / "masks.npz", **{f"{c}/{n}": m for c, cm in all_masks.items() for n, m in cm.items()})
    meta = {
        "spec": asdict(priv.spec),
        "stage": priv.stage, "stage_index": priv.stage_index,
        "objects": {n: {"pos": o.pos.tolist(), "quat": o.quat.tolist(), "size": o.size.tolist(),
                        "color": list(o.color)} for n, o in priv.objects.items()},
        "goal_poses": {n: {"pos": o.pos.tolist(), "quat": o.quat.tolist()} for n, o in priv.goal_poses.items()},
        "cameras": {c: {"K": v["K"].tolist(), "T_world_cam": v["T_world_cam"].tolist(), "w": v["w"], "h": v["h"],
                        "convention": v["convention"]} for c, v in priv.cameras.items()},
        "proprio": obs.proprio.to_json(),
    }
    (out_dir / "spec.json").write_text(json.dumps(meta, indent=1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    a = ap.parse_args(argv)
    from rc.sim.mockcell import MockCell
    env = MockCell(width=a.width, height=a.height)
    root = cache_dir("samples")
    tasks = TASK_IDS if a.tasks == "all" else tuple(a.tasks.split(","))
    for t in tasks:
        for s in parse_range(a.seeds):
            env.reset(t, s)
            dump(env, root / f"{t}_{s}")
    (root / "READY").write_text(json.dumps({"tasks": list(tasks), "seeds": parse_range(a.seeds),
                                            "size": [a.width, a.height]}))
    print(f"wrote samples for {len(tasks)} tasks to {root}")


if __name__ == "__main__":
    main()
