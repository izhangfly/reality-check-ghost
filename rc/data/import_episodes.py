"""Import recorded fastener episodes (tar archives) into a LeRobot v3 dataset for training.

Archive layout (as in the public `w3joe/rc-public-sim-episodes` set and, we expect, the kick-off data):
    images/{wrist,left,right}/NNNN.jpg   640x360 RGB at 20 Hz, one per observation (T+1)
    goal.jpg                             640x480 finished scene
    state.npy  (T+1, 20)                 joint_pos[6] joint_vel[6] gripper ee_pos[3] ee_quat_wxyz[4]
    action.npy (T, 7)                    joint_delta_rad[6] absolute_gripper (0 closed, 1 open)
    metadata.json                        task, seed, success, instruction, ...

Written features: observation.images.{left,right,wrist} (H x W, default 144 x 256, 16:9 like the cameras),
observation.state (20), action (absolute joint target after the step + gripper, our default label),
action_delta (the recorded delta + gripper), task = the episode's instruction.

    python -m rc.data.import_episodes --src $RC_STORE/data/rc_public_sim/episodes --out fast_v1 --workers 3
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import tarfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

CAMS = ("left", "right", "wrist")
STATE_NAMES = ([f"{j}.pos" for j in ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")]
               + [f"{j}.vel" for j in ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")]
               + ["gripper", "ee.x", "ee.y", "ee.z", "ee.qw", "ee.qx", "ee.qy", "ee.qz"])
ACT_NAMES = [f"j{i}.cmd" for i in range(6)] + ["gripper"]


def features(h: int, w: int) -> dict:
    img = {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]}
    f = {f"observation.images.{c}": dict(img) for c in CAMS}
    f["observation.state"] = {"dtype": "float32", "shape": (20,), "names": STATE_NAMES}
    f["action"] = {"dtype": "float32", "shape": (7,), "names": ACT_NAMES}
    f["action_delta"] = {"dtype": "float32", "shape": (7,), "names": ACT_NAMES}
    return f


def load_episode(args: tuple[str, int, int]) -> dict | None:
    """Decode one archive into resized frames + labels (runs in a worker process)."""
    path, h, w = args
    try:
        tf = tarfile.open(path)
        get = lambda n: tf.extractfile(n).read()  # noqa: E731
        meta = json.loads(get("metadata.json"))
        if not meta.get("success", True):
            return {"skip": "not a success", "path": path}
        st = np.load(io.BytesIO(get("state.npy"))).astype(np.float32)
        ac = np.load(io.BytesIO(get("action.npy"))).astype(np.float32)
        T = len(ac)
        if st.shape[0] < T or st.shape[1] != 20 or ac.shape[1] != 7:
            return {"skip": f"shapes state {st.shape} action {ac.shape}", "path": path}
        frames = {c: [] for c in CAMS}
        for c in CAMS:
            for t in range(T):
                im = Image.open(io.BytesIO(get(f"images/{c}/{t:04d}.jpg"))).convert("RGB")
                frames[c].append(np.asarray(im.resize((w, h), Image.BILINEAR)))
        target = st[0, :6].astype(np.float64) + np.cumsum(ac[:, :6].astype(np.float64), axis=0)
        absolute = np.concatenate([target.astype(np.float32), ac[:, 6:7]], axis=1)
        return {"path": path, "meta": meta, "state": st[:T], "action": absolute, "delta": ac,
                "frames": {c: np.stack(v) for c, v in frames.items()}}
    except Exception as exc:  # noqa: BLE001  a broken archive is skipped, not fatal
        return {"skip": f"{type(exc).__name__}: {exc}", "path": path}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, help="folder with <task>/<seed>.tar archives")
    ap.add_argument("--out", required=True, help="dataset name under $RC_STORE/lerobot, or an absolute path")
    ap.add_argument("--tasks", default="", help="comma list; default every task folder")
    ap.add_argument("--limit", type=int, default=0, help="max archives per task (0 = all)")
    ap.add_argument("--height", type=int, default=144)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()

    import os

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    src = Path(a.src)
    tasks = [t for t in a.tasks.split(",") if t] or sorted(p.name for p in src.iterdir() if p.is_dir())
    paths: list[str] = []
    for t in tasks:
        ps = sorted(str(p) for p in (src / t).glob("*.tar"))
        paths += ps[: a.limit] if a.limit else ps
    # interleave tasks so a partial import is still balanced
    paths.sort(key=lambda p: (int(Path(p).stem) % 997, p))
    out = Path(a.out) if a.out.startswith("/") else Path(os.environ.get("RC_STORE", "/Volumes/YES/rc")) / "lerobot" / a.out
    if out.exists():
        shutil.rmtree(out)
    ds = LeRobotDataset.create(repo_id=f"local/{out.name}", fps=20, features=features(a.height, a.width), root=out,
                               robot_type="ur12e_2f140", use_videos=True)
    t0, n, frames, skipped = time.time(), 0, 0, []
    per_task: dict[str, int] = {}
    with Pool(a.workers) as pool, (out / "episodes_meta.jsonl").open("w") as mf:
        for ep in pool.imap(load_episode, [(p, a.height, a.width) for p in paths], chunksize=1):
            if ep is None or "skip" in ep:
                skipped.append(ep)
                continue
            T = len(ep["action"])
            for t in range(T):
                row = {f"observation.images.{c}": ep["frames"][c][t] for c in CAMS}
                row["observation.state"] = ep["state"][t]
                row["action"] = ep["action"][t]
                row["action_delta"] = ep["delta"][t]
                row["task"] = ep["meta"].get("instruction") or ep["meta"]["task"]
                ds.add_frame(row)
            ds.save_episode()
            meta = {k: ep["meta"].get(k) for k in ("task", "seed", "success", "score", "steps", "instruction",
                                                    "public_engine_commit")}
            mf.write(json.dumps({"episode_index": n, "archive": ep["path"], **meta}) + "\n")
            per_task[meta["task"]] = per_task.get(meta["task"], 0) + 1
            n += 1
            frames += T
            if n % 25 == 0:
                print(f"[import] {n}/{len(paths)} episodes, {frames} frames, {time.time() - t0:.0f}s", flush=True)
    ds.finalize()
    summary = {"episodes": n, "frames": frames, "per_task": per_task, "skipped": len(skipped),
               "skip_samples": skipped[:5], "seconds": round(time.time() - t0), "root": str(out)}
    (out / "import_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
