"""Import recorded fastener episodes (tar archives) into a LeRobot v3 dataset for training.

Archive layout (as in the public `w3joe/rc-public-sim-episodes` set and, we expect, the kick-off data):
    images/{wrist,left,right}/NNNN.jpg   640x360 RGB at 20 Hz, one per observation (T+1)
    goal.jpg                             640x480 finished scene
    state.npy  (T+1, 20)                 joint_pos[6] joint_vel[6] gripper ee_pos[3] ee_quat_wxyz[4]
    action.npy (T, 7)                    applied joint_delta_rad[6] + absolute_gripper (0 closed, 1 open)
    action_teacher.npy (T, 7) optional   clean pre-noise teacher joint_delta_rad[6] + absolute_gripper
    metadata.json                        task, seed, success, instruction, ...

Written features: observation.images.{left,right,wrist} (H x W, default 144 x 256, 16:9 like the cameras),
observation.state (20), action (absolute joint target after the step + gripper, our default label),
action_delta (the matching joint delta + gripper), task = the episode's instruction.

Labels default to `--action-source auto`: when `action_teacher.npy` exists (fastener teacher recordings),
`action_delta` is the clean pre-noise teacher action and `action` is the matching commanded joint target;
otherwise both use the applied `action.npy` exactly as before. Use `--action-source applied` to force the
applied actions, or `teacher` to skip archives without clean labels.

    python -m rc.data.import_episodes --src $RC_STORE/data/rc_public_sim/episodes --out fast_v1 --workers 3
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
import tarfile
import time
import uuid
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


LABEL_SOURCES = ("auto", "teacher", "applied")


def _npy(tf: tarfile.TarFile, name: str) -> np.ndarray:
    member = tf.extractfile(name)
    if member is None:
        raise KeyError(f"missing {name}")
    return np.load(io.BytesIO(member.read())).astype(np.float32)


def _valid_actions(arr: np.ndarray) -> bool:
    return arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] == 7 and bool(np.isfinite(arr).all())


def load_episode(args: tuple[str, int, int] | tuple[str, int, int, str]) -> dict | None:
    """Decode one archive into resized frames + labels (runs in a worker process)."""
    path, h, w = args[:3]
    action_source = args[3] if len(args) > 3 else "auto"
    try:
        with tarfile.open(path) as tf:
            names = set(tf.getnames())
            get = lambda n: tf.extractfile(n).read()  # noqa: E731
            meta = json.loads(get("metadata.json"))
            if not meta.get("success", True):
                return {"skip": "not a success", "path": path}
            st = _npy(tf, "state.npy")
            applied = _npy(tf, "action.npy")
            if not _valid_actions(applied):
                return {"skip": f"bad action.npy shape/values {applied.shape}", "path": path}
            teacher = (_npy(tf, "action_teacher.npy")
                       if action_source != "applied" and "action_teacher.npy" in names else None)
            if teacher is not None and (not _valid_actions(teacher) or teacher.shape != applied.shape):
                return {"skip": f"bad action_teacher.npy shape/values {teacher.shape} vs {applied.shape}",
                        "path": path}
            if action_source == "teacher" and teacher is None:
                return {"skip": "no action_teacher.npy", "path": path}
            use_teacher = action_source != "applied" and teacher is not None
            labels = teacher if use_teacher else applied
            label_source = "teacher" if use_teacher else "applied"
            T = len(labels)
            if st.ndim != 2 or st.shape[0] < T or st.shape[1] != 20 or not np.isfinite(st[:T]).all():
                return {"skip": f"bad state.npy shape/values {st.shape} for {T} actions", "path": path}
            frames = {c: [] for c in CAMS}
            for c in CAMS:
                for t in range(T):
                    im = Image.open(io.BytesIO(get(f"images/{c}/{t:04d}.jpg"))).convert("RGB")
                    frames[c].append(np.asarray(im.resize((w, h), Image.BILINEAR)))
            # Reconstruct the commanded joints before each step from the applied deltas. That baseline
            # matters for DART/noise recordings: the clean teacher delta is relative to the visited command,
            # not to a noiseless cumulative-sum trajectory. For applied labels this reduces to q0+cumsum(applied).
            applied_cumsum = np.cumsum(applied[:, :6].astype(np.float64), axis=0)
            command_before = st[0, :6].astype(np.float64) + applied_cumsum - applied[:, :6].astype(np.float64)
            target = command_before + labels[:, :6].astype(np.float64)
            absolute = np.concatenate([target.astype(np.float32), labels[:, 6:7]], axis=1)
            return {"path": path, "meta": meta, "state": st[:T], "action": absolute, "delta": labels,
                    "label_source": label_source, "frames": {c: np.stack(v) for c, v in frames.items()}}
    except Exception as exc:  # noqa: BLE001  a broken archive is skipped, not fatal
        return {"skip": f"{type(exc).__name__}: {exc}", "path": path}


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def _encoder_opens(encoder, width: int, height: int) -> bool:
    """Probe hardware encoder usability in a child so CUDA/NVENC state is not initialized before fork."""
    probe = """
import sys
from fractions import Fraction
import av
ctx = av.CodecContext.create(sys.argv[1], 'w')
ctx.width = int(sys.argv[3])
ctx.height = int(sys.argv[4])
ctx.pix_fmt = sys.argv[2]
ctx.time_base = Fraction(1, 20)
ctx.open()
"""
    try:
        proc = subprocess.run([sys.executable, "-c", probe, encoder.vcodec, encoder.pix_fmt, str(width), str(height)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        return proc.returncode == 0
    except Exception:  # noqa: BLE001  timeout/spawn failure means the hardware probe cannot be trusted
        return False


def _rgb_encoder(vcodec: str, width: int, height: int):
    from lerobot.configs.video import RGBEncoderConfig

    encoder = RGBEncoderConfig(vcodec=vcodec)
    if vcodec == "auto" and encoder.vcodec != "libsvtav1" and not _encoder_opens(encoder, width, height):
        print(f"[import] auto-selected encoder {encoder.vcodec} cannot open here; using libsvtav1", file=sys.stderr)
        encoder = RGBEncoderConfig(vcodec="libsvtav1")
    return encoder


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, help="folder with <task>/<seed>.tar archives")
    ap.add_argument("--out", required=True, help="dataset name under $RC_STORE/lerobot, or an absolute path")
    ap.add_argument("--tasks", default="", help="comma list; default every task folder")
    ap.add_argument("--limit", type=int, default=0, help="max archives per task (0 = all)")
    ap.add_argument("--height", type=int, default=144)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--action-source", choices=LABEL_SOURCES, default="auto",
                    help="label source: auto = clean teacher actions when present, otherwise applied")
    ap.add_argument("--vcodec", default="auto",
                    help="video encoder: auto uses hardware when available (h264_videotoolbox on macOS)")
    ap.add_argument("--encoder-threads", type=int, default=0, help="codec threads; 0 lets the codec decide")
    a = ap.parse_args()

    import os

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    src = Path(a.src)
    tasks = [t for t in a.tasks.split(",") if t] or sorted(p.name for p in src.iterdir() if p.is_dir())
    paths: list[str] = []
    for t in tasks:
        ps = sorted(str(p) for p in (src / t).glob("*.tar"))
        paths += ps[: a.limit] if a.limit else ps
    # interleave tasks so a partial import is still balanced (numeric seeds first; names need not be integers)
    def sort_key(p: str) -> tuple[int, str]:
        try:
            return int(Path(p).stem) % 997, p
        except ValueError:
            return 997, p
    paths.sort(key=sort_key)
    out = Path(a.out) if a.out.startswith("/") else Path(os.environ.get("RC_STORE", "/Volumes/YES/rc")) / "lerobot" / a.out
    if out.is_symlink() or (out.exists() and not out.is_dir()):
        raise SystemExit(f"import_episodes: error: output path {out} exists and is not a real dataset directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = out.parent / f".{out.name}.import-{uuid.uuid4().hex[:8]}"
    if stage.exists() or stage.is_symlink():
        _remove(stage)
    moved = False
    try:
        ds = LeRobotDataset.create(repo_id=f"local/{out.name}", fps=20, features=features(a.height, a.width),
                                   root=stage, robot_type="ur12e_2f140", use_videos=True,
                                   rgb_encoder=_rgb_encoder(a.vcodec, a.width, a.height),
                                   encoder_threads=a.encoder_threads or None)
        t0, n, frames, skipped = time.time(), 0, 0, []
        per_task: dict[str, int] = {}
        label_sources: dict[str, int] = {}
        with Pool(a.workers) as pool, (stage / "episodes_meta.jsonl").open("w") as mf:
            jobs = [(p, a.height, a.width, a.action_source) for p in paths]
            for ep in pool.imap(load_episode, jobs, chunksize=1):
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
                mf.write(json.dumps({"episode_index": n, "archive": ep["path"], "label_source": ep["label_source"],
                                     **meta}) + "\n")
                per_task[meta["task"]] = per_task.get(meta["task"], 0) + 1
                label_sources[ep["label_source"]] = label_sources.get(ep["label_source"], 0) + 1
                n += 1
                frames += T
                if n % 25 == 0:
                    print(f"[import] {n}/{len(paths)} episodes, {frames} frames, {time.time() - t0:.0f}s", flush=True)
        if n == 0:
            raise SystemExit(f"import_episodes: error: no episodes imported ({len(skipped)} skipped); "
                             f"existing dataset at {out} left unchanged")
        ds.finalize()
        summary = {"episodes": n, "frames": frames, "per_task": per_task, "label_sources": label_sources,
                   "action_source": a.action_source, "skipped": len(skipped),
                   "skip_samples": skipped[:5], "seconds": round(time.time() - t0), "root": str(out)}
        (stage / "import_summary.json").write_text(json.dumps(summary, indent=2))

        backup = None
        if out.exists() or out.is_symlink():
            backup = out.parent / f".{out.name}.replaced-{uuid.uuid4().hex[:8]}"
            out.rename(backup)
        try:
            stage.rename(out)
            moved = True
        except Exception:
            if backup is not None and backup.exists() and not out.exists():
                backup.rename(out)
            raise
        if backup is not None:
            _remove(backup)
        print(json.dumps(summary))
    finally:
        if not moved and (stage.exists() or stage.is_symlink()):
            _remove(stage)


if __name__ == "__main__":
    main()
