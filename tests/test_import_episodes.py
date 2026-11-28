import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

from rc.data.import_episodes import load_episode

ROOT = Path(__file__).resolve().parents[1]


def _jpg(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _npy(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.asarray(arr, np.float32))
    return buf.getvalue()


def write_episode(src: Path, seed: int, teacher: bool = True, T: int = 3,
                  applied: np.ndarray | None = None, clean: np.ndarray | None = None,
                  task: str = "bolt_to_tray") -> Path:
    d = src / task
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{seed}.tar"
    if applied is None:
        applied = np.tile(np.r_[0.01, np.zeros(5), 0.5], (T, 1)).astype(np.float32)
    if clean is None:
        clean = np.tile(np.r_[0.02, -0.01, np.zeros(4), 0.7], (T, 1)).astype(np.float32)
    state = np.zeros((T + 1, 20), np.float32)
    state[:, :6] = 0.1
    state[:, 12] = 1.0
    meta = {"task": task, "seed": seed, "success": True, "instruction": "put the bolt in the tray"}
    with tarfile.open(path, "w") as tf:
        def put(name: str, data: bytes) -> None:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

        for cam in ("wrist", "left", "right"):
            for t in range(T + 1):
                img = np.full((360, 640, 3), 20 + t * 30, np.uint8)
                img[:, :, 1] = 80 if cam == "left" else 120
                put(f"images/{cam}/{t:04d}.jpg", _jpg(img))
        put("state.npy", _npy(state))
        put("action.npy", _npy(applied))
        if teacher:
            put("action_teacher.npy", _npy(clean))
        put("metadata.json", json.dumps(meta).encode())
    return path


def test_auto_uses_teacher_delta_on_the_applied_command_baseline(tmp_path):
    applied = np.array([[0.01, 0, 0, 0, 0, 0, 0.5],
                        [0.03, 0, 0, 0, 0, 0, 0.5],
                        [0.00, 0, 0, 0, 0, 0, 0.5]], np.float32)
    clean = np.array([[0.02, -0.01, 0, 0, 0, 0, 0.7],
                      [0.02, -0.01, 0, 0, 0, 0, 0.7],
                      [0.02, -0.01, 0, 0, 0, 0, 0.7]], np.float32)
    path = write_episode(tmp_path, 0, teacher=True, applied=applied, clean=clean)

    ep = load_episode((str(path), 32, 64, "auto"))

    assert ep["label_source"] == "teacher"
    # The clean action is relative to the command actually visited after previous noisy/applied actions:
    # q0=0.1, so rows are 0.1+clean0, 0.1+applied0+clean1, 0.1+applied0+applied1+clean2.
    np.testing.assert_allclose(ep["action"][:, 0], [0.12, 0.13, 0.16], rtol=1e-6)
    np.testing.assert_allclose(ep["action"][:, 1], [0.09, 0.09, 0.09], rtol=1e-6)
    np.testing.assert_allclose(ep["delta"], clean, rtol=1e-6)


def test_applied_fallback_and_forced_applied_mode_are_unchanged(tmp_path):
    no_teacher = write_episode(tmp_path, 0, teacher=False)
    with_teacher = write_episode(tmp_path, 1, teacher=True)

    ep = load_episode((str(no_teacher), 32, 64, "auto"))
    assert ep["label_source"] == "applied"
    np.testing.assert_allclose(ep["action"][:, 0], [0.11, 0.12, 0.13], rtol=1e-6)
    np.testing.assert_allclose(ep["delta"][:, 0], [0.01, 0.01, 0.01], rtol=1e-6)

    forced = load_episode((str(with_teacher), 32, 64, "applied"))
    assert forced["label_source"] == "applied"
    np.testing.assert_allclose(forced["action"][:, 0], [0.11, 0.12, 0.13], rtol=1e-6)
    np.testing.assert_allclose(forced["delta"][:, 0], [0.01, 0.01, 0.01], rtol=1e-6)

    strict = load_episode((str(no_teacher), 32, 64, "teacher"))
    assert strict["skip"] == "no action_teacher.npy"


def test_malformed_teacher_actions_never_fall_back_silently(tmp_path):
    path = write_episode(tmp_path, 0, teacher=True)
    # Rewrite the archive with a teacher array of the wrong length.
    with tarfile.open(path, "w") as tf:
        def put(name: str, data: bytes) -> None:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

        put("state.npy", _npy(np.zeros((4, 20), np.float32)))
        put("action.npy", _npy(np.zeros((3, 7), np.float32)))
        put("action_teacher.npy", _npy(np.zeros((2, 7), np.float32)))
        put("metadata.json", json.dumps({"task": "bolt_to_tray", "seed": 0, "success": True}).encode())
        for cam in ("wrist", "left", "right"):
            for t in range(3):
                put(f"images/{cam}/{t:04d}.jpg", _jpg(np.zeros((360, 640, 3), np.uint8)))

    ep = load_episode((str(path), 32, 64, "auto"))
    assert "bad action_teacher.npy" in ep["skip"]


def test_cli_writes_valid_lerobot_v3_dataset_with_mixed_label_sources(tmp_path):
    src = tmp_path / "episodes"
    out = tmp_path / "lerobot_out"
    write_episode(src, 0, teacher=True)
    write_episode(src, 1, teacher=False)
    cmd = [sys.executable, "-m", "rc.data.import_episodes", "--src", str(src), "--out", str(out),
           "--workers", "1", "--height", "32", "--width", "64", "--action-source", "auto"]
    proc = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr

    summary = json.loads((out / "import_summary.json").read_text())
    assert summary["episodes"] == 2
    assert summary["frames"] == 6
    assert summary["label_sources"] == {"teacher": 1, "applied": 1}
    meta_lines = [json.loads(x) for x in (out / "episodes_meta.jsonl").read_text().splitlines()]
    assert [x["label_source"] for x in meta_lines] == ["teacher", "applied"]

    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["codebase_version"].startswith("v3")
    assert info["total_episodes"] == 2
    assert info["total_frames"] == 6
    for key in ("observation.images.left", "observation.images.right", "observation.images.wrist"):
        assert info["features"][key]["dtype"] == "video"

    import pyarrow.parquet as pq
    table = pq.read_table(out / "data" / "chunk-000" / "file-000.parquet")
    rows = table.to_pylist()
    teacher_rows = [r for r in rows if r["episode_index"] == 0]
    applied_rows = [r for r in rows if r["episode_index"] == 1]
    np.testing.assert_allclose([r["action"][0] for r in teacher_rows], [0.12, 0.13, 0.14], rtol=1e-5)
    np.testing.assert_allclose([r["action_delta"][0] for r in teacher_rows], [0.02, 0.02, 0.02], rtol=1e-5)
    np.testing.assert_allclose([r["action"][0] for r in applied_rows], [0.11, 0.12, 0.13], rtol=1e-5)

    from rc.train.train import select_features
    inputs, outputs = select_features(info["features"], "auto")
    assert sorted(inputs) == ["observation.images.left", "observation.images.right",
                              "observation.images.wrist", "observation.state"]
    assert sorted(outputs) == ["action"]

    rerun = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, timeout=120)
    assert rerun.returncode == 0, rerun.stdout + rerun.stderr
    assert json.loads((out / "import_summary.json").read_text())["episodes"] == 2


def test_empty_strict_teacher_import_fails_without_replacing_existing_output(tmp_path):
    src = tmp_path / "episodes"
    out = tmp_path / "lerobot_out"
    out.mkdir()
    sentinel = out / "sentinel.txt"
    sentinel.write_text("keep me")
    write_episode(src, 0, teacher=False)

    cmd = [sys.executable, "-m", "rc.data.import_episodes", "--src", str(src), "--out", str(out),
           "--workers", "1", "--height", "32", "--width", "64", "--action-source", "teacher"]
    proc = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, timeout=120)

    assert proc.returncode != 0
    assert "no episodes imported" in proc.stderr
    assert sentinel.read_text() == "keep me"
    assert not (out / "import_summary.json").exists()
    assert not list(tmp_path.glob("*.import-*"))
    assert not list(tmp_path.glob("*.replaced-*"))


def test_existing_file_or_symlink_output_is_rejected_not_replaced(tmp_path):
    src = tmp_path / "episodes"
    write_episode(src, 0, teacher=True)

    for kind in ("file", "symlink"):
        out = tmp_path / f"out-{kind}"
        if kind == "file":
            out.write_text("keep me")
        else:
            target = tmp_path / "target.txt"
            target.write_text("keep target")
            out.symlink_to(target)
        cmd = [sys.executable, "-m", "rc.data.import_episodes", "--src", str(src), "--out", str(out),
               "--workers", "1", "--height", "32", "--width", "64", "--action-source", "teacher"]
        proc = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, timeout=120)

        assert proc.returncode != 0
        assert "not a real dataset directory" in proc.stderr
        if kind == "file":
            assert out.read_text() == "keep me"
        else:
            assert out.is_symlink()
            assert target.read_text() == "keep target"
