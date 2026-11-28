"""Fastener corpus recipe and driver tests (no simulator required)."""
import io
import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

import gen_fastener_corpus as corpus  # noqa: E402

CONFIG = REPO / "configs" / "fastener_corpus_v1.json"


def test_default_recipe_counts_and_seed_ranges(tmp_path):
    plan = corpus.build_plan(CONFIG, tmp_path, workers=3)
    totals = plan["totals"]
    assert totals["tasks"] == 28
    assert totals["episodes_attempted"] == 1128
    assert totals["episodes_by_group"] == {"public": 192, "standin_hidden": 936}
    assert totals["episodes_by_variant"] == {"clean": 512, "dart_mild": 376, "dart_strong": 240}
    assert totals["estimated_frames"] == 411459
    assert totals["estimated_raw_tar_gb"] == [57.6, 69.9]
    assert totals["estimated_lerobot_gb"] == [2.5, 6.2]

    expected = {
        "public__clean": (96, 48, "10000-10047"),
        "public__dart_mild": (64, 32, "20000-20031"),
        "public__dart_strong": (32, 16, "30000-30015"),
        "standin_hidden__clean": (416, 16, "11000-11015"),
        "standin_hidden__dart_mild": (312, 12, "21000-21011"),
        "standin_hidden__dart_strong": (208, 8, "31000-31007"),
    }
    assert {b["id"]: (b["episodes"], b["episodes_per_task"], b["seed_spec"]) for b in plan["batches"]} == expected

    spans = [(b["seeds"][0], len(b["seeds"])) for b in plan["batches"]]
    for i, a in enumerate(spans):
        for b in spans[i + 1:]:
            assert not corpus.ranges_overlap(a[0], a[1], b[0], b[1])


def test_recipe_pins_tasks_present_in_standin_pack():
    recipe = corpus.load_recipe(CONFIG)
    hidden = next(group for group in recipe["groups"] if group["name"] == "standin_hidden")
    pack = set(corpus.pack_ids(REPO / "configs" / "fastener_tasks_v3"))
    assert set(hidden["tasks"]) <= pack
    assert len(hidden["tasks"]) == 26


def test_commands_and_import_labels(tmp_path):
    plan = corpus.build_plan(CONFIG, tmp_path, workers=3)
    hidden_strong = next(b for b in plan["batches"] if b["id"] == "standin_hidden__dart_strong")
    cmd = hidden_strong["command"]
    assert "--pack" in cmd
    assert cmd[cmd.index("--noise") + 1] == "0.01"
    assert cmd[cmd.index("--noise-prob") + 1] == "0.03"
    assert "--no-nudge" in cmd

    teacher_cmd = plan["import_commands"]["teacher_labels"]
    fallback_cmd = plan["import_commands"]["current_importer_applied_fallback"]
    assert "--action-source" in teacher_cmd
    assert teacher_cmd[teacher_cmd.index("--action-source") + 1] == "teacher"
    assert "--action-source" not in fallback_cmd
    assert fallback_cmd[fallback_cmd.index("--out") + 1] == "fastener_corpus_v1_applied"


def test_teacher_log_reporting_and_resume_status(tmp_path):
    plan = corpus.build_plan(CONFIG, tmp_path)
    batch = plan["batches"][0]
    log = Path(batch["log"])
    log.parent.mkdir(parents=True)
    lines = []
    for task in batch["tasks"]:
        for seed in batch["seeds"]:
            result = "OK" if seed % 2 == 0 else "FAIL"
            lines.append(f"[1/96] {task} seed {seed}: {result} 0.0 pts 10 steps {{}} ")
    first_task = batch["tasks"][0]
    first_seed = batch["seeds"][0]
    lines[0] = (f"[1/96] {first_task} seed {first_seed}: FAIL 0.0 pts 0 steps {{}} "
                "RuntimeError: simulated recorder failure")
    log.write_text("\n".join(lines))
    reported, successes, failures, errors = corpus.reported_expected(batch)
    assert reported == batch["episodes"]
    assert successes + failures == reported
    assert failures > 0
    assert errors == 1


def test_batch_fingerprint_detects_noise_recipe_change(tmp_path):
    plan = corpus.build_plan(CONFIG, tmp_path)
    batch = plan["batches"][1]
    assert not corpus.batch_inputs_match(batch)
    corpus.write_batch_fingerprint(batch)
    assert corpus.batch_inputs_match(batch)
    changed = dict(batch)
    changed["noise_std"] = batch["noise_std"] + 0.001
    assert not corpus.batch_inputs_match(changed)


def test_resume_requires_matching_batch_fingerprint(tmp_path):
    recipe = json.loads(CONFIG.read_text())
    recipe_path = tmp_path / "recipe.json"
    recipe_path.write_text(json.dumps(recipe))
    plan = corpus.build_plan(recipe_path, tmp_path)
    batch = next(b for b in plan["batches"] if b["id"] == "public__dart_mild")
    log = Path(batch["log"])
    log.parent.mkdir(parents=True)
    lines = [f"[{i}/{batch['episodes']}] {task} seed {seed}: OK 100.0 pts 20 steps {{'bolt': 'tilted'}} "
             for i, (task, seed) in enumerate(((t, s) for t in batch["tasks"] for s in batch["seeds"]), 1)]
    log.write_text("\n".join(lines))
    corpus.write_batch_fingerprint(batch)

    args = ["generate", "--config", str(recipe_path), "--root", str(tmp_path), "--dry-run",
            "--only", "public__dart_mild"]
    assert corpus.main(args) == 0
    summary = json.loads((tmp_path / "generation_summary.json").read_text())
    assert summary["batches"][0]["status"] == "skipped_reported_complete"

    recipe["variants"][1]["noise_std"] += 0.001
    recipe_path.write_text(json.dumps(recipe))
    assert corpus.main(args) == 0
    summary = json.loads((tmp_path / "generation_summary.json").read_text())
    assert summary["batches"][0]["status"] == "dry_run"


def test_complete_skip_retires_failed_rerun_archives_only_when_not_dry_run(tmp_path, monkeypatch):
    recipe = {
        "schema": 1,
        "name": "tiny_corpus",
        "engine": "f864e36",
        "label_action_source": "teacher",
        "variants": [{"name": "clean", "noise_std": 0.0, "noise_prob": 0.0, "seed_base": 10000}],
        "groups": [{"name": "public", "tasks": ["bolt_to_tray"], "seed_offset": 0,
                    "episodes_per_task": {"clean": 1}}],
    }
    recipe_path = tmp_path / "tiny.json"
    recipe_path.write_text(json.dumps(recipe))
    plan = corpus.build_plan(recipe_path, tmp_path)
    batch = plan["batches"][0]
    archive = tmp_path / "episodes" / "bolt_to_tray" / "10000.tar"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"stale")
    log = Path(batch["log"])
    log.parent.mkdir(parents=True)
    log.write_text("[1/1] bolt_to_tray seed 10000: FAIL 0.0 pts 20 steps {'bolt': 'tilted'} \n")
    corpus.write_batch_fingerprint(batch)

    rc = corpus.main(["generate", "--config", str(recipe_path), "--root", str(tmp_path), "--dry-run"])

    assert rc == 0
    assert archive.exists()
    assert not (tmp_path / "superseded" / batch["id"] / "bolt_to_tray" / "10000.tar").exists()
    summary = json.loads((tmp_path / "generation_summary.json").read_text())
    assert summary["batches"][0]["status"] == "skipped_reported_complete"
    assert summary["batches"][0]["retired_archives"] == 0

    monkeypatch.setattr(corpus, "engine_for_generate", lambda args: "/tmp/engine")
    rc = corpus.main(["generate", "--config", str(recipe_path), "--root", str(tmp_path)])
    assert rc == 0
    assert not archive.exists()
    assert (tmp_path / "superseded" / batch["id"] / "bolt_to_tray" / "10000.tar").exists()
    summary = json.loads((tmp_path / "generation_summary.json").read_text())
    assert summary["batches"][0]["retired_archives"] == 1


def test_generate_dry_run_needs_no_engine(tmp_path):
    rc = corpus.main(["generate", "--root", str(tmp_path), "--dry-run", "--only", "public__clean"])
    assert rc == 0
    summary = json.loads((tmp_path / "generation_summary.json").read_text())
    assert summary["dry_run"] is True
    assert len(summary["batches"]) == 1
    assert summary["batches"][0]["status"] == "dry_run"
    assert (tmp_path / "corpus_plan.json").exists()


def test_generate_returns_nonzero_for_failed_teacher_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus, "engine_for_generate", lambda args: "/tmp/engine")
    monkeypatch.setattr(corpus, "stream_command", lambda cmd, log_path, env: 2)
    rc = corpus.main(["generate", "--root", str(tmp_path), "--engine", "/tmp/engine",
                      "--only", "public__clean"])
    assert rc == 1
    summary = json.loads((tmp_path / "generation_summary.json").read_text())
    assert summary["complete"] is False
    assert summary["batches"][0]["returncode"] == 2


def test_failed_report_retires_stale_archive(tmp_path):
    plan = corpus.build_plan(CONFIG, tmp_path)
    batch = plan["batches"][0]
    task = batch["tasks"][0]
    seed = batch["seeds"][0]
    archive = tmp_path / "episodes" / task / f"{seed}.tar"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"stale successful recording")
    log = Path(batch["log"])
    log.parent.mkdir(parents=True)
    log.write_text(f"[1/96] {task} seed {seed}: FAIL 0.0 pts 20 steps {{'bolt': 'tilted'}} \n")

    retired = corpus.retire_failed_archives(batch, tmp_path / "episodes")

    assert retired == [archive]
    assert not archive.exists()
    first_copy = tmp_path / "superseded" / batch["id"] / task / f"{seed}.tar"
    assert first_copy.read_bytes() == b"stale successful recording"

    archive.write_bytes(b"newer stale recording")
    retired = corpus.retire_failed_archives(batch, tmp_path / "episodes")
    assert retired == [archive]
    copies = sorted((tmp_path / "superseded" / batch["id"] / task).glob(f"{seed}*.tar"))
    assert len(copies) == 2
    assert first_copy.read_bytes() == b"stale successful recording"


def test_audit_reports_actual_balance_and_storage(tmp_path):
    plan = corpus.build_plan(CONFIG, tmp_path)
    archive = tmp_path / "episodes" / "bolt_to_tray" / "10000.tar"
    archive.parent.mkdir(parents=True)
    meta = json.dumps({"task": "bolt_to_tray", "seed": 10000, "steps": 123, "success": True}).encode()
    with tarfile.open(archive, "w") as tf:
        info = tarfile.TarInfo("metadata.json")
        info.size = len(meta)
        tf.addfile(info, io.BytesIO(meta))
    audit = corpus.audit_episodes(plan)
    assert audit["episodes"] == 1
    assert audit["steps"] == 123
    assert audit["bytes"] == archive.stat().st_size
    assert audit["by_batch"]["public__clean"]["episodes"] == 1
    balance = audit["balance"]["public__clean"]
    assert balance["min_per_task"] == 0
    assert balance["max_per_task"] == 1
    assert balance["shortfalls"]["bolt_to_tray"] == 47


def test_tar_recorder_writes_schema_v3_goal_views(tmp_path):
    from rc.oracle.fastener_record import CAMS, TarRecorder

    def obs(step):
        images = {c: np.full((360, 640, 3), 40 + step, np.uint8) for c in CAMS}
        goals = {c: np.full((360, 640, 3), 120, np.uint8) for c in CAMS}
        proprio = SimpleNamespace(vector=lambda: np.zeros(20, dtype=np.float32))
        return SimpleNamespace(images=images, goal_images=goals, proprio=proprio, instruction="test instruction")

    cell = SimpleNamespace(joint_command=lambda: np.zeros(6))
    recorder = TarRecorder(tmp_path)
    first = obs(0)
    recorder.begin(cell, first, "bolt_to_tray", 10000)
    recorder.add(np.zeros(6), 1.0, SimpleNamespace(obs=obs(1)), "transport", dq_clean=np.zeros(6))
    recorder.end({"success": True, "score": 100.0, "quality": 1.0})

    with tarfile.open(tmp_path / "bolt_to_tray" / "10000.tar") as tf:
        names = set(tf.getnames())
        assert {"goal/wrist.jpg", "goal/left.jpg", "goal/right.jpg"} <= names
        meta = json.loads(tf.extractfile("metadata.json").read())
    assert meta["goal_schema"] == "three_view"
    assert meta["goal_views"] == ["left", "right", "wrist"]
