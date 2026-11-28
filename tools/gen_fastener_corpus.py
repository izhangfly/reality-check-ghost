"""Plan or generate the reproducible fastener teacher corpus.

The driver only orchestrates `tools/teacher_fastener.py record`; it does not change teacher, perception,
evaluation or submission code. Heavy outputs stay under `$RC_STORE`.

    . tools/env.sh
    python tools/gen_fastener_corpus.py plan --root "$RC_STORE/teacher/fastener_corpus_v1"
    RC_MAX_WORKERS=3 python tools/gen_fastener_corpus.py generate \
        --root "$RC_STORE/teacher/fastener_corpus_v1" --workers 3 \
        --engine "$RC_STORE/org/reality-check-contestants/engine"

`generate --dry-run` needs no simulator and prints the exact teacher commands it would run.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "fastener_corpus_v1.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def repo_path(text: str | Path) -> Path:
    p = Path(text)
    return p if p.is_absolute() else ROOT / p


def pack_ids(directory: Path) -> list[str]:
    """Task ids in a stand-in pack folder, without importing the engine."""
    ids: list[str] = []
    for path in sorted(directory.glob("*.json")):
        doc = json.loads(path.read_text())
        entries = [doc] if isinstance(doc, dict) and "task_id" in doc else doc["tasks"]
        ids.extend(entry["task_id"] for entry in entries)
    return ids


def compact_numbers(values: list[int]) -> str:
    """Compact a sorted integer list into comma-separated contiguous ranges."""
    if not values:
        return ""
    parts: list[str] = []
    start = prev = values[0]
    for value in values[1:]:
        if value == prev + 1:
            prev = value
            continue
        parts.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = value
    parts.append(str(start) if start == prev else f"{start}-{prev}")
    return ",".join(parts)


def ranges_overlap(a_start: int, a_count: int, b_start: int, b_count: int) -> bool:
    return a_start < b_start + b_count and b_start < a_start + a_count


def load_recipe(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    recipe = json.loads(path.read_text())
    if recipe.get("schema") != 1:
        raise ValueError(f"{path}: schema must be 1")
    variants = recipe.get("variants") or []
    groups = recipe.get("groups") or []
    if not variants or not groups:
        raise ValueError(f"{path}: variants and groups must be nonempty")
    vnames = [v["name"] for v in variants]
    if len(vnames) != len(set(vnames)):
        raise ValueError(f"{path}: duplicate variant names")
    if len({v["seed_base"] for v in variants}) != len(variants):
        raise ValueError(f"{path}: duplicate variant seed_base values")

    seen_tasks: set[str] = set()
    batches: list[tuple[str, str, int, int]] = []
    for group in groups:
        counts = group.get("episodes_per_task") or {}
        unknown = sorted(set(counts) - set(vnames))
        if unknown:
            raise ValueError(f"{path}: group {group['name']} uses unknown variants {unknown}")
        if any(int(counts.get(v, 0)) < 0 for v in vnames):
            raise ValueError(f"{path}: negative episode count in group {group['name']}")
        if "tasks" in group:
            tasks = list(group["tasks"])
        elif "tasks_from" in group:
            tasks = pack_ids(repo_path(group["tasks_from"]))
        else:
            raise ValueError(f"{path}: group {group['name']} needs tasks or tasks_from")
        if not tasks:
            raise ValueError(f"{path}: group {group['name']} has no tasks")
        duplicate = sorted({t for t in tasks if t in seen_tasks or tasks.count(t) > 1})
        if duplicate:
            raise ValueError(f"{path}: duplicate task ids {duplicate}")
        seen_tasks.update(tasks)
        group["_tasks"] = tasks
        for variant in variants:
            count = int(counts.get(variant["name"], 0))
            if count:
                start = int(variant["seed_base"]) + int(group.get("seed_offset", 0))
                batches.append((group["name"], variant["name"], start, count))

    for i, a in enumerate(batches):
        for b in batches[i + 1:]:
            if ranges_overlap(a[2], a[3], b[2], b[3]):
                raise ValueError(f"{path}: seed ranges overlap: {a} and {b}")
    recipe["_path"] = str(path)
    return recipe


def mean_steps(recipe: dict[str, Any], task: str) -> float:
    model = recipe.get("storage_model") or {}
    means = model.get("mean_steps") or {}
    return float(means.get(task, means.get("standin_default", 360.0)))


def shell_join(cmd: list[str]) -> str:
    return shlex.join(cmd)


def build_plan(recipe_path: str | Path, root: str | Path, workers: int = 2) -> dict[str, Any]:
    recipe = load_recipe(recipe_path)
    root = Path(root)
    episodes_root = root / "episodes"
    logs_root = root / "logs"
    batches: list[dict[str, Any]] = []

    for group in recipe["groups"]:
        tasks = list(group["_tasks"])
        for variant in recipe["variants"]:
            count = int((group.get("episodes_per_task") or {}).get(variant["name"], 0))
            if not count:
                continue
            start = int(variant["seed_base"]) + int(group.get("seed_offset", 0))
            seeds = list(range(start, start + count))
            seed_text = compact_numbers(seeds)
            batch_id = f"{group['name']}__{variant['name']}"
            cmd = [
                sys.executable, str(ROOT / "tools" / "teacher_fastener.py"), "record",
                "--tasks", ",".join(tasks),
                "--seeds", seed_text,
                "--workers", str(workers),
                "--out", str(episodes_root),
                "--state", "truth",
                "--no-nudge",
                "--noise", format(float(variant["noise_std"]), ".8g"),
                "--noise-prob", format(float(variant["noise_prob"]), ".8g"),
            ]
            pack = group.get("pack") or ""
            if pack:
                cmd += ["--pack", str(repo_path(pack))]
            step_factor = float(variant.get("step_factor", 1.0))
            frames = sum(mean_steps(recipe, task) for task in tasks) * count * step_factor
            episodes = len(tasks) * count
            batches.append({
                "id": batch_id,
                "group": group["name"],
                "variant": variant["name"],
                "tasks": tasks,
                "episodes_per_task": count,
                "episodes": episodes,
                "seeds": seeds,
                "seed_spec": seed_text,
                "noise_std": float(variant["noise_std"]),
                "noise_prob": float(variant["noise_prob"]),
                "estimated_frames": round(frames),
                "pack": pack,
                "log": str(logs_root / f"{batch_id}.log"),
                "command": cmd,
                "command_shell": shell_join(cmd),
            })

    episodes_by_group: dict[str, int] = {}
    episodes_by_variant: dict[str, int] = {}
    task_count = len({task for group in recipe["groups"] for task in group["_tasks"]})
    for batch in batches:
        episodes_by_group[batch["group"]] = episodes_by_group.get(batch["group"], 0) + batch["episodes"]
        episodes_by_variant[batch["variant"]] = episodes_by_variant.get(batch["variant"], 0) + batch["episodes"]
    frames = sum(batch["estimated_frames"] for batch in batches)
    model = recipe.get("storage_model") or {}
    raw_low, raw_high = model.get("raw_tar_bytes_per_frame_all_cameras", [55_000, 80_000])
    lr_low, lr_high = model.get("lerobot_bytes_per_frame_all_cameras", [6_000, 15_000])
    dataset_name = recipe["name"]
    import_base = [
        sys.executable, "-m", "rc.data.import_episodes",
        "--src", str(episodes_root),
        "--out", dataset_name,
        "--workers", str(workers),
    ]
    teacher_import = import_base + ["--action-source", recipe.get("label_action_source", "teacher")]
    applied_import = list(import_base)
    applied_import[applied_import.index("--out") + 1] = f"{dataset_name}_applied"
    plan = {
        "schema": 1,
        "name": recipe["name"],
        "engine": recipe.get("engine", ""),
        "recipe_path": str(recipe_path),
        "label_action_source": recipe.get("label_action_source", "teacher"),
        "root": str(root),
        "episodes_root": str(episodes_root),
        "logs_root": str(logs_root),
        "workers": workers,
        "batches": batches,
        "totals": {
            "tasks": task_count,
            "episodes_attempted": sum(batch["episodes"] for batch in batches),
            "episodes_by_group": episodes_by_group,
            "episodes_by_variant": episodes_by_variant,
            "estimated_frames": round(frames),
            "estimated_raw_tar_gb": [round(frames * raw_low / 1e9, 1), round(frames * raw_high / 1e9, 1)],
            "estimated_lerobot_gb": [round(frames * lr_low / 1e9, 1), round(frames * lr_high / 1e9, 1)],
        },
        "storage_model": model,
        "notes": recipe.get("notes", []),
        "import_commands": {
            "teacher_labels": teacher_import,
            "teacher_labels_shell": shell_join(teacher_import),
            "current_importer_applied_fallback": applied_import,
            "current_importer_applied_fallback_shell": shell_join(applied_import),
        },
        "importer_note": "Use the teacher-label command after rc.data.import_episodes supports --action-source. "
                         "The fallback imports applied actions, including injected DART noise, and is not the intended recovery label set.",
    }
    return plan


def write_plan(plan: dict[str, Any], root: str | Path) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    out = dict(plan)
    out["planned_utc"] = utc_now()
    path = root / "corpus_plan.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    return path


def expected_paths(batch: dict[str, Any], episodes_root: Path) -> list[Path]:
    return [episodes_root / task / f"{seed}.tar" for task in batch["tasks"] for seed in batch["seeds"]]


def existing_expected(batch: dict[str, Any], episodes_root: Path) -> tuple[int, int]:
    paths = expected_paths(batch, episodes_root)
    existing = sum(1 for path in paths if path.exists())
    return existing, len(paths)


def parse_teacher_log(log_path: Path) -> dict[tuple[str, int], dict[str, bool]]:
    """(task, seed) -> success/error flags from teacher_fastener's progress lines."""
    out: dict[tuple[str, int], dict[str, bool]] = {}
    if not log_path.exists():
        return out
    pattern = re.compile(r"^\[\d+/\d+\]\s+(\S+)\s+seed\s+(\d+):\s+(OK|FAIL)\b")
    for line in log_path.read_text(errors="replace").splitlines():
        match = pattern.match(line)
        if match:
            # teacher_fastener._job reports exceptions with an empty start_state plus an error message;
            # ordinary task failures still report the episode's nonempty start_state.
            error = bool(re.search(r"\bsteps\s+\{\}\s+\S", line))
            out[(match.group(1), int(match.group(2)))] = {"success": match.group(3) == "OK", "error": error}
    return out


def reported_expected(batch: dict[str, Any]) -> tuple[int, int, int, int]:
    """Expected episodes reported by the batch log: total, successes, failures, errors."""
    results = parse_teacher_log(Path(batch["log"]))
    expected = {(task, seed) for task in batch["tasks"] for seed in batch["seeds"]}
    relevant = {key: value for key, value in results.items() if key in expected}
    successes = sum(1 for value in relevant.values() if value["success"])
    errors = sum(1 for value in relevant.values() if value["error"])
    return len(relevant), successes, len(relevant) - successes, errors


def batch_fingerprint(batch: dict[str, Any]) -> dict[str, Any]:
    """Episode-affecting batch inputs used to decide whether an old log is valid for resume."""
    return {
        "tasks": list(batch["tasks"]),
        "seeds": list(batch["seeds"]),
        "episodes_per_task": batch["episodes_per_task"],
        "noise_std": batch["noise_std"],
        "noise_prob": batch["noise_prob"],
        "pack": batch["pack"],
    }


def batch_spec_path(batch: dict[str, Any]) -> Path:
    return Path(batch["log"]).with_suffix(".json")


def write_batch_fingerprint(batch: dict[str, Any]) -> None:
    path = batch_spec_path(batch)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(batch_fingerprint(batch), sort_keys=True) + "\n")


def batch_inputs_match(batch: dict[str, Any]) -> bool:
    path = batch_spec_path(batch)
    if not path.exists():
        return False
    try:
        return json.loads(path.read_text()) == batch_fingerprint(batch)
    except (OSError, json.JSONDecodeError):
        return False


def retire_failed_archives(batch: dict[str, Any], episodes_root: Path) -> list[Path]:
    """Move archives superseded by failed recording attempts out of the importable episodes tree."""
    results = parse_teacher_log(Path(batch["log"]))
    retired: list[Path] = []
    superseded_root = episodes_root.parent / "superseded" / batch["id"]
    for task in batch["tasks"]:
        for seed in batch["seeds"]:
            result = results.get((task, seed))
            if result is None or result["success"]:
                continue
            source = episodes_root / task / f"{seed}.tar"
            if not source.exists():
                continue
            target = superseded_root / task / f"{seed}.tar"
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
                target = superseded_root / task / f"{seed}.{stamp}.tar"
            source.rename(target)
            retired.append(source)
    return retired


def batch_lookup(plan: dict[str, Any]) -> dict[tuple[str, int], dict[str, Any]]:
    return {(task, seed): batch for batch in plan["batches"] for task in batch["tasks"] for seed in batch["seeds"]}


def read_tar_metadata(path: Path) -> dict[str, Any]:
    with tarfile.open(path) as tf:
        member = tf.extractfile("metadata.json")
        if member is None:
            raise ValueError("metadata.json missing")
        return json.loads(member.read())


def audit_episodes(plan: dict[str, Any]) -> dict[str, Any]:
    """Scan successful episode archives and report actual per-task/variant balance and storage."""
    episodes_root = Path(plan["episodes_root"])
    lookup = batch_lookup(plan)
    rows: list[dict[str, Any]] = []
    unmatched: list[str] = []
    errors: list[dict[str, str]] = []
    for path in sorted(episodes_root.glob("*/*.tar")):
        try:
            meta = read_tar_metadata(path)
        except Exception as exc:  # noqa: BLE001
            errors.append({"archive": str(path), "error": f"{type(exc).__name__}: {exc}"})
            continue
        key = (str(meta.get("task", path.parent.name)), int(meta.get("seed", path.stem)))
        batch = lookup.get(key)
        if batch is None:
            unmatched.append(str(path))
            continue
        rows.append({"archive": str(path), "task": key[0], "seed": key[1], "batch": batch["id"],
                     "group": batch["group"], "variant": batch["variant"], "steps": int(meta.get("steps", 0)),
                     "bytes": path.stat().st_size})

    def empty_counts() -> dict[str, Any]:
        return {"episodes": 0, "steps": 0, "bytes": 0}

    by_batch: dict[str, dict[str, Any]] = {b["id"]: empty_counts() for b in plan["batches"]}
    by_task: dict[str, dict[str, Any]] = {}
    for row in rows:
        for target in (by_batch[row["batch"]], by_task.setdefault(row["task"], empty_counts())):
            target["episodes"] += 1
            target["steps"] += row["steps"]
            target["bytes"] += row["bytes"]
        by_task[row["task"]].setdefault("variants", {})
        v = by_task[row["task"]]["variants"].setdefault(row["variant"], empty_counts())
        v["episodes"] += 1
        v["steps"] += row["steps"]
        v["bytes"] += row["bytes"]

    balance: dict[str, Any] = {}
    for batch in plan["batches"]:
        counts = {}
        for task in batch["tasks"]:
            task_row = by_task.get(task, {})
            variants = task_row.get("variants", {})
            counts[task] = int(variants.get(batch["variant"], {}).get("episodes", 0))
        values = list(counts.values())
        balance[batch["id"]] = {
            "target_per_task": batch["episodes_per_task"],
            "min_per_task": min(values) if values else 0,
            "max_per_task": max(values) if values else 0,
            "shortfalls": {task: batch["episodes_per_task"] - count for task, count in counts.items()
                           if count < batch["episodes_per_task"]},
        }
    total_bytes = sum(row["bytes"] for row in rows)
    return {
        "episodes": len(rows), "steps": sum(row["steps"] for row in rows),
        "bytes": total_bytes, "gb": round(total_bytes / 1e9, 3),
        "by_batch": by_batch, "by_task": by_task, "balance": balance,
        "unmatched": unmatched, "errors": errors,
    }


def write_audit(plan: dict[str, Any], root: str | Path) -> Path:
    audit = audit_episodes(plan)
    audit["audited_utc"] = utc_now()
    path = Path(root) / "corpus_audit.json"
    path.write_text(json.dumps(audit, indent=2) + "\n")
    return path


def select_batches(plan: dict[str, Any], only: str) -> list[dict[str, Any]]:
    batches = list(plan["batches"])
    if not only:
        return batches
    tokens = {part.strip() for part in only.split(",") if part.strip()}
    selected = [b for b in batches if b["id"] in tokens or b["group"] in tokens or b["variant"] in tokens]
    known = {b["id"] for b in batches} | {b["group"] for b in batches} | {b["variant"] for b in batches}
    unknown = sorted(tokens - known)
    if unknown:
        raise ValueError(f"unknown --only entries {unknown}; known: {sorted(known)}")
    return selected


def stream_command(cmd: list[str], log_path: Path, env: dict[str, str]) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                bufsize=1, env=env)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
        return proc.wait()


def resolve_root(args: argparse.Namespace, recipe_name: str) -> Path:
    if args.root:
        return Path(os.path.expandvars(os.path.expanduser(args.root))).resolve()
    store = os.environ.get("RC_STORE")
    if not store:
        raise SystemExit("--root is required when RC_STORE is not set (source tools/env.sh first)")
    return (Path(store) / "teacher" / recipe_name).resolve()


def engine_for_generate(args: argparse.Namespace) -> str:
    engine = args.engine or os.environ.get("RC_ENGINE")
    if not engine and os.environ.get("RC_STORE"):
        engine = str(Path(os.environ["RC_STORE"]) / "org" / "reality-check-contestants" / "engine")
    if not engine:
        raise SystemExit("set --engine or RC_ENGINE to the event pack's engine/ folder (recipe expects f864e36)")
    root = Path(os.path.expandvars(os.path.expanduser(engine))).resolve()
    if not (root / "rc_engine").is_dir():
        raise SystemExit(f"engine path does not contain rc_engine/: {root}")
    return str(root)


def print_plan_summary(plan: dict[str, Any]) -> None:
    totals = plan["totals"]
    print(f"{plan['name']}: {totals['episodes_attempted']} attempted episodes over {totals['tasks']} tasks")
    print(f"  groups: {totals['episodes_by_group']}; variants: {totals['episodes_by_variant']}")
    print(f"  estimated frames {totals['estimated_frames']:,}; raw tar {totals['estimated_raw_tar_gb'][0]}-"
          f"{totals['estimated_raw_tar_gb'][1]} GB; LeRobot {totals['estimated_lerobot_gb'][0]}-"
          f"{totals['estimated_lerobot_gb'][1]} GB")
    for batch in plan["batches"]:
        print(f"  {batch['id']}: {batch['episodes']} episodes "
              f"({batch['episodes_per_task']}/task), seeds {batch['seed_spec']}")
    print("import (intended teacher labels):")
    print(" ", plan["import_commands"]["teacher_labels_shell"])
    print("import (current importer fallback; applied actions, not preferred for DART):")
    print(" ", plan["import_commands"]["current_importer_applied_fallback_shell"])


def generate(args: argparse.Namespace) -> int:
    probe = load_recipe(args.config)
    root = resolve_root(args, probe["name"])
    plan = build_plan(args.config, root, workers=args.workers)
    plan_path = write_plan(plan, root)
    episodes_root = Path(plan["episodes_root"])
    episodes_root.mkdir(parents=True, exist_ok=True)
    selected = select_batches(plan, args.only)
    if args.dry_run:
        engine = args.engine or os.environ.get("RC_ENGINE", "<dry-run: engine not checked>")
    else:
        engine = engine_for_generate(args)
    env = dict(os.environ)
    env["RC_ENGINE"] = engine
    print(f"plan: {plan_path}")
    print(f"RC_ENGINE={engine} (recipe expects {plan['engine']})")
    print_plan_summary(plan)

    run_summary: dict[str, Any] = {
        "name": plan["name"], "engine_expected": plan["engine"], "engine_used": engine,
        "root": str(root), "started_utc": utc_now(), "workers": args.workers,
        "dry_run": bool(args.dry_run), "batches": [],
    }
    t0 = time.time()
    for batch in selected:
        before, expected = existing_expected(batch, episodes_root)
        reported_before, log_success_before, log_fail_before, log_errors_before = reported_expected(batch)
        entry: dict[str, Any] = {"id": batch["id"], "expected_episodes": expected,
                                 "archives_before": before, "reported_before": reported_before,
                                 "reported_successes_before": log_success_before,
                                 "reported_failures_before": log_fail_before,
                                 "reported_errors_before": log_errors_before,
                                 "command": batch["command"], "log": batch["log"]}
        inputs_match = batch_inputs_match(batch)
        entry["batch_inputs_match"] = inputs_match
        print(f"[corpus] {batch['id']}: {before}/{expected} archives present; "
              f"{reported_before}/{expected} reported in log", flush=True)
        if reported_before == expected and log_errors_before == 0 and inputs_match and not args.force:
            retired = [] if args.dry_run else retire_failed_archives(batch, episodes_root)
            after, _ = existing_expected(batch, episodes_root)
            entry.update(status="skipped_reported_complete", archives_after=after,
                         reported_after=reported_before, reported_failures_after=log_fail_before,
                         retired_archives=len(retired), missing_archives_after=expected - after, returncode=0)
        elif args.dry_run:
            print("[corpus] dry-run:", batch["command_shell"])
            entry.update(status="dry_run", archives_after=before, reported_after=reported_before,
                         reported_failures_after=log_fail_before, missing_archives_after=expected - before)
        else:
            start = time.time()
            batch_spec_path(batch).unlink(missing_ok=True)
            code = stream_command(batch["command"], Path(batch["log"]), env)
            reported_after, log_success_after, log_fail_after, log_errors_after = reported_expected(batch)
            retired = retire_failed_archives(batch, episodes_root)
            after, _ = existing_expected(batch, episodes_root)
            entry.update(status="reported_complete" if reported_after == expected and log_errors_after == 0 else "partial",
                         returncode=code, archives_after=after, reported_after=reported_after,
                         retired_archives=len(retired),
                         reported_successes_after=log_success_after, reported_failures_after=log_fail_after,
                         reported_errors_after=log_errors_after,
                         missing_archives_after=expected - after,
                         seconds=round(time.time() - start, 1))
            if code == 0 and reported_after == expected and log_errors_after == 0:
                write_batch_fingerprint(batch)
                entry["batch_inputs_match"] = True
            print(f"[corpus] {batch['id']}: {after}/{expected} archives, "
                  f"{reported_after}/{expected} reported, exit {code}", flush=True)
        run_summary["batches"].append(entry)
    run_summary["seconds"] = round(time.time() - t0, 1)
    run_summary["finished_utc"] = utc_now()
    archive_count = len(list(episodes_root.glob("*/*.tar")))
    run_summary["archive_count"] = archive_count
    incomplete = any(entry.get("status") == "partial" or entry.get("returncode") not in (None, 0)
                     for entry in run_summary["batches"])
    run_summary["complete"] = not incomplete
    out = root / "generation_summary.json"
    out.write_text(json.dumps(run_summary, indent=2) + "\n")
    audit_path = write_audit(plan, root)
    print(f"[corpus] wrote {out}; archives present: {archive_count}; audit: {audit_path}")
    return 1 if incomplete else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", default=str(DEFAULT_CONFIG), help="corpus recipe JSON")
        p.add_argument("--root", default="", help="output root (default $RC_STORE/teacher/<recipe name>)")
        p.add_argument("--workers", type=int, default=2, help="teacher workers per batch (use RC_MAX_WORKERS=3 for 3)")

    p = sub.add_parser("plan", help="write corpus_plan.json and print counts/storage/commands")
    common(p)
    p = sub.add_parser("generate", help="run the teacher record batches")
    common(p)
    p.add_argument("--engine", default="", help="event engine folder; default RC_ENGINE or the RC_STORE default")
    p.add_argument("--only", default="", help="comma-separated batch ids, groups or variants to run")
    p.add_argument("--dry-run", action="store_true", help="print batch commands without running them")
    p.add_argument("--force", action="store_true", help="rerun even complete batches")
    p = sub.add_parser("import-command", help="print LeRobot import commands")
    common(p)
    p = sub.add_parser("audit", help="scan episode tars and write corpus_audit.json")
    common(p)

    args = ap.parse_args(argv)
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")
    recipe = load_recipe(args.config)
    root = resolve_root(args, recipe["name"])
    plan = build_plan(args.config, root, workers=args.workers)
    if args.mode == "plan":
        path = write_plan(plan, root)
        print(f"plan: {path}")
        print_plan_summary(plan)
        return 0
    if args.mode == "import-command":
        print(plan["import_commands"]["teacher_labels_shell"])
        print("# fallback only if the importer lacks --action-source (imports applied actions):")
        print(plan["import_commands"]["current_importer_applied_fallback_shell"])
        return 0
    if args.mode == "audit":
        path = write_audit(plan, root)
        audit = json.loads(path.read_text())
        print(f"audit: {path}; episodes {audit['episodes']}, steps {audit['steps']}, storage {audit['gb']} GB")
        return 0
    return generate(args)


if __name__ == "__main__":
    raise SystemExit(main())
