"""Mount a folder of extra fastener task JSONs (e.g. the stand-in hidden pack `configs/fastener_tasks/`) into the
in-process engine, so `TabletopCell().reset("<task_id>", seed)` works for them exactly as for the public tasks.

    from tools.fastener_pack import register_pack
    ids = register_pack("configs/fastener_tasks")      # validates with the engine's own TableTask.from_pack

Each file is one task object or a pack document {"pack": ..., "tasks": [...]}, the same layout the engine's
`packs.load_packs` reads. Registration adds the tasks to `rc_engine.tasks.tabletop.TASKS` (the table
`TabletopEnv(task_id)` looks names up in); it never touches the public tasks. Needs RC_ENGINE.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACK = ROOT / "configs" / "fastener_tasks"
SCENE_PROFILES = {"public": "public", "wide": "eval", "eval": "eval"}


def normalize_scene_profile(profile: str) -> str:
    """Return the engine preset for a named evaluator scene profile."""
    if not isinstance(profile, str) or profile not in SCENE_PROFILES:
        raise ValueError(f"unknown scene profile {profile!r}; expected public, wide, or eval")
    return SCENE_PROFILES[profile]


def _engine():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from rc.sim.tabletop_env import _import_engine
    _import_engine()
    from rc_engine.tasks import tabletop
    return tabletop


def load_pack(directory: str | Path = DEFAULT_PACK) -> dict:
    """task_id -> validated TableTask for every task in the folder (raises ValueError naming the bad file)."""
    tabletop = _engine()
    root = Path(directory)
    out = {}
    for path in sorted(root.glob("*.json")):
        doc = json.loads(path.read_text())
        entries = [doc] if isinstance(doc, dict) and "task_id" in doc else doc["tasks"]
        for entry in entries:
            try:
                task = tabletop.TableTask.from_pack(entry, path.parent)
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path.name}: {exc}") from exc
            if task.task_id in out or task.task_id in tabletop.PUBLIC_IDS:
                raise ValueError(f"{path.name}: duplicate task id {task.task_id!r}")
            out[task.task_id] = task
    return out


def register_pack(directory: str | Path = DEFAULT_PACK) -> list[str]:
    tabletop = _engine()
    tasks = load_pack(directory)
    tabletop.TASKS.update(tasks)
    return sorted(tasks)


def pack_ids(directory: str | Path = DEFAULT_PACK) -> list[str]:
    """Task ids in the folder without importing the engine."""
    ids = []
    for path in sorted(Path(directory).glob("*.json")):
        doc = json.loads(path.read_text())
        ids += [doc["task_id"]] if "task_id" in doc else [t["task_id"] for t in doc["tasks"]]
    return ids


if __name__ == "__main__":
    for tid, t in load_pack(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PACK).items():
        print(f"{tid:28s} goals {[(g.part, g.seat or ('on ' + g.on)) for g in t.goals]} ordered={t.ordered} "
              f"decoys={[d.part for d in t.decoys]} | {t.instruction}")
