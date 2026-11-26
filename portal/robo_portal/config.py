"""Runtime settings, read from the environment (see robo-portal.service)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Settings:
    db_path: Path
    files_dir: Path
    file_max_bytes: int = 25 * 1024 * 1024        # one uploaded artifact
    files_total_bytes: int = 2 * 1024 ** 3        # all uploads together
    doc_max_bytes: int = 2 * 1024 * 1024
    job_stale_s: int = 900                        # claimed/running job with no heartbeat for this long is re-queued
    job_max_attempts: int = 3
    session_days: int = 30
    login_max_failures: int = 8                   # per IP ...
    login_window_s: int = 15 * 60                 # ... per 15 minutes
    timezone: str = "Europe/London"
    pages_dir: Path = Path(__file__).resolve().parents[1] / "pages"   # self-contained HTML pages (not under /static)
    arch_plan_public: bool = False                # ARCH_PLAN_PUBLIC=1 serves /architecture-plan without login


def load_settings() -> Settings:
    base = Path(os.environ.get("ROBO_STATE_DIR", "/var/lib/robo-portal"))
    return Settings(
        db_path=Path(os.environ.get("ROBO_DB", str(base / "portal.db"))),
        files_dir=Path(os.environ.get("ROBO_FILES", str(base / "files"))),
        job_stale_s=int(os.environ.get("ROBO_JOB_STALE_S", "900")),
        pages_dir=Path(os.environ.get("ROBO_PAGES_DIR", str(Path(__file__).resolve().parents[1] / "pages"))),
        arch_plan_public=os.environ.get("ARCH_PLAN_PUBLIC", "0").strip().lower() in ("1", "true", "yes"),
    )
