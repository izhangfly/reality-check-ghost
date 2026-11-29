"""hc-seat-aim flags are all off by default (the sub13 behaviour), in the repo teacher and the vendored copy."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OFF = {"align_settle_washer": False, "align_settle_pocket": False}


@pytest.mark.parametrize("mod", ["rc.oracle.fastener_teacher", "ghost.fastener_teacher"])
def test_seat_aim_flags_default_off(mod):
    sys.path.insert(0, str(ROOT / "submission" / "teacher"))
    try:
        cfg = importlib.import_module(mod).TeacherConfig()
    finally:
        sys.path.pop(0)
    for k, v in OFF.items():
        assert getattr(cfg, k) == v
