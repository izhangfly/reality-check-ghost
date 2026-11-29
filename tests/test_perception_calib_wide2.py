"""RC_CALIB_WIDE2 (issue #230): default off, and both shipped copies of the classical vision module stay identical."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _vision():
    p = str(ROOT / "submission" / "teacher" / "ghost" / "perception")
    if p not in sys.path:
        sys.path.insert(0, p)
    return importlib.import_module("vlm_local.classical.vision")


def test_wide2_default_off(monkeypatch):
    V = _vision()
    monkeypatch.delenv("RC_CALIB_WIDE2", raising=False)
    assert V._calib_wide2() is False   # sub19n build: WIDE2 off
    monkeypatch.setenv("RC_CALIB_WIDE2", "1")
    assert V._calib_wide2() is True


def test_vendored_copies_identical():
    a = ROOT / "submission" / "teacher" / "ghost" / "perception" / "vlm_local" / "classical" / "vision.py"
    b = ROOT / "submission" / "fastener_v3" / "vlm_local" / "classical" / "vision.py"
    assert a.read_text() == b.read_text()
