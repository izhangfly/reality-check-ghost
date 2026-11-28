"""sub9-build: RC_STATEHEAD defaults on; a missing or corrupt statehead.ts must leave the classical path in charge."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission" / "fastener_v3"))
from vlm_local.classical import detector as D  # noqa: E402
from vlm_local.classical import statehead as SH  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("RC_STATEHEAD", raising=False)
    monkeypatch.delenv("RC_STATEHEAD_PATH", raising=False)
    SH._HEAD.clear()
    yield
    SH._HEAD.clear()


def _out():
    d = D.Detection2D("left", 1, "nut_m20", "nut", 0.9, (300.0, 150.0, 340.0, 190.0), np.zeros((6, 2)), np.zeros(6))
    return {"left": [d]}, {"left": np.full((360, 640, 3), 90, np.uint8)}


def test_default_on():
    assert SH.enabled() and D._sh_on()


def test_missing_file_falls_back(tmp_path):
    assert SH.get(tmp_path) is None
    out, imgs = _out()
    D._statehead_annotate(out, imgs, ["nut_m20"])
    assert getattr(out["left"][0], "sh", None) is None


def test_corrupt_file_falls_back(tmp_path, monkeypatch):
    p = tmp_path / "perception"
    p.mkdir()
    (p / "statehead.ts").write_bytes(b"not a torchscript archive")
    (p / "statehead.json").write_text("{corrupt")
    monkeypatch.setenv("RC_WEIGHTS_DIR", str(tmp_path))
    assert SH.get() is None
    out, imgs = _out()
    D._statehead_annotate(out, imgs, ["nut_m20"])
    assert getattr(out["left"][0], "sh", None) is None


def test_off_switch(monkeypatch):
    monkeypatch.setenv("RC_STATEHEAD", "0")
    assert not SH.enabled() and not D._sh_on()
