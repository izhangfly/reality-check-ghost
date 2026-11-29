"""RC_WRIST_BIAS selects the wrist re-look bias table (off default since sub14, legacy, refit, refit + JSON override)."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("path", ["rc/perception/fastener_source.py", "submission/teacher/ghost/perception/__init__.py"])
def test_wrist_bias_modes(path, monkeypatch):
    spec = importlib.util.spec_from_file_location(f"_wb_{abs(hash(path))}", ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    monkeypatch.delenv("RC_WRIST_BIAS", raising=False)
    assert mod.wrist_bias_table() is mod.WRIST_BIAS_REFIT_M   # sub14r: default refit
    monkeypatch.setenv("RC_WRIST_BIAS", "legacy")
    assert mod.wrist_bias_table() is mod.WRIST_BIAS_M
    monkeypatch.setenv("RC_WRIST_BIAS", "off")
    assert mod.wrist_bias_table() == {}
    monkeypatch.setenv("RC_WRIST_BIAS", "refit")
    assert mod.wrist_bias_table() is mod.WRIST_BIAS_REFIT_M
    monkeypatch.setenv("RC_WRIST_BIAS_JSON", '{"washer": [0.001, -0.002]}')
    assert mod.wrist_bias_table() == {"washer": (0.001, -0.002)}
    monkeypatch.setenv("RC_WRIST_BIAS_JSON", "not json")
    assert mod.wrist_bias_table() is mod.WRIST_BIAS_REFIT_M


@pytest.mark.parametrize("path", ["rc/perception/fastener_source.py", "submission/teacher/ghost/perception/__init__.py"])
def test_lying_along_flags(path, monkeypatch):
    spec = importlib.util.spec_from_file_location(f"_wb2_{abs(hash(path))}", ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    for name in ("RC_LYING_ALONG_BIAS", "RC_STEP0_LYING_ALONG"):
        monkeypatch.delenv(name, raising=False)
        assert not mod._flag_off(name)                 # default legacy: the det_real_v3 corrections stay on
        monkeypatch.setenv(name, "legacy")
        assert not mod._flag_off(name)
        monkeypatch.setenv(name, "off")
        assert mod._flag_off(name)


@pytest.mark.parametrize("path", ["rc/perception/fastener_source.py", "submission/teacher/ghost/perception/__init__.py"])
def test_refit_table_per_kit(path):
    src = (ROOT / path).read_text()
    assert "tbl.get(cur.kit_id, tbl.get(cur.shape))" in src          # kit id first, then shape
    assert 'keep != "m30" or cur.kit_id == "bolt_m30x100"' in src
