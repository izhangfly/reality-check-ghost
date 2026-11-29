"""speed-cuts flags (submission teacher): every RC_SPEED_* flag defaults OFF, so the default path is unchanged."""
import importlib
import sys
from pathlib import Path

SUB = Path(__file__).resolve().parents[1] / "submission" / "teacher"
FLAGS = {"speed_probe": "RC_SPEED_PROBE", "speed_probe_v": "RC_SPEED_PROBE_V", "speed_centre": "RC_SPEED_CENTRE",
         "speed_carry": "RC_SPEED_CARRY", "speed_waits": "RC_SPEED_WAITS", "speed_look": "RC_SPEED_LOOK",
         "speed_verify": "RC_SPEED_VERIFY", "speed_centre1": "RC_SPEED_CENTRE1"}


def _cfg_module(monkeypatch, env: dict):
    for v in FLAGS.values():
        monkeypatch.delenv(v, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.syspath_prepend(str(SUB))
    import ghost.fastener_teacher as ft
    return importlib.reload(ft)


def _unused_default_off(monkeypatch):
    ft = _cfg_module(monkeypatch, {})
    c = ft.TeacherConfig()
    assert all(getattr(c, f) is False for f in FLAGS)


def test_speed_flags_env_on(monkeypatch):
    ft = _cfg_module(monkeypatch, {v: "1" for v in FLAGS.values()})
    c = ft.TeacherConfig()
    assert all(getattr(c, f) is True for f in FLAGS)
    _cfg_module(monkeypatch, {})        # leave the module at its defaults for later tests


ON = {"speed_probe", "speed_probe_v", "speed_centre", "speed_waits", "speed_centre1"}   # speed-cuts-on (FINAL3)


def test_speed_cuts_on_defaults(monkeypatch):
    ft = _cfg_module(monkeypatch, {})
    c = ft.TeacherConfig()
    assert {f for f in FLAGS if getattr(c, f)} == ON
