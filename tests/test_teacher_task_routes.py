"""Task routes: per-task_id TeacherConfig overrides from a JSON table. No table = None (the default config path);
`default` then the task's entry; unknown names and wrong-kind values are dropped, never raised."""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ghost_task_routes", ROOT / "submission/teacher/policy/task_routes.py")
tr = importlib.util.module_from_spec(spec)
sys.modules["ghost_task_routes"] = tr
spec.loader.exec_module(tr)

from rc.oracle.fastener_teacher import TeacherConfig  # noqa: E402

TABLE = {"default": {"release_wait": 3},
         "routes": {"bolt_to_tray": {"carry_blend": True, "release_wait": 1},
                    "2": {"press_depth": 2, "no_such_setting": 1, "approach_blend": "yes", "release_wait": 2.5}}}


def test_no_table_is_none(monkeypatch, tmp_path):
    monkeypatch.delenv("RC_TASK_ROUTES", raising=False)
    monkeypatch.setattr(tr, "__file__", str(tmp_path / "task_routes.py"))    # the repo now ships a table
    assert tr.load(tmp_path, force=True) == {}
    assert tr.cfg_for("bolt_to_tray", TeacherConfig) is None
    assert tr.cfg_for(None, TeacherConfig, {}) is None


def test_default_then_task_entry():
    base = TeacherConfig()
    other = tr.cfg_for("bolt_and_nut_to_fixture", TeacherConfig, TABLE)
    assert other.release_wait == 3 and other.carry_blend == base.carry_blend
    tray = tr.cfg_for("bolt_to_tray", TeacherConfig, TABLE)
    assert tray.carry_blend is True and tray.release_wait == 1
    import dataclasses
    assert dataclasses.replace(tray, carry_blend=base.carry_blend, release_wait=base.release_wait) == base


def test_bad_entries_dropped(capsys):
    base = TeacherConfig()
    c = tr.cfg_for(2, TeacherConfig, TABLE)                 # an int id matches the "2" key
    assert c.press_depth == 2.0 and isinstance(c.press_depth, float)
    assert c.approach_blend == base.approach_blend          # "yes" is not a bool
    assert c.release_wait == 3                              # 2.5 is not an int: the default entry's 3 stays
    out = capsys.readouterr().out
    assert "no_such_setting" in out and "approach_blend" in out
    assert tr.cfg_for("x", TeacherConfig, {"routes": {"x": {"no_such_setting": 1}}}) is None


def test_sources(monkeypatch, tmp_path):
    (tmp_path / "task_routes.json").write_text(json.dumps({"routes": {"1": {"release_wait": 5}}}))
    monkeypatch.delenv("RC_TASK_ROUTES", raising=False)
    assert tr.cfg_for("1", TeacherConfig, tr.load(tmp_path, force=True)).release_wait == 5
    monkeypatch.setenv("RC_TASK_ROUTES", '{"routes": {"1": {"release_wait": 7}}}')
    assert tr.cfg_for("1", TeacherConfig, tr.load(tmp_path, force=True)).release_wait == 7
    monkeypatch.setenv("RC_TASK_ROUTES", "{broken")
    assert tr.cfg_for("1", TeacherConfig, tr.load(tmp_path, force=True)).release_wait == 5   # falls through
    monkeypatch.delenv("RC_TASK_ROUTES")
    tr.load(None, force=True)


def test_unknown_id_is_identical_and_known_id_applies():
    table = {"routes": {"bolt_to_tray": {"release_wait": 4}}}
    for tid in ("3", "hidden", "", None, "bolt_and_nut_to_fixture"):
        assert tr.cfg_for(tid, TeacherConfig, table) is None      # None = the controller's own TeacherConfig()
    got = tr.cfg_for("bolt_to_tray", TeacherConfig, table)
    assert got.release_wait == 4 and got != TeacherConfig()
    import dataclasses
    assert dataclasses.replace(got, release_wait=TeacherConfig().release_wait) == TeacherConfig()


HOME = [-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307]


def test_start_looks_real():
    assert tr.start_looks_real(HOME, HOME, {}) is False                         # exactly home: the simulator
    assert tr.start_looks_real([h + 1e-7 for h in HOME], HOME, {}) is False
    assert tr.start_looks_real([h + 2e-4 for h in HOME], HOME, {}) is True      # encoder-sized offset: real
    assert tr.start_looks_real([h + 0.3 for h in HOME], HOME, {}) is None       # not at home: cannot tell
    assert tr.start_looks_real(None, HOME, {}) is None
    assert tr.start_looks_real(HOME[:3], HOME, {}) is None
    assert tr.start_looks_real([h + 2e-4 for h in HOME], HOME, {"real_exact": 1e-3}) is False


def test_real_layer_on_top_only_when_real():
    table = {"routes": {"bolt_to_tray": {"release_wait": 4}}, "real": {"release_wait": 6, "carry_blend": False}}
    assert tr.cfg_for("bolt_to_tray", TeacherConfig, table).release_wait == 4
    assert tr.cfg_for("bolt_to_tray", TeacherConfig, table, real=True).release_wait == 6
    assert tr.cfg_for("3", TeacherConfig, table) is None
    assert tr.cfg_for("3", TeacherConfig, table, real=True).release_wait == 6


def test_env_section_set_and_put_back():
    table = {"env": {"default": {"RC_A": 1}, "2": {"RC_B": True, "RC_A": "x", "PATH": "/bad", "RC_WEIGHTS_DIR": "/bad",
                                                   "RC_C": {"no": 1}}}}
    env = {"RC_A": "orig", "PATH": "/usr/bin"}
    assert tr.apply_env("2", table, env) == {"RC_A": "x", "RC_B": "1"}
    assert env == {"RC_A": "x", "RC_B": "1", "PATH": "/usr/bin"}
    assert tr.apply_env("bolt_to_tray", table, env) == {"RC_A": "1"}       # the last episode's values are put back first
    assert env == {"RC_A": "1", "PATH": "/usr/bin"}
    assert tr.apply_env("bolt_to_tray", {}, env) == {}
    assert env == {"RC_A": "orig", "PATH": "/usr/bin"}                      # no table: exactly as it started


def test_shipped_table_only_touches_its_ids(monkeypatch, tmp_path):
    monkeypatch.delenv("RC_TASK_ROUTES", raising=False)
    tab = tr.load(tmp_path, force=True)
    assert set(tab.get("routes", {})) <= {"1", "2", "3", "4"} and not tab.get("default")
    base = TeacherConfig()
    for tid in ("bolt_to_tray", "bolt_and_nut_to_fixture", "2", "3", "9", None):
        assert tr.cfg_for(tid, TeacherConfig, tab) is None
    for tid in ("1", "4"):
        cfg = tr.cfg_for(tid, TeacherConfig, tab)
        diff = {f for f in vars(base) if getattr(cfg, f) != getattr(base, f)}
        assert diff == {"speed_w3", "fast_contact", "speed_probe_v", "wob_tip_look"}
    tr.load(tmp_path / "none", force=True)
