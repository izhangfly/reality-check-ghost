"""tools/eval_timing.py (#120): guard scaling is eval-only, exact, and never double-scales; engine pin refuses."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PROBE = r"""
import os, sys
sys.path[:0] = [{root!r} + "/tools", {root!r} + "/submission/teacher"]
import eval_timing
g = eval_timing.apply(); eval_timing.apply()
import policy.teacher as pt, ghost.fastener_teacher as ft
c = ft.TeacherConfig(); c2 = ft.TeacherConfig(plan_hard_s=1.5)
print(pt.EP_LEAN_S, pt.EP_HOLD_S, c.plan_soft_s, c.plan_hard_s, c2.plan_hard_s, os.environ["RC_TEACHER_LEAN_S"])
"""


def _run(env_extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("RC_TEACHER_", "RC_TIME_SCALE"))}
    env.update(env_extra)
    out = subprocess.run([sys.executable, "-c", PROBE.format(root=str(ROOT))], env=env, capture_output=True,
                         text=True, check=True).stdout.strip().splitlines()[-1].split()
    return [float(x) for x in out]


def test_default_scale_5():
    lean, hold, soft, hard, hard_explicit, env_lean = _run({})
    assert (lean, hold, env_lean) == (175.0, 250.0, 175.0)
    assert abs(soft - 3.0) < 1e-9 and abs(hard - 10.0) < 1e-9
    assert hard_explicit == 1.5             # an explicit constructor argument is kept


def test_scale_1_is_package_defaults_and_env_never_double_scales():
    assert _run({"RC_TIME_SCALE": "1", "RC_TEACHER_LEAN_S": "999"})[:4] == [35.0, 50.0, 0.6, 2.0]
    assert _run({"RC_TIME_SCALE": "2", "RC_TEACHER_HOLD_S": "175"})[:2] == [70.0, 100.0]


def test_engine_pin(tmp_path):
    sys.path.insert(0, str(ROOT / "tools"))
    import eval_timing
    import pytest
    eng = tmp_path / "engine"
    eng.mkdir()
    old = os.environ.pop("RC_ENGINE", None)
    try:
        with pytest.raises(SystemExit):
            eval_timing.require_engine()
        (tmp_path / "PUBLISHED_FROM").write_text("f864e36aaaa\n")
        with pytest.raises(SystemExit):
            eval_timing.require_engine(str(eng))
        (tmp_path / "PUBLISHED_FROM").write_text("b19c5a62c68c830ffa174b880e1d592a42abd9bc\n")
        assert eval_timing.require_engine(str(eng)).startswith("b19c5a6")
    finally:
        if old is not None:
            os.environ["RC_ENGINE"] = old
