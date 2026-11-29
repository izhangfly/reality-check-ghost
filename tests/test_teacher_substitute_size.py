"""substitute_size_guard (#177): substitute() refuses a part of another kit whose size the instruction's size words
rule out. Unit tests on a bare Teacher (numpy only), the same on the vendored copy, and the engine repro: s6_11
(washers M12 / M16 / M20, 'the largest washer' to the tray) with one touch misread injected on the M20."""
from __future__ import annotations

import inspect
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rc.oracle.fastener_state import PartState
from rc.oracle.fastener_teacher import Teacher, TeacherConfig

ROOT = Path(__file__).resolve().parents[1]
WASHERS = {"p0": "washer_m20", "p1": "washer_m16", "p2": "washer_m12"}


def _teacher(instruction: str | None, parts: dict[str, str] | None = None, guard: bool = True, cls=Teacher,
             cfg_cls=TeacherConfig, via: str = "extra") -> Teacher:
    t = cls.__new__(cls)
    t.cfg = cfg_cls(substitute_size_guard=guard)
    t.step = 0
    t.trace = SimpleNamespace(events=[])
    t.touch_kit, t.placed, t.alias = {}, set(), {}
    ps = {n: PartState(n, k, np.zeros(3), np.eye(3)) for n, k in (parts or WASHERS).items()}
    t.s = SimpleNamespace(parts=ps, extra={})
    t.src = SimpleNamespace()
    if instruction is not None:
        if via == "extra":
            t.s.extra["instruction"] = instruction
        elif via == "source":                     # the camera source keeps the text it planned
            t.src = SimpleNamespace(_plan_instr=instruction)
        elif via == "truth":                      # the truth source: the engine episode
            t.src = SimpleNamespace(env=SimpleNamespace(episode=SimpleNamespace(instruction=instruction)))
        elif via == "hint_fn":                    # judge time: the estimator behind the source's hint function
            fn = eval("lambda event, part, step: None", {"_EST": SimpleNamespace(_plan_instr=instruction)})
            t.src = SimpleNamespace(src=SimpleNamespace(hint_fn=fn))      # behind a wrapper, as _PlausibleParts
    return t


# the failure: the M20 aimed at reads as an M16 by touch; flag off, the M16 decoy is the substitute
def test_flag_off_substitutes_the_decoy_as_before():
    t = _teacher("Put the largest washer in the tray.", guard=False)
    assert t.substitute("p0", "p0", "washer_m20", "washer_m16") == "p1"
    assert t.trace.events == []


@pytest.mark.parametrize("instruction", [
    "Put the largest washer in the tray.",
    "Move the largest of the three washers to the tray.",
    "Set the M20 washer down in the tray.",
    "Move the 20 mm washer to the tray.",
    "Carry the biggest washer over to the tray.",
])
def test_guard_refuses_smaller_washers(instruction):
    t = _teacher(instruction)
    assert t.substitute("p0", "p0", "washer_m20", "washer_m16") is None
    assert any("size words rule it out" in e for e in t.trace.events)


@pytest.mark.parametrize("via", ["extra", "source", "truth", "hint_fn"])
def test_guard_finds_the_instruction_in_every_source(via):
    t = _teacher("Put the largest washer in the tray.", via=via)
    assert t.substitute("p0", "p0", "washer_m20", "washer_m16") is None


def test_guard_allows_the_same_kit():
    t = _teacher("Put the largest washer in the tray.", {**WASHERS, "p3": "washer_m20"})
    assert t.substitute("p0", "p0", "washer_m20", "washer_m16") == "p3"


def test_guard_allows_sizes_the_words_allow():
    # 'smaller': never a bigger bolt, a smaller one is fine
    bolts = {"b0": "bolt_m24x70", "b1": "bolt_m16x50", "b2": "bolt_m30x100"}
    t = _teacher("Put the smaller bolt in the tray.", bolts)
    assert t.substitute("b0", "b0", "bolt_m24x70", "bolt_m30x100") == "b1"
    # 'largest': a bigger washer than the one aimed at is allowed, a smaller one is not
    t = _teacher("Put the largest washer in the tray.", {"p0": "washer_m16", "p1": "washer_m12", "p2": "washer_m20"})
    assert t.substitute("p0", "p0", "washer_m16", "washer_m12") == "p2"
    # a named size: only that size, whatever the aimed-at part was labelled
    t = _teacher("Set the M20 washer down in the tray.", {"p0": "washer_m16", "p1": "washer_m12", "p2": "washer_m20"})
    assert t.substitute("p0", "p0", "washer_m16", "washer_m12") == "p2"


def test_guard_is_idle_without_size_words():
    for instruction in ("Move the washer closest to the robot to the tray.", "Put the washer in the tray.", None):
        t = _teacher(instruction)
        assert t.substitute("p0", "p0", "washer_m20", "washer_m16") == "p1", instruction
    assert any("no instruction available" in e for e in t.trace.events)      # the last one: said once in the trace


def test_guard_ignores_other_shapes_and_decoy_tails():
    t = _teacher("Put the largest nut in the tray and the washer over the hole.")
    assert t.substitute("p0", "p0", "washer_m20", "washer_m16") == "p1"       # 'largest' belongs to the nut
    t = _teacher("Put the largest washer in the tray, leave the M12 washer where it is.")
    assert t.substitute("p0", "p0", "washer_m20", "washer_m16") is None


def test_guard_same_kit_only_when_the_words_are_ambiguous():
    # two washer goals with different size words: which words are this goal's is not known, so the same kit only
    t = _teacher("Put the largest washer in the tray, then the smallest washer over the hole.",
                 {**WASHERS, "p3": "washer_m20"})
    assert t.substitute("p0", "p0", "washer_m20", "washer_m16") == "p3"
    t = _teacher("Put the largest washer in the tray, then the smallest washer over the hole.")
    assert t.substitute("p0", "p0", "washer_m20", "washer_m16") is None


def test_flag_defaults_off_and_off_is_the_old_code_path():
    assert TeacherConfig().substitute_size_guard is False
    src = inspect.getsource(Teacher.substitute)
    assert src.count("substitute_size_guard") == 1          # one gate; nothing else in substitute() changed
    rng = np.random.default_rng(0)
    kits = ["washer_m12", "washer_m16", "washer_m20", "washer_m33", "nut_m24", "nut_m30", "bolt_m16x50"]

    def old(t, goal_part, wrong, want, measured):            # substitute() as of build-sub13 (aefae99)
        from rc.oracle.fastener_state import KIT
        shape = KIT[want].shape
        cands = []
        for n, p in t.s.parts.items():
            if n == wrong or p.shape != shape or n == goal_part and n == wrong:
                continue
            tk = t.touch_kit.get(n)
            if tk is not None and tk != want:
                continue
            if n in t.placed:
                continue
            rank = 0 if p.kit_id == measured else (1 if p.kit_id == want else 2)
            size = abs(KIT[p.kit_id].width - KIT[want].width)
            cands.append((rank, size, n))
        return min(cands)[2] if cands else None

    for _ in range(300):
        parts = {f"p{i}": str(k) for i, k in enumerate(rng.choice(kits, size=int(rng.integers(2, 6))))}
        t = _teacher("Put the largest washer in the tray.", parts, guard=False)
        wrong = str(rng.choice(list(parts)))
        want = parts[wrong]
        measured = str(rng.choice([k for k in kits if k.split("_")[0] == want.split("_")[0]]))
        if rng.random() < 0.3:
            t.placed.add(str(rng.choice(list(parts))))
        assert t.substitute(wrong, wrong, want, measured) == old(t, wrong, wrong, want, measured)
        assert t.trace.events == []


def test_vendored_copy_has_the_guard():
    sys.path.insert(0, str(ROOT / "submission" / "teacher"))
    ft = pytest.importorskip("ghost.fastener_teacher")
    assert ft.TeacherConfig().substitute_size_guard is False
    t = _teacher("Put the largest washer in the tray.", cls=ft.Teacher, cfg_cls=ft.TeacherConfig)
    assert t.substitute("p0", "p0", "washer_m20", "washer_m16") is None      # read with the vendored ghost.planner
    t = _teacher("Put the largest washer in the tray.", guard=False, cls=ft.Teacher, cfg_cls=ft.TeacherConfig)
    assert t.substitute("p0", "p0", "washer_m20", "washer_m16") == "p1"


# ---------------------------------------------------------------- engine repro (needs RC_ENGINE and the b4 pack)
PACK = os.environ.get("RC_B4_PACK", str(ROOT / "configs" / "sweep" / "b4_standins"))
TASK, SEED = "s6_11_tray_washer_m20", 9710421


def _run_repro(guard: bool, misread: str = "washer_m33") -> dict:
    """The vendored judge-time teacher on truth state, s6_11 seed 9710421 (public profile). The first touch check
    of the M20 is made to read `misread` (the audit row's re-grasp stalled and the M20 was given up; that stall is
    wall-clock dependent and does not happen here, the seed alone succeeds); nothing else is changed. 'washer_m33',
    a size not on the table, takes substitute()'s nearest-in-size branch (the M16 as itself); 'washer_m16' takes
    its swapped-labels branch (the M16 relabelled M20, which truth-state grasps then miss)."""
    if not (Path(PACK) / f"{TASK}.json").is_file():
        pytest.skip(f"b4 pack not found at {PACK} (git checkout origin/random-sweep-sub95 -- configs/sweep/b4_standins"
                    f", or set RC_B4_PACK)")
    for p in (str(ROOT), str(ROOT / "tools"), str(ROOT / "submission" / "teacher")):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        import eval_teacher_submission as ets
        from rc.sim.tabletop_env import TabletopCell
        from tools.fastener_pack import register_pack
        register_pack(PACK)
        cell = TabletopCell(render=False)
        cell.reset(TASK, SEED)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"engine not available: {exc}")
    import ghost.fastener_teacher as ft

    class _Truth(ets._TruthPerception):          # truth state plus the instruction, as the camera source has it
        def estimate(self, obs, prev_state=None):
            s = super().estimate(obs, prev_state)
            s.extra["instruction"] = str(obs.get("instruction") or "")
            return s

    orig_tm, orig_init, orig_tp = ft.Teacher.touch_mismatch, ft.TeacherConfig.__init__, ets._TruthPerception
    injected, teachers = [], []

    def touch_mismatch(self, name, want):
        out = orig_tm(self, name, want)
        if not injected and self.s.parts[name].kit_id == "washer_m20" and want == "washer_m20":
            injected.append(self.step)
            teachers.append(self)
            return misread
        return out

    def init(self, *a, **k):
        orig_init(self, *a, **k)
        self.substitute_size_guard = guard

    ft.Teacher.touch_mismatch, ft.TeacherConfig.__init__, ets._TruthPerception = touch_mismatch, init, _Truth
    try:
        ets._W.update(cell=cell, state="truth", limits="official", phase_errors=False, profile="public")
        row = ets.run_one((TASK, SEED, True))
    finally:
        ft.Teacher.touch_mismatch, ft.TeacherConfig.__init__, ets._TruthPerception = orig_tm, orig_init, orig_tp
    ev = cell.env.evaluate()
    row["violations"] = list(ev.violations)
    row["injected_at"] = injected
    row["trace"] = list(teachers[0].trace.events) if teachers else []
    print(f"\n[repro misread={misread} guard={'on' if guard else 'off'}] instr={cell.env.episode.instruction!r} injected_at={injected} "
          f"success={row.get('success')} points={row.get('points')} steps={row.get('steps')} "
          f"violations={row['violations']} error={row.get('error', '')}")
    return row


def test_repro_flag_off_places_the_decoy():
    row = _run_repro(False)
    assert row["injected_at"], "the M20 was never grasped: no touch check to misread"
    assert any("trying washer_m16 as the washer_m20" in e for e in row["trace"]), row["trace"][:12]
    assert any("decoy washer_m16" in v for v in row["violations"]), row
    assert not row["success"] and row["points"] == 0.0


def test_repro_flag_on_never_places_the_decoy():
    row = _run_repro(True)
    assert row["injected_at"]
    assert not any("trying washer_m16" in e for e in row["trace"]), row["trace"][:12]
    assert not any("decoy" in v for v in row["violations"]), row
    assert row["success"], row


def test_repro_swapped_labels_branch():
    """The touch reads the M16's own size: flag off the teacher chases the M16 for the rest of the rep (0 points),
    flag on it never tries it."""
    off = _run_repro(False, "washer_m16")
    assert any("trying washer_m16 as the washer_m20" in e for e in off["trace"]) and not off["success"]
    on = _run_repro(True, "washer_m16")
    assert not any("trying washer_m16" in e for e in on["trace"]) and on["success"]
