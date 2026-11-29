"""Keep physical goal identity visible when nearest-kit pose error is small."""
import numpy as np
from types import SimpleNamespace

from tools.eval_teacher_submission import _phase_error, phase_error_table
from ghost.fastener_state import GoalState, PartState


def measure(physical_targets, tracked="p1", alias=None, kit="washer_m33", base=(0., 0., 0.)):
    rotation = np.eye(3)
    part = PartState(tracked, kit, np.array([0.004, 0.0, 0.002]) - base, rotation, pose_class="flat")
    state = SimpleNamespace(parts={tracked: part}, goals=[GoalState("p1", "tray")])
    pos = {"decoy": [0.0, 0.0, 0.002], "target": [0.305, 0.0, 0.002]}
    env = SimpleNamespace(
        part_body=pos, model=SimpleNamespace(body=lambda _: SimpleNamespace(id=0)),
        data=SimpleNamespace(xpos=np.array([base])),
        _parts={k: SimpleNamespace(part=SimpleNamespace(part_id=v)) for k, v in
                [("decoy", "washer_m33"), ("target", "washer_m20")]},
        part_pose=lambda name: (pos[name], rotation),
        task=SimpleNamespace(goals=[SimpleNamespace(part=name) for name in physical_targets]),
    )
    teacher = SimpleNamespace(s=state, alias=alias or {}, pose=lambda name: (part.pos, part.R))
    return _phase_error(SimpleNamespace(env=env), teacher, f"descend:{tracked}", 8)


def test_wrong_washer_attribution_is_visible_in_phase_summary():
    record = measure(["target"])
    assert record["xy_mm"] == record["nearest_same_kit_xy_mm"] == 4.0
    assert record["nearest_same_kit_part"] == "decoy"
    assert record["intended_part"] == "target"
    assert record["intended_xy_mm"] == 301.0
    summary = phase_error_table([{"phase_errors": [record, measure(["target", "decoy"])]}])
    desc = summary["washer_m33/flat/descend"]
    assert desc["intended_xy_mm"] == "301.0/301.0" and desc["intended_n"] == 1 and desc["n"] == 2


def test_ambiguous_unrelated_and_aliased_tracks():
    assert "intended_xy_mm" not in measure(["target", "decoy"])
    assert "intended_xy_mm" not in measure(["target"], tracked="p2")
    assert measure(["target"], tracked="p2", alias={"p1": "p2"})["intended_part"] == "target"
    no_kit = measure(["target"], kit="washer_m12")
    assert no_kit["wrong_kit"] and no_kit["intended_xy_mm"] == 301.0


def test_translated_robot_base_is_converted_before_comparing_with_world_truth():
    reference = measure(["target"])
    shifted = measure(["target"], base=(0.1, -0.03, 0.187))
    for field in ("nearest_same_kit_part", "xy_mm", "z_mm", "intended_xy_mm"):
        assert shifted[field] == reference[field]
