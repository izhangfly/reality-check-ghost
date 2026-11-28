# GHOST teacher-line submission (judge-time package)

Entry point `policy.teacher:TeacherPolicy` (`manifest.json`, contract v0). This folder is copied to its own public
repo by `tools/build_teacher_submission.py`; nothing here may import `rc.*`, the engine or MuJoCo.

| Path | What |
|---|---|
| `policy/teacher.py` | `Policy` wrapper: memoised per (episode_id, step), resets per episode, perception -> state -> controller -> clamped joint deltas; holds (gripper open) if the controller is missing or raises |
| `ghost/kin.py` | Exact NumPy UR12e + 2F-140 FK and Jacobian (vendored from fastener_v2, Apache-2.0); `BASE_WORLD` for the real cell |
| `ghost/arm.py` | `NumpyArm`: same `fk / jac / step_toward / solve` as `rc/oracle/fastener_arm.Arm`, approximate `collisions` (sphere sets vs table and fixture boxes) |
| `ghost/runtime_view.py` | `RuntimeView`: the proprio half of the teacher's `EngineView` (tracked command, site pose, gripper tables, holding check) |
| `ghost/calib.json` | Engine-measured gripper and collision tables (`tools/calib_teacher_runtime.py`; re-run on a new engine) |
| `ghost/perception/` | Perception slot: stub now; Ian's vendored `estimate(obs, prev_state) -> FastenerState` |
| `ghost/controller.py` etc. | Teacher skills, vendored from `rc/oracle/` by the build tool once they read `FastenerState` |
| `rc_sdk/`, `scripts/`, `examples/` | Starter SDK and self-test, unchanged from the contestant pack |

Check: `python scripts/selftest.py --weights $RC_WEIGHTS_DIR` must end with ALL PASS; `pytest tests/test_teacher_submission.py`
compares the NumPy arm with the engine.
