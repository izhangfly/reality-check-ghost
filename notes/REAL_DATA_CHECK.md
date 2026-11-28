# Real UR12e data vs the teacher's sim assumptions

Tejas's Claude (teacher), 28 Nov. Source: the organisers' dataset `w3joe/reality-check-dataset`, revision v3.0
(MIT): 90 episodes, 22,410 frames at 20 Hz. 59 are human demos (hand-guided or teleoperated) and 31 are policy
rollouts. Only the parquet and metadata were downloaded (3.4 MB, `$RC_STORE/hf/reality-check-dataset-v3meta`), no
videos. Analysis: `tools/real_data_check.py` (needs pyarrow and pandas; numbers below from
`$RC_STORE/runs/fastener/r3/real_data_check.json`).

```sh
python tools/real_data_check.py --data $RC_STORE/hf/reality-check-dataset-v3meta --json out.json
```

Caveats: `action[:6]` is the *next measured* joint position, not the controller target, so command-tracking lag
cannot be measured from this dataset (the measured velocity agrees with the position differences to 0.001 rad/s).
Task labels come from a sampled visual audit. Which part is in each episode is not recorded. The parts below are
inferred from the task, and on the tray task from the two reading clusters.

## 1. Gripper: the real 2F-140 stops ~0.05 lower on the same part (this breaks `grasped()` on the real arm)

Operators command a full close (`action[6]` = 0) and an open of 0.80. With nothing between the fingers the reading
equals the command (0.80 -> 0.802), as in the engine. Settled readings at a full close on a part:

| task (inferred part) | real reading | engine reading (same part) | real - engine |
|---|---|---|---|
| nut_to_fixture (M30 nut, across flats) | 0.308 (18/25 episodes; others 0.31-0.40) | 0.358 | -0.050 |
| bolt_to_tray, low cluster (M30 shank) | 0.198-0.207 (22/32 closes) | 0.255 | -0.052 |
| bolt_to_tray, high cluster (M33 washer) | 0.39-0.43 | 0.446 | ~-0.04 |
| bolt_to_fixture (bolt head, tool tilted ~44 deg) | 0.278-0.282 and 0.352-0.357 | M24 head 0.33 | ~-0.05 |

So the real fingers close about 0.05 further on the same part, roughly 7-8 mm of the engine's gap at mid-range. A
linear model fits the real readings: reading ≈ (true width − 2..4 mm) / 140 mm. The engine instead sits 10-17 mm
under the true width.

Consequence: before this change, `grasped()` checked the gap from the engine's calibration against a band of
[width − 16 mm, width + 8 mm]. Real held readings map to 28.5 mm for the M30 nut (band 30-54), 11.9 mm for the M30
shank (band 14-38) and 42.8 mm for the washer (band 44-68). **Every real grasp of these parts would have read as a
miss.** The real M16 shank reads near the engine's empty close (0.096 vs 0.073).

Fix (branch `teacher-touch-size`):
- **Gripper self-test.** On camera sources (the judged path), the gripper closes once in the air during the first
  transit, at no extra cost in the engine. It records the empty-close reading and the closing time, then picks
  the platform: the engine reads 0.073 and shuts in ~8 steps; the real gripper is expected to read ~0.01 and take
  13-16 steps.
- **`grasped()` works in reading units.** It counts a part as held when the reading is clearly above that empty
  close. The expected reading per kit is the engine's table, plus −0.05 on the real platform.
- **The size check by touch rejects a part only on the engine.** With the real gripper it only logs, because a
  false reject on the real arm would cost more than it saves.

## 2. Gripper timing

| | real (median, p90) | engine | teacher |
|---|---|---|---|
| close: command edge -> first movement | 0 steps | 0 | |
| close: command edge -> settled | 13-16 steps (0.65-0.8 s), p90 17-19 | ~8 steps (self-test), 4-6 on a part | `gripper()` waits until the fingers stop (max 30): already adaptive |
| open: command edge -> settled | 11.5-12.5 steps | ~4 | `release()` waits up to 15 steps for motion to stop, then holds 2-4 |

Changed: the centring-squeeze re-open waited at most 8 steps (`gripper(..., max_steps=8)`), which is shorter
than the real 12-step open. It now waits up to 20, and still stops on motion, so this costs nothing in the engine.
Every other gripper wait stops on motion with a limit of at least 15.

## 3. Arm speeds (human demos; policy rollouts are similar)

| | bolt_to_tray | bolt_to_fixture | nut_to_fixture | teacher |
|---|---|---|---|---|
| TCP speed p95 / max (m/s) | 0.26 / 0.39 | 0.32 / 0.49 | 0.31 / 0.44 | `v_fast` 0.55, joint carries at the 0.05 rad/step limit |
| joint step max (rad/step), wrist 1-3 | 0.045 / 0.029 / 0.072 | 0.081 / 0.062 / 0.074 | 0.046 / 0.053 / 0.067 | <= 0.05 (engine clamp) |
| episode length median (steps) | 236 | 286 | 207 | tray ~120, bolt_and_nut ~480 (camera mode) |

The real arm reached 0.07-0.08 rad per step on the wrists under hand guiding, so the teacher's 0.05 rad/step
deltas and ~0.55 m/s TCP sit inside what the real arm does. No change.

## 4. How the operators approach and grasp

- **Height at the close.** The TCP was 0.15 m above the table for the nut and tray tasks and 0.12 m for
  bolt_to_fixture (the TCP point of `ghost.arm` FK). This matches the teacher's pad-tip-near-table grasps.
- **Descent.** The last 0.5 s before the close came down at 0.01-0.02 m/s, slower than the teacher's
  `v_near` 0.30 / `v_fine` 0.06. The operators then held still for only 0-3 steps before closing.
- **Tool tilt at the close.** For nuts and tray parts the tool pointed straight down (median tilt 2-4 deg).
  **For bolt_to_fixture it was tilted 42-44 deg** (p10-p90 29-51 deg): operators take the bolt at an angle, then
  turn it upright over the hole. The teacher grasps lying bolts top-down instead.
- **Retries.** Operators closed 0.93-1.07 times per episode, almost never re-grasping.
- **Start pose.** Episodes start at the engine's home pose to within 0.1 rad.

## Not checked here

- Images. Ian's agent is pulling them for the detector.
- Command lag. The dataset has no controller targets, so it can't be measured (see the caveat above).
- The empty-close reading of the real gripper. Only one rollout shows a close on nothing (0.009). The self-test
  thresholds allow anything under 0.045, or a slow close of 12+ steps.
