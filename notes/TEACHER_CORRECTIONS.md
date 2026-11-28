# Teacher self-correction (branch teacher-corrections)

All behind `TeacherConfig` flags, default off. Camera sources unless stated.

| Flag | What it does |
|---|---|
| `ladder` | No 'done' + idle while goals are unmet and more than `ladder_min_left` (90) steps remain. When a round makes no progress, or the 6 rounds run out, it climbs one rung: (1) a full re-detection from every camera (the arm rises out of the tripod views, then the `RELEASED` hint with no part, which runs the source's full tripod look; `Hint.REDETECT` is used instead if the state module defines one), (2) the unmet parts' 'not now' marks are cleared (suspect spot, lay-down give-up, missed spots, push history), (3) on every second rung the other grasp: head and shank swapped, and side grasp vs push-over for a leaning bolt. Every rung takes steps, so the loop always ends inside the budget. |
| `ladder` on ordered tasks | Later goals are started only when fewer than `order_skip_left` (320) steps remain and an earlier goal is still unmet. Engine `score.py`: an order violation sets `counted` to the in-order prefix only, but every unmet goal still adds its progress point (`PROGRESS_WEIGHT / n`). Once completing in order is out of reach, placing a later goal costs nothing and adds up to 0.2/n × 15/0.7 points (about +2.1 pts for n = 2). |
| `hold_check` | During a carry, if the gripper reading falls more than `hold_check_margin` below its value right after the lift and no longer reads as a hold (`grasped()`), the part slipped out: `Dropped` is raised at once (do_goal opens, re-looks, re-grasps) instead of carrying an empty hand to the seat. Parts too thin to tell from an empty close (M12 nut) are never flagged. |
| `verify_seat` | An insertion that stalled at least once (bolt rim, pocket lead-in) has an untrustworthy hand estimate (the part can slide up in the pads while the wrist keeps going down). Before `trust_own_placement` may accept it: a full re-detection and a second verify look (plus `Hint.TRACK_RESET` when #70 provides it). A fresh, confident estimate lying/on edge or more than 2 cm off the seat removes the placement, so the goal re-opens. If the part is not re-found, the old rule stands. |

Work per /act call: unchanged. A re-detection is one full tripod look, the same cost as the existing verify/release looks.

## Evidence and A/B

See the PR description for the numbers (camera path, engine a4979fc, det_real_v3).
