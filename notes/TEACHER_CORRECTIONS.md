# Teacher self-correction (branch teacher-corrections)

All behind `TeacherConfig` flags, default off. Camera sources unless stated.

| Flag | What it does |
|---|---|
| `ladder` | No 'done' + idle while goals are unmet and more than `ladder_min_left` (90) steps remain. When a round makes no progress, or the 6 rounds run out, it climbs one rung: (1) a full re-detection from every camera (the arm rises out of the tripod views, then the `RELEASED` hint with no part, which runs the source's full tripod look; `Hint.REDETECT` is used instead if the state module defines one), (2) the unmet parts' 'not now' marks are cleared (suspect spot, lay-down give-up, missed spots, push history), (3) on every second rung the other grasp: head and shank swapped, and side grasp vs push-over for a leaning bolt. Every rung takes steps, so the loop always ends inside the budget. |
| `ladder` on ordered tasks | Later goals are started only when fewer than `order_skip_left` (320) steps remain and an earlier goal is still unmet. Engine `score.py`: an order violation sets `counted` to the in-order prefix only, but every unmet goal still adds its progress point (`PROGRESS_WEIGHT / n`). Once completing in order is out of reach, placing a later goal costs nothing and adds up to 0.2/n × 15/0.7 points (about +2.1 pts for n = 2). |
| `hold_check` | During a carry, if the gripper reading falls more than `hold_check_margin` below its value right after the lift and no longer reads as a hold (`grasped()`), the part slipped out: `Dropped` is raised at once (do_goal opens, re-looks, re-grasps) instead of carrying an empty hand to the seat. Parts too thin to tell from an empty close (M12 nut) are never flagged. |
| `verify_seat` | An insertion that stalled at least once has an untrustworthy hand estimate (the part can slide up in the pads). Before `trust_own_placement` may accept it: a full re-detection and a second verify look (plus `Hint.TRACK_RESET` when #70 provides it). A fresh, confident estimate that fails `seat_ok` and shows the part resting ON the surface (lying, on edge, or tip/nut above the block top) re-opens the goal. A part sunk into the block is never pulled out, even when the seat estimate is off. If the first grasp after a re-open finds nothing, the look was a misread and the part counts as placed. |

Work per /act call: unchanged. A re-detection is one full tripod look, the same cost as the existing verify/release looks.

## Later flags

| Flag | What it does |
|---|---|
| `insert_search` | Rim/lead-in stall: coarse rings at the seat's capture radius (bore 4.5/8.5 mm, pocket 7 mm x 6 and 10 mm x 12). A nut that tips into the lead-in steps further out that way, but not when `pocket_probe` is on (the wall probe handles it). The search resumes where the last insertion at that seat stopped. A found offset shifts later seats (`search_learn`) and is undone if verify re-opens the goal. |
| `search_line` (off) | Bolts held from the side can only pivot about the pad axis, so probe 6/12/18 mm both ways along the approach direction first. |
| `staged_release` (off) | Washers and small nuts: crack open, rise 1 cm, then open. **Camera -3.7: keep off.** |
| `press_seat` (off) | Closed pads press a let-go bolt head 1.5 mm down. No effect on truth. |
| `endgame_release` (#101, on) | Retry loops let go when another retry cannot finish, and any phase lets go of a held part 15 steps before the end. |
| 3b / 3c (on) | `RuntimeView.site_pose()` uses FK(joint_pos) first; gripper waits 20 (push close) / 16 (re-open after a miss). Sim-identical. |

## Measured (camera unless noted; a4979fc, det_real_v3, paired task+seed)

- bore_probe + pocket_probe vs off, 9 tasks x 6: +3.0 [+0.4, +6.3], 42 -> 44/54.
- On the probes-ON base, 8 tasks x 12 (b0d546a): ladder +0.05; insert_search -0.6 (fixed since); verify_seat +1.2; all +1.5.
- Full set @59bd36b (ladder, hold_check, verify_seat, insert_search, staged_release): +2.5 [-1.7, +6.7], 68 -> 71/96, episodes over 150 N TCP force 10 -> 7.
- staged_release alone, 8 washer tasks x 8: -3.7 [-7.6, -0.5].
- M30 stress cells x4, corrections vs off: +3.5 [+0.1, +8.8]. M30 root cause (handed to hc-m30-loop): the held bolt is 18-30 deg off the hand frame at the insert.
- Truth testbed with the fixture estimate shifted 0-11 mm, n=180: +5.6 [+3.1, +8.4].
- 0 protective stops in every arm; max single /act <= 3.6 s.

**Recommended:** ladder, hold_check, verify_seat, insert_search ON; staged_release, search_line, press_seat OFF.
