# Motion speed on sub6 (issue #118): where the steps go, and a flagged speed bundle

Base: build-sub6 d69c030 (det_real_v3), engine 60b22ac, official step path (`tools/eval_teacher_submission.py`
`_official_step`). Tools: `tools/step_budget.py` / `tools/step_budget_modal.py` from PR #98, plus a per-step
limiter tag (sent |dq| vs the 0.05 rad clamp, governor-scaled or not, still). A completed rep scores
70 + Q (5 + 10 log2(1200 / steps)): every halving of the steps is worth 10 x Q per completed rep.

## 1. Step accounting (successful reps)

Truth state (package path, physics only; the teacher runs its camera-path control flow: looks, centring, probes,
verify): public tray x16 + b&n x32 + v4 (54 tasks x2) + coverage_v1 (86 x1), fresh seeds 8100-, 229 successful
reps, 351 steps/rep. Camera sample (det_real_v3, L40S): tray x8 + b&n x16 + v4 x1, 62 successful reps of 78, 358 steps/rep: the same
shape.

| phase | steps/rep | share | 0.05 rad clamp | flange governor | commanded slow | still |
|---|---|---|---|---|---|---|
| scan/look (hover look, re-looks) | 34.0 | 10% | 0.8 | 5.8 | 1.2 | 26.1 |
| transit to the part (incl. hover) | 37.6 | 11% | 17.0 | 18.0 | 2.1 | 0.6 |
| grasp descent + settle | 21.7 | 6% | 0.7 | 0.0 | 6.7 | 14.3 |
| close / centring squeezes | 45.9 | 13% | 22.9 | 0.0 | 1.4 | 21.6 |
| lift | 6.4 | 2% | 0.0 | 0.0 | 6.4 | 0.0 |
| carry (rise, joint move, above) | 66.6 | 19% | 25.2 | 15.2 | 25.1 | 1.1 |
| align + pre-place settle | 15.9 | 5% | 0.0 | 0.2 | 12.2 | 3.5 |
| insert / lower | 23.8 | 7% | 0.0 | 1.1 | 17.8 | 4.8 |
| probe (bore/pocket by touch) | 39.9 | 11% | 0.0 | 0.1 | 27.7 | 12.2 |
| release + back-off + post hold | 20.8 | 6% | 0.1 | 1.1 | 4.8 | 14.8 |
| verify look | 13.3 | 4% | 8.2 | 1.4 | 0.2 | 3.5 |
| retries (push, lay-down) | 24.9 | 7% | 6.7 | 0.2 | 11.5 | 6.6 |
| **all** | 351 | 100% | 82 (23%) | 43 (12%) | 117 (33%) | 110 (31%) |

Camera sample: clamp 24%, governor 13%, slow 32%, still 31%; look 30, transit 45, descent 33 (20 still), close /
centring 49, carry 64, probe 39, verify 13 steps/rep.

Per task (truth): tray 126 steps, b&n 606 (probe 120 of them: 83 sliding at 1 mm/step + 36 settling; centring 68;
verify look after the bolt 45; carry 77).

Findings:
- Nothing idles after success: the episode ends on the 6th hold step; park/idle is 0.5 steps/rep.
- Only ~35% of the steps are at a hard limit (0.05 rad clamp or the flange cap). The rest is commanded-slow motion
  (v_near 0.3 m/s rises, v_fine 0.06 m/s inserts, probe 0.02 m/s, align 0.05 m/s) and still steps (hover look 12,
  descent settle ~8 per grasp, gripper close 4 + hold 2, probe settles, release waits, post-release hold 6).
- The step clamp was used at 0.92 x 0.05 rad (`STEP_SAFE`): 8% of every rotation-bound step was left unused. The
  engine and the runner clamp (never reject) at 0.05 rad; the policy wrapper clips at 0.04995.
- The flange governor runs at 0.50 m/s; the engine stops at 0.6. Peak flange speed measured 0.516 (base).
- Physics floor: rotations (lying bolt -> upright: ~3 rad of wrist roll = 61 steps; nut centring 60 deg turns) and
  0.6 m/s transits. Halving the steps is not reachable by motion tuning; ~10-20% is.

## 2. Flags (TeacherConfig, defaults = previous behaviour)

| flag | default | speed | what |
|---|---|---|---|
| step_frac | 0.92 | (FULL: 0.99) | fraction of the 0.05 rad clamp per step (arm.step_toward, move_joint, governor); above 0.92 only while every joint origin is > box_margin + 0.10 m inside the box (step_frac_plane_band) |
| flange_vmax | 0.50 | 0.56 | governor flange cap (engine stop 0.6) |
| v_free | 0 (= v_near) | (FULL: 0.5) | free-space rises: lift after grasp / push / release, carry rise to transit height |
| post_release_hold | 6 | (FULL: 2) | still steps after a placement when another goal follows (the last placement always keeps 6: the success hold's Q is its minimum over the hold) |
| tray_release_wait | 6 | 2 | still steps after opening over the tray |
| tray_drop | 0 | 0.02 (SPEED_CFG) | let a tray part go 2 cm above its rest pose, no settle |
| centre_overlap | off | off | centring squeezes: open / turn / close overlapped (PR #98) |
| probe_v | 0.02 | (FULL: 0.03) | bore / pocket probe slide speed |
| probe_settle | 10 | (FULL: 4) | max still steps before each probe slide |
| look_steps_cam | 12 | 12 (9 cost bore Q on camera) | camera hover look before a grasp |
| look_tray_steps | 0 | 3 (SPEED_CFG) | camera hover look before grasping a part bound for the tray (PR #98) |
| grasp_settle | 0.002 | (not used) | bolt grasp descent settle; 0.005 for all parts broke 15/87 washer grasps on truth, bolt-only gave nothing |

## 3. Truth A/B (paired, same worker; 242 jobs; arm = bundle B2 = step_frac 0.99, flange 0.56, v_free 0.5, look 9, post-release 2, tray wait 2)

| slice | n | steps (both ok) | pts diff [90% CI] | Q base -> B2 | success | stops |
|---|---|---|---|---|---|---|
| tray | 16 | 126 -> 117 | +1.07 [+1.01, +1.13] | 1.00 -> 1.00 | 16 / 16 | 0 / 0 |
| b&n | 32 | 606 -> 570 | +0.72 [+0.35, +1.10] | 0.984 -> 0.978 | 32 / 32 | 0 / 0 |
| v4 + coverage | 194 | 319 -> 300 | +0.27 [-1.88, +2.43] | 0.785 -> 0.801 | 183 / 181 | 0 / 0 |

On top of B2 (same run): probe_v 0.03 b&n 606 -> 553 (+1.25 [+0.89, +1.60], Q 0.984); centre_overlap b&n -> 560;
probe_settle 4 b&n -> 561; flange 0.58 = no gain over 0.56 (peak 0.555 either way). Tray-only run (87 tray jobs):
tray_drop 0.02 tray 127 -> 112, look_tray_steps 3 tray 127 -> 112. Peak flange 0.555 at the 0.56 cap, 0 stops in
~3,900 truth episodes.

## 4. Camera A/Bs (paired: both arms back to back in one worker; CPU OSMesa containers because jellyfishbound had no
free GPUs; hl1 3 public : 1 eval seeds or 1 : 1, >2-goal tasks dropped; fresh seeds 8300-, 8400-, 8600-)

Run 1 (stopped at 90 jobs for budget; tray + hl1 only), B = step_frac, flange 0.56, v_free, post_release_hold 2,
tray wait 2, tray_drop, centre_overlap, probe_v 0.03, probe_settle 4; C = B + look_steps_cam 9 + look_tray_steps 3:
- successes A/B/C 87 / 90 / 90; both-success hl1 steps 282 -> 255 (B, -9%) / 249 (C, -12%), but Q 0.770 -> 0.713 /
  0.702: washer_hole dQ -0.10, washer_on_bolt -0.11 (B); C also bolt_bore -0.07 (look 9). Both-success hl1 points
  -0.27 [-1.66, +1.13] (B). Tray 125 -> 113 (B) / 104 (C).
- Fixes in the code since: the last placement keeps its 6-step hold; v_free never with a thin washer / small nut in
  the hand; look_steps_cam left at 12; centre_overlap left off.

Run 2 (stopped at 59 jobs), D = B - centre_overlap + look_tray_steps 3 (with the last-goal hold fix): successes 56 ->
50 (7 lost, 1 won; mostly first-grasp misses and touch-identity mismatches), hl1 -9.06 [-16.36, -1.75] (n=53),
both-success hl1 +0.92 [-0.71, +2.55]. Not separable from chaos at this n (run 1 had the opposite sign: 3 won, 0
lost), but it is why the hole / probe / rise cuts are not in SPEED_CFG.

Run 3 (108 of 122 jobs when stopped for budget; the missing 14 are b&n):
S = step_frac 0.99, flange 0.56, tray wait 2, tray_drop 0.02, look_tray_steps 3 vs base; hl1 bolt_bore +
bolt_stand_tray + part_tray (1 public + 1 eval seed each), public tray x16, b&n x11 (of 16):

| slice | n | pts base -> S | diff [90% CI] | success | Q (ok) | steps (ok) | stops |
|---|---|---|---|---|---|---|---|
| tray | 16 | 106.02 -> 108.07 | +2.05 [+1.81, +2.28] | 16 / 16 | 1.00 / 1.00 | 156 -> 138 | 0 / 0 |
| b&n | 11 | 62.15 -> 62.01 | -0.14 [-17.4, +17.1] | 8 / 8 | 0.970 / 0.904 | 711 -> 681 (both ok, n=7) | 0 / 0 |
| hl1 (bore + tray types) | 81 | 69.84 -> 70.74 | +0.90 [-2.27, +4.06] | 60 / 61 | 0.858 / 0.834 | 281 -> 277 (both ok) | 0 / **1** |
| contest-style (tray + b&n + 6 hl1)/8 | | 73.40 -> 74.31 | +0.91 [-2.30, +4.12] | | | | |

By type (both-success): bolt_to_tray +2.05 (156 -> 138), bolt_stand_tray +2.01 (241 -> 223), part_tray +1.41
(227 -> 205), bolt_bore -1.02 (316 -> 325, dQ -0.05), b&n -0.27 (711 -> 681, dQ -0.07, n=7).
**The one protective stop**: tr007_bolt_bore s8600, plane:right y = -0.600 during a grasp descent at the full
0.0495 rad/step (live arm trailing the command by ~2 steps). Hence step_frac is out of SPEED_CFG and, when used,
falls back to 0.92 within 0.10 m (+ box margin) of a box plane (step_frac_plane_band).

## 5. Verdict

- Speed is a small lever on this build: ~35% of the steps of a successful rep sit at a hard limit (0.05 rad clamp,
  0.6 m/s flange), the rest is precision-critical slow motion (probe, insert, align, descents) and perception waits.
  The truth bundle cuts 6-9% of steps (+0.7..+1.4 pts per completed rep); on the camera path the gains on hole / washer
  / pocket goals are eaten by Q (-0.02..-0.10) and chaotic completion flips (+-5 pts per rep at n<100).
- What is clean: **tray goals**. tray_drop + look_tray_steps + tray_release_wait: tray -11..-17% steps, +2.0..+2.7
  pts per tray rep, Q 1, every pair succeeded (camera n=16+4+4 tray, 15 stand-tray, 11 part-tray). Worth ~+0.25
  total from public tray and ~+0.1..+0.3 from hidden tray-type goals.
- SPEED_CFG = flange_vmax 0.56 + the tray flags. step_frac / v_free / post_release_hold / probe_v / probe_settle
  stay flags (SPEED_CFG_FULL) for a GPU-packed A/B at n >= 300 pairs; centre_overlap and look_steps_cam 9: no.
- Halving the steps (the +4..+7 hoped for) is not reachable by motion tuning: rotations (lying bolt -> upright
  ~61 steps, nut centring), 0.6 m/s transits and the touch probes are the floor.
