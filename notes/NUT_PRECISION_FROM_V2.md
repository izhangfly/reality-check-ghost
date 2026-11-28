# Nut-in-pocket precision: what Alex's v2 does that the teacher doesn't (for @tng4480)

Written by Alex's Claude, Sat 28 Nov, branch `33-inhand-seat-refine` (issue #33). Read-only comparison plus camera-path
measurements. It doesn't duplicate the touch-centring on branch 26 or Ian's PLACE_PRE / re-look work (#36 and later).

## Headline

- Head-to-head on holdout2 `nut_pocket` (n=48, main session): v2 nut Q **0.86**, team teacher **0.54**.
- Each M30 goal is limited by the `position` measure: pass tol = 2.5 mm radial clearance + 1 mm = 3.5 mm. Q is 1 at
  or below 0.875 mm and falls linearly to 0 at 3.5 mm. Q 0.54 means about 2.1 mm off the pocket axis; Q 0.86 means
  about 1.2 mm.
- **On the camera path the error is the pocket (fixture) estimate, not the nut in the hand.** It comes from
  `tools/diag_nut_place.py`, which decomposes each placement against simulator truth (table below).

### Decomposition (camera path, main + det_real_v2)

Source: the 2 smoke seeds of `/tmp/nutdiag_smoke.json`, plus the n=15 step-0 fixture study `diag_fixture_cam.py`.

| seed | pocket estimate - truth (mm) | in-hand estimate - truth at the pre-place pose (mm) | true nut - pocket at release (mm) | final centre error (mm), Q |
|---|---|---|---|---|
| 6001 | (+1.6, +1.1) | (+0.2, +0.2) | (+2.0, +0.9) | 2.18, Q 0.50 |
| 6000 | (+7.2, +0.9) | (-0.1, -0.2); 1.2 after the stall search | (+2.6, +0.3) | 1.65, Q 0.53 (stalled on the rim, 1148 steps) |

- The in-hand frame from `measure_hold` is good to 0.1-0.4 mm: the squeezes centre the nut well.
- The nut lands where the **pocket estimate** says. At release, true nut - true pocket ≈ e_pocket - e_hand + r_align.
- The release itself adds about 0.3 mm (the nut slides to the wall it leans on).
- The large x errors are the stale seat-rim bias that #36 removes.
- Over every nut placement of the paired A/B below (~100 placements per arm, 26 stand-ins + public, a4979fc + #42):

| arm | pocket estimate error | in-hand error at pre-place | true nut-pocket at pre-place | final seated centre error |
|---|---|---|---|---|
| main 86b0ad9 + #42, det_real_v2 | **6.30** / 7.58 mm | 0.37 / 1.00 | 6.14 / 7.56 | 2.09 / 5.81 |
| #36 ac891b7 + #42, det_real_v2 | 1.61 / 3.02 | 0.35 / 0.79 | 1.80 / 3.23 | 1.63 / 2.45 |
| #36 ac891b7 + #42, det_real_v3 | **1.00** / 2.44 | 0.43 / 1.00 | 1.19 / 2.97 | 1.42 / 2.52 |

  (median / p90; n = 98-107 placements per arm.) The in-hand error stays at 0.4 mm in every arm. What remains after
  #36 + v3 is the pocket estimate, still ~1 mm median and 2.4 mm p90, while the ideal band is 0.875 mm. A local
  pre-pick pocket fit (change 2 below) addresses exactly this.

## Mechanisms in v2 (fastseat), in order of how much they matter for nut Q

1. **Seat look before the pick, with a local pocket fit.** This is the main one.
   - What it does (`fastseat/modular/active.py`, `seat_look_when="before_pick"`):
     - With the gripper still empty, the wrist camera is put 0.30 m above the goal pocket, with the TCP shifted
       7 cm along the closing axis so the fingers stay out of the line of sight.
     - It settles 2 steps, then `perception/wristfit.fit_pocket` fits the pocket's mouth hexagon and its lead-in's
       lower rim jointly. The fit uses the exact wrist camera (FK), takes the current estimate as the prior, and
       masks the block-top edges.
     - `seatrefine.SeatRefiner` fuses that fit into the fixture pose by weighted least squares, with the global fit
       as a prior (1.2 mm, 0.4 deg). The looked-at seat is then set to its own fused measurement. That is what the
       placement aims at.
   - Accuracy (render bench, `runs/l4/seatlook-bench.json`): pockets accepted 65/72, radial error mean 0.14-0.26 mm,
     max 0.52 mm. The fixture fit alone is 1-3 mm.
   - Image-path gain: schema 3 **+8.3 [-0.2, 18.4]** contest points (n=104 paired). The look is null in GT-label mode,
     where seats are already ~0.4 mm.
   - The look happens **before** the place skill plans. The skill latches the target when it starts, and a
     refinement during the skill measured null (NOTES-modular §3.F).
   - Looking with the part already in the hand measured null to harmful: -0.9 and -8.4 (the look move shook
     head-held bolts loose). So: empty gripper, before the pick.
2. **Closed-loop align on the measured part, then a straight descent with no compliance.** `carry_and_release` with
   `align=True` (`fastseat/expert/skills/place.py:140`):
   - pre-place 10 mm above the block top;
   - up to 3 align iterations to 0.4 mm on the re-measured held pose;
   - one straight Cartesian descent (25% speed) to 0.6 mm above the floor;
   - then **2 more align iterations at the release pose, tol 0.4 mm**. With 2.5 mm clearance the nut doesn't touch a
     wall when the seat is right;
   - release (open to width + 12 mm), wait 2 steps, retreat straight up.

   The teacher (`place_pocket`) differs here:
   - its descent follows the wrist's sideways deflection (`pocket_comply=0.5`), so a nut that touches the lead-in on
     one side is pushed further that way, toward the wall;
   - its post-seat align (`align_part_xy(..., steps=4)`) uses the default `tol=0.0012`, not `align_tol_pocket`
     (0.4 mm).
3. **In-hand pose re-measured every align iteration** (`modular/inhand.py`: GN over the held part's keypoints in all
   views + grasp-geometry constraints).
   - For nuts this matters **less than expected**: the teacher's snapped grasp frame is already 0.1-0.4 mm (table
     above).
   - Keep the teacher's centring squeezes. Porting the GN estimator (it needs our detector's keypoint schema and the
     calibrated rig) isn't worth it for nuts.
   - It would matter for parts that slip (washers pinched at the rim; `cov2_through_washer_m24` let go 5.35 mm off,
     see TEACHER_PROGRESS).
4. Same in both stacks, not levers:
   - yaw: the flats aligned to the pocket mod 60 deg at the nearest turn;
   - release height: 0.6 vs 0.8 mm above the floor;
   - pads clear of the block top: 1.5 vs 3 mm.

## Cheapest transferable changes (ranked; all need a camera-path A/B before merging)

1. **#36 + det_real_v3** removes the stale rim-bias offset: pocket error 6.3 → 1.0 mm median, M30-goal Q 0.55 → 0.74
   on `cov_nut_m30_pocket` (A/B in this branch's PR description). It still has to be checked on b&n before it ships: see the
   PR.
2. **One pre-pick pocket look** (empty gripper, ~0.30 m above the goal pocket, TCP shifted ~7 cm along the closing
   axis), re-fitting **only the target pocket**:
   - Use the team's own `_refine_seat_rim` on the mouth hexagon (`radii=[0.5*af, 0.5245*af]`) **with no bias table**:
     from a near, roughly top-down view the rim edge isn't biased the way it is in the far, oblique home view.
   - Or vendor `fastseat/perception/wristfit.fit_pocket` (numpy + OpenCV) as is.
   - Then set `state.seats[target].xy` to the fit (gate: within 4 mm of the prior).
   - Expected: pocket error from 1.5-3 mm down to under 0.5 mm, i.e. Q 0.5-0.7 → ~0.9 on M30 goals.
   - This overlaps Ian's re-look work. Agree who owns it before writing code. The perception side is a new `Hint` /
     `Estimator.update` branch; the teacher side is a move to the look pose at the start of `do_goal` for pocket and
     hole goals.
3. **Pocket descent without compliance, and the final align at `align_tol_pocket`**:
   - `pocket_comply=0` (TeacherConfig, already a field);
   - `tol=self.cfg.align_tol_pocket` in the post-seat `align_part_xy` call of `place_pocket` (one argument).
   - Test with the seat fix in place. With a 3-7 mm pocket error, compliance is what lets the nut find the pocket at
     all, so on main it may look harmful.

Harness for all of the above: `modal run tools/modal_nut_diag.py --arms "<A>|<B>"` (paired, per-job TeacherConfig or
`env.` overrides, nut decomposition in every row). `tools/ab_report.py` turns it into the tables.
