# SUB13b bug audit: final report

Scope: the shipped policy at `/home/deploy/team/audit-sub13b/submission/teacher/`. Paths below are relative to that folder: `ghost/...` means `submission/teacher/ghost/...`, and `policy/teacher.py` is `submission/teacher/policy/teacher.py`.

Evidence limits:
- All evidence comes from static reading, stub runs and synthetic runs. No sim episodes or Modal jobs were run.
- The impact column uses the verifier's corrected impact.
- Five pairs of findings were reported twice by different auditors (planning/runtime, controller/runtime, perception/runtime). Each pair is merged into one row, so 35 findings become 30 rows.
- Line numbers are as given by the auditor. Where the verifier cited different lines (for example goal_views rules at 199-283, the `_place` raise at 2999-3001, TRACK_RESET at 3167-3169), that is noted in the row.

## (A) Ranked table of surviving bugs

| # | Area | Title | file:line | Verdict | Impact | KNOWN/NEW | Failure scenario | Fix |
|---|---|---|---|---|---|---|---|---|
| 1 | controller | Bore probe gate measures against the stale captured seat minus the new `_fix_corr`, so it reads about 2x the camera error and lays down correctly inserted bolts | ghost/fastener_teacher.py:1917 (gate 1917-1931; learn 1907-1909; seat captured 2666) | CONFIRMED | high | NEW (the retry part overlaps KNOWN 6) | Bore estimate 4.5 mm off; ring search finds the bore; gate reads 9 mm > 5 mm; bolt is laid down; the retry repeats the same aim until laydown_cap; the b&n goal is lost (about 70 points per affected rep) | Gate against a freshly read `self.s.seats[id].xy`. Skip the gate when this insertion just learned an offset. Do not retry the identical aim after a reject |
| 2 | planning/runtime | Material filter never matches steel: perception sends 'stainless steel', the planner compares against 'stainless_steel' | ghost/perception/__init__.py:812 (planner.py:37, 439-441) | CONFIRMED | medium | NEW | 'Put the stainless steel bolt in the tray' next to a brass bolt of the same kit: the planner falls back to confidence and seats the decoy about half the time, which zeroes the rep. Dev never shows it because the truth path uses goals.py | Normalise material strings in one place (reuse `goals._MATERIAL`) in `Estimator._part` / `_plan` and in `planner._candidates` |
| 3 | planning | Unordered plan with a goal part missed at step 0 is never re-planned (replan is gated on `s.ordered`) | ghost/fastener_teacher.py:3339 | CONFIRMED | medium | NEW | Unordered b&n phrasing; an on-edge nut or touching clutter hides the nut at step 0; the nut is seen at a later refresh but never planned; the rep cannot complete | When plan_missing > 0, call `_replan_missing` after each full refresh whether or not the plan is ordered. Keep survey looks for ordered plans only |
| 4 | perception | Release claim writes a seated pose over a fresh tripod or verify measurement of a part that fell 3-6 cm away | ghost/perception/__init__.py:471 (459-497, 253-259) | CONFIRMED | medium | NEW | A nut slides 3-6 cm off the hex_m30 pocket; the state still shows it at the pocket centre with a fresh stamp; trust_own_placement accepts; no retry; the goal is lost | Take the 'not seen' branch only if the track's stamp is older than the release. Never run the open claim after a verify relook. Do not refresh the stamp in that branch |
| 5 | planning/runtime | 'Bolt on (top of) the washer' becomes `GoalState(bolt, '', on=w)` with no seat; `_place` raises NotImplementedError after the grasp | ghost/perception/__init__.py:818-819 (fastener_teacher.py:2999-3001) | CONFIRMED | medium | NEW | 'Put the washer over the M16 hole, then put the M16 bolt on the washer': the bolt is grasped twice, the place raises each time, and the stack task never completes (score ≤15 instead of 70+). Dev reports success because goals.py back-fills the seat | Use a single converter (`Estimator._plan` calls `goals.plan_goals`), or port goals.py:54-61. Also convert `on:<w>` to `through:<bore>:<w>` in `_pair_washer_bolt` |
| 6 | planning | An anaphor or repeated noun ('this bolt', 'the bolt') binds the next unused part (the decoy) and gives it a seat | ghost/planner.py:575 | PLAUSIBLE | medium | NEW | 'Grab the smaller bolt and insert this bolt into its hole' plans M16→bore_m16 and M24→bore_m24; the decoy is seated and the rep scores 0. Goal views cannot veto it | Resolve anaphors and bare repeated nouns to the most recent chosen part of the same kind (drop the `not in used` filter). Do not back-share a destination to a different part |
| 7 | planning | A mention with no recognised seat word is silently dropped, and partial plans are never repaired | ghost/planner.py:640 (389-414; perception/__init__.py:830; goal_views.py:258) | PLAUSIBLE | medium | NEW | 'Insert the smaller bolt into its hole first, and then seat the nut' plans the bolt only; the nut goal is lost; the rep cannot complete | Give a mention with no destination the default seat for its verb and kind. Share destinations forward. Count 'no destination' notes as plan_missing |
| 8 | planning | Order detection and reversal miss 'in this order', 'only when', 'once', 'but before that', 'first/second' and 3-goal 'after' | ghost/planner.py:546 (44-46, 514-516, 668-673) | PLAUSIBLE | medium | NEW | 'In this order: the nut..., the smaller bolt...' is planned as unordered; order_goals puts the HOLE first; order violation; success=False | Set `ordered |= _STRONG_ORDER`. Generalise reordering by clause marker for any number of goals. Honour first/second/last tags |
| 9 | planning | 'Washer over the hole' with no size always picks the largest bore, and 'through it' forces the bolt into that bore | ghost/planner.py:634 (634-658) | PLAUSIBLE | medium | NEW | 'Put the washer over the hole, then insert the M24 bolt through it' plans washer→bore_m30 and M24→bore_m30; both goals are wrong | Default an unsized over-hole to the bore matching the bolt sent through it. Keep the bolt's own bore when the washer seat came from the default |
| 10 | controller | No skill can re-grasp a head-up bolt upright in its bore: it is pushed 12 mm below the 'tip' (inside the block) or side-grasped below the block top | ghost/fastener_teacher.py:2733 (1609-1618, 1419-1430, 3329) | PLAUSIBLE | medium | NEW (possible root cause of KNOWN 8, unverified) | Seatcheck 'not seated', a verify re-open or a watchdog re-open on an upright bolt leads to pushes into the block top (200 steps each) and a stalled descent: 500-900 steps lost and the goal lost | Add an 'upright in seat' state with a top-down head grasp, a straight lift and re-insert. Never push or side-grasp a part whose tip is below the block top |
| 11 | perception | `_match` pass 2 (moved parts, any distance) runs before pass 3 (same shape, 10 cm) and moves a far track onto a mislabelled detection | ghost/perception/__init__.py:732 (726-752) | PLAUSIBLE | low | NEW | An M30 nut read as M24 while the M24 nut is occluded: the M24 track jumps 25 cm; wrong-part grasp; touch/substitute recovers at a cost in time | Run pass 3 before pass 2. Cap pass 2 at about 0.15 m. Skip tracks whose goal is already placed |
| 12 | controller | Watchdog pops `placed` before computing reopen, so its own fresh seatcheck verdicts are ignored | ghost/fastener_teacher.py:3533 (3518-3534, 3038, 2496) | CONFIRMED | low | NEW | Bolt seated, nut out of band: the bolt is re-opened first (holes first) and takes up to 450 steps; the nut fix is starved | Decide reopen from verdicts newer than the watchdog look, independent of `placed`. Clear only the goals that are not seated |
| 13 | controller | A lay-down is recorded as a placement, then verified, then restored via `_misread`, which can give a false 'placed' | ghost/fastener_teacher.py:1655 (2010, 2981-2994, 2778-2786, 2498) | PLAUSIBLE | low (rises with #1) | NEW | Lay-down, 40-100 wasted verify steps, then a grasp miss restores the lay-down pose as placed; the goal counts as done with the bolt on the table | `lay_down` does not record `placed`. `place_*` returns a flag so the verify look is skipped. Reset `_insert_stalled` at each insertion start |
| 14 | controller | Seat-offset learning rebuilds the raw seat from the stale captured seat, so `_fix_corr` is double-counted | ghost/fastener_teacher.py:3129 (2443, 2666) | PLAUSIBLE | low | NEW | A second search-learned pocket insertion inside one do_goal stores about 2x the offset; retries ignore the newly learned offset | Store the raw seat xy, or re-read `self.s.seats[id]` before learning. Refresh `seat` at the start of each attempt |
| 15 | perception/runtime | Estimator state (held, pending, followup, last_full) leaks across judged episodes; the dev harness rebuilds it per episode | ghost/perception/__init__.py:208 (1145-1155, 216-217, 251) | CONFIRMED | low | NEW | After a rep that timed out holding a part: no 60-step refreshes, p0 frozen, an ordered replan rejected if p0 is a goal part; or a stale 'released' teleports a part | In the new_episode branch reset held, pending, followup, `_last_wrist`, `last_full` and `_plan_*` (or rebuild `_EST` when the episode changes) |
| 16 | perception | Verify relook of a seated head-up bolt uses the LYING branch: the axis goes horizontal and two looks resize M24 to M16 and retarget the goal to bore_m16 | ghost/perception/__init__.py:958 (detector.py:977-983; 358-367; 1055-1062) | PLAUSIBLE | low | NEW | A seated M24 bolt plus `_verify_seat` after a stall: the state becomes a lying M16 bound for bore_m16; a re-attempt on a seated bolt | Skip the H-T axis rebuild and `_measure_kit` for near-vertical or raised bolts. Give head-up bolts their own class |
| 17 | perception | Touching clutter (eval profile) is merged by `_clean` (same shape within 2.5 cm) or deleted by `_drop_single_view` (7 cm) | ghost/perception/__init__.py:711 (667-684) | PLAUSIBLE | low | NEW | Eval rep with touching same-shape clutter: the goal part is merged away or dropped at step 0; plan_missing | Merge only on 2D overlap in the same view. In `_drop_single_view` require the same kit and a distance under the part radius |
| 18 | perception | Side-camera self-calibration clamp (4 cm / 4.5 deg, 4 moves per level) cannot cover the ±5 cm eval jitter | ghost/perception/vlm_local/classical/vision.py:798 (768, 788, 794) | PLAUSIBLE | low | KNOWN (3) | About half of eval reps have an axis beyond the clamp: triangulation error of 1-3 cm, single-view drops, wrong relook binds | Clamp ≥6 cm, more moves per level, a coarse dpos seed, or PnP from the fixture keypoints |
| 19 | perception | Lying-bolt relook puts the tip keypoint on the head plane (AF/2) instead of d/2: about 1.5 deg yaw and 1-1.6 mm across-axis error | ghost/perception/__init__.py:894 (961-1005) | PLAUSIBLE | low | NEW (related to KNOWN 4) | Systematic yaw error uses half of the ±3 deg M16 insertion budget: more rim stalls and retries | Per-keypoint heights [mid, 0.5·AF, 0.5·d]; k0 = -0.5·hh; drop the +0.25·hh term |
| 20 | planning | Destination is the first seat word in the segment, so 'near/next to/beside the tray' overrides 'into its hole', and a nut 'hole' becomes a bore | ghost/planner.py:391 (327-328, 496-498) | PLAUSIBLE | low | NEW | 'Put the nut next to the tray into its pocket' plans nut→tray; 'Put the nut in its hole' plans nut→bore_m30 and raises NotImplementedError | Cut locative phrases before the destination search. Take the seat word after the goal preposition. Map hole to pocket for nuts |
| 21 | planning | Elliptical coordination ('the M24 and M30 bolts') yields one goal; the last size wins | ghost/planner.py:303 (433-435) | PLAUSIBLE | low | NEW | Only M30 is planned; no note; the rep is incomplete | Collect every size in the pre-noun window and emit one mention per size |
| 22 | planning | A named size with no exact match ('50 mm bolt' becomes m50) falls back to the most confident bolt, possibly the decoy | ghost/planner.py:434 (123) | PLAUSIBLE | low | NEW | 'Put the 50 mm bolt into its hole' seats the M24 decoy; the rep scores 0 | Map bolt lengths to kits. On no exact match, return none and add a 'no X for' note |
| 23 | planning | Goal views never veto a goal whose part stays still and whose seat stays empty in the goal images | ghost/goal_views.py:261 (verifier cites rules at 199-283) | PLAUSIBLE | low | NEW | Every planner over-generation (#6, #22) runs to the end and seats the decoy | Veto rule behind a flag: drop a goal when its part is 'still' in every view and its seat is 'empty', and at least one other goal remains |
| 24 | planning | Restated mentions and 'into…through' produce spurious 'no X for' notes, so ordered plans run a redetect plus 4 survey looks | ghost/planner.py:365 (601; fastener_teacher.py:3205-3227) | PLAUSIBLE | low | NEW | 'First…then… The bolt must go in before the nut.': an estimated 150-350 steps of survey on every rep (not measured) | Treat restated nouns as coreferent. Use the nearest preposition. Stop the survey when n1 does not drop |
| 25 | controller | All tray goals are released at the tray centre, so a second part lands on the first | ghost/fastener_teacher.py:1750 (1742, 1768) | PLAUSIBLE | low | NEW | Hidden 2-part tray task: the second part is dropped on the first lying bolt; rolling, wall or contact risk | Give the k-th tray goal its own slot along the long axis (±60 mm), or choose the free spot furthest from parts already in the tray |
| 26 | perception | `WRIST_BIAS_M` is added even when the relook measured no centre, so the estimate drifts ~4 mm per look | ghost/perception/__init__.py:1035 (1013-1015) | CONFIRMED | low | NEW (related to KNOWN 1) | A washer whose centre keypoint has low confidence drifts 8-13 mm over 2-3 looks | Apply the bias only when pos came from pts[0] in this look |
| 27 | perception | Touch-size and TRACK_RESET hints are dead (no `touch_size` on `_LatestState`, no `Hint.TRACK_RESET`) | ghost/fastener_teacher.py:2926 (3167-3169; controller.py:32-45) | CONFIRMED | low | NEW | Perception keeps the wrong kit after touch says otherwise; feeds #11 | Forward `touch_size` to the Estimator (set kit_id and votes). Define and handle TRACK_RESET |
| 28 | perception | One wrist look can flip a lying bolt's head/tip polarity; there is no sign check | ghost/perception/__init__.py:961 | PLAUSIBLE | low | NEW | YOLO swaps head and tip on an M30: grasp over the head, or head-first insert | If `a·cur.R[:2,0] < -0.5`, keep the current polarity unless two looks agree. Skip the axis update on edge-cut boxes |
| 29 | controller/runtime | Controller restart builds a fresh Teacher: step=0, and placed, `_fix_corr`, touch_kit and held are lost; the gripper opens mid-carry; perception keeps the part 'held' | policy/teacher.py:307 (fastener_teacher.py:427, 3416-3417) | CONFIRMED | low | NEW | An exception outside the goal loop: seated parts re-grasped, a ruled-out decoy re-picked, a held part dropped | Watchdog uses `_ep_left()`. Carry state over to the new teacher. Send 'released' to perception on restart |
| 30 | controller/runtime | Past `EP_HOLD_S` the wrapper freezes with the last grip command, so the endgame release never runs | policy/teacher.py:273 (272-277; fastener_teacher.py:510-516) | PLAUSIBLE | low | NEW | A slow rep holding a part freezes it in the hand; that goal's progress credit is lost | Open the gripper in hold mode. Re-derive `EP_LEAN_S` and `EP_HOLD_S` for the 60 s /act budget (they were set for 90 s) |

Refuted and not listed: perception "fixture fallbacks cannot reach the eval range / home-pose hint bypasses its cache".

Known items with no surviving finding in this pass: KNOWN 2 (#199, matcher raw distance), 4 (direct form; #19 is related), 5 (soft_final_depth M16 washer drop), 6 (only as part of #1), 7 (washer-on-bolt verification), 8 (#10 is a possible cause), 9 (#200), 10 (#198). Keep these open on the team list.

## (B) Fix specs for NEW high and medium bugs

Shared A/B protocol (CLAUDE.md):
- Run one flag per experiment, paired, on a fresh batch (`python -m fastseat.tasks fresh`: never-used instances and seeds, run once, then retired).
- Select candidates on holdout2 (≤8 looks) and use dev only as a secondary check.
- Report n and CI for every number.
- Planner flags also need an offline gate: all 10 public bolt_and_nut phrasings and all public tray phrasings must produce byte-identical plans with the flag on.
- Planner A/B sims need a self-written paraphrase set. Never infer hidden tasks.

**#1 Probe gate stale seat: flag `RC_PROBE_GATE_FRESH` (TeacherConfig `probe_gate_fresh=False`)**
- In `place_hole`, read the seat again right before the gate: `aim = self.s.seats[seat.seat_id].xy`, and compute `off_ = |ax - aim|`.
- If this insertion just learned an offset (the `_learn_seat_offset` hit at 1907-1909), skip the gate, or raise the threshold to about 10 mm (the chamfer capture radius).
- On a gate reject, record the rejected aim and offset the next attempt by the probed axis rather than repeating `seat.xy`.
- Counters: `probe_gate_reject`, `laydown`.
- A/B cells: bolt_and_nut_to_fixture, camera source, eval profile and public profile separately. Fresh batch with n ≥ 32 per cell, paired. Expect fewer rejects and laydowns and a higher b&n completion rate. The truth source cannot show this (it is `inhand_reliable`).

**#2 Steel material mismatch: flag `RC_MATERIAL_NORM`**
- Add a `norm_material(s)` helper (lowercase, space→underscore, aluminum→aluminium, steel/grey→stainless_steel) reused from `goals._MATERIAL`.
- Apply it in `Estimator._part` (:612) and `Estimator._plan` (:812), and to both sides of the compare in `planner._candidates` (:439-441).
- Unit test: the brass-plus-steel bolt scene planned through the Estimator path selects the steel bolt.
- A/B cells: a fresh batch of material-reference instructions (steel, grey, brass, nylon) with a same-kit part of another material, camera source, public and eval profiles. Also check public tasks for no regression.

**#3 Unordered replan: flag `RC_REPLAN_UNORDERED`**
- At fastener_teacher.py:3339 split the condition. If `_plan_missing() > 0` and the plan is unordered, send a `'replan'` hint (no arm motion) after each periodic full refresh, until plan_missing is 0 or K = 3 tries.
- Keep `_find_missing_goals` survey looks for ordered plans only.
- Counter: `replan_added_goal`.
- A/B cells: bolt_and_nut_to_fixture with unordered phrasings, eval profile (touching clutter, on-edge nut), camera source. Fresh batch, n ≥ 32.

**#4 Release claim overwrite: flag `RC_CLAIM_FRESH_GUARD`**
- In `_claim_at_release`, record `rel_step`. Take the 'not seen' branch (471-488) only if `cur.stamp < rel_step`, meaning the part was not re-detected in this refresh.
- Keep the measured stamp; do not set `stamp=step`.
- In the `_open_claim` block (253-259), skip the step if a wrist relook ran in it.
- A/B cells: nut-to-pocket and washer-over-bore goals (b&n and the washer stack family), camera source, eval and public profiles. Measure goal success and retry count.

**#5 Bolt on washer has no seat: flag `RC_SINGLE_GOAL_CONVERTER`**
- `Estimator._plan` builds the GoalState list through `ghost.goals.plan_goals` (one converter), or at least ports goals.py:54-61 after :826.
- Planner: in `_pair_washer_bolt`, convert a bolt dest `on:<w>` to `through:<bore>:<w>` when w has an `over:<bore>` goal.
- Fix the `through:` branch of `fastener_state._planner_goals` for dev parity.
- A/B cells: a washer+bolt stack paraphrase set ('onto', 'on top of', 'through it'), camera source. Offline plan equality must hold on public phrasings.

**#6 Anaphor binds the decoy: flag `RC_PLANNER_COREF`**
- In planner.py:573-581, resolve 'this/that/the same <noun>' and bare definite nouns of an already-mentioned kind (no size, rel, material or pose modifier) to the most recent chosen part of that kind. Drop the `r[2] not in used` filter for them.
- Merge the coreferent mention's destination into the antecedent's goal. Never back-share it to another part.
- Do not emit 'no X for' for a coreferent mention (this also fixes #24).
- A/B: offline paraphrase set (zero extra goals) plus public plan equality, then a fresh-batch sim on b&n with paraphrased instructions.

**#7 Dropped mentions with no destination: flag `RC_PLANNER_DEFAULT_SEAT`**
- When no seat word is found, use the default for verb and kind: insert/seat + bolt → matching bore (or `through:` an over-planned washer), nut → matching pocket. Add 'slot', 'recess', 'seat(s)', 'fixture' and 'block' as seat words.
- Add forward destination sharing from the previous mention.
- Make 'no destination' notes count toward plan_missing (perception/__init__.py:830).
- A/B: offline paraphrase set plus public equality, then a fresh-batch sim with multi-goal paraphrases.

**#8 Order detection: flag `RC_PLANNER_ORDER2`**
- Set `ordered = any(ORDER_WORDS) or bool(_STRONG_ORDER.search(low))`.
- Replace the 2-goal reversal (668-673) with clause-level ordering: split on once / when / after / only after / but before that / until, and put the dependent clause's goals first, for N goals.
- Honour first / second / last tags.
- A/B: offline order-paraphrase set (check the order tuple), then a fresh-batch sim on ordered b&n paraphrases, scoring `order_ok`.

**#9 Washer over an unsized hole: flag `RC_PLANNER_WASHER_BORE`**
- At planner.py:634-637, when over-hole has no size, take the bore of the bolt goal that goes through or into it (any bolt goal in the plan); fall back to the largest bore only when there is none.
- In the 'through it' pass (645-658), keep the bolt's own size-matched bore when the washer seat came from that default.
- A/B: offline stack paraphrase set, then a fresh-batch sim on washer+bolt stack tasks.

**#10 Upright bolt in its bore: flag `RC_UPRIGHT_REGRASP`**
- In `state_of`/`do_goal`, detect 'upright in seat': bolt axis within 20 deg of +z and xy inside the seat mouth, or perception 'standing' with z above the table + 3 cm.
- Route it to a new top-down head grasp: pads on the hex head, fingertips above the block top, a straight lift, then `place_hole` again.
- Guard `push_over_bolt` and `pick_side_bolt` so they refuse any target below the block top.
- A/B cells: b&n camera eval profile (watchdog and verify re-open paths). Also re-run the KNOWN 8 cell (seed 7007 at train-level use only) to test whether this is its cause.

## (C) Clusters (shared root cause)

- **C1. Three goal converters disagree** (`Estimator._plan`, `goals.plan_goals`, `TruthSource._planner_goals`): #2, #5, plus the `through:` gap in the truth path. Dev truth-planner evals go through goals.py, so they are blind to all of these. Fix: one converter.
- **C2. Dev harness differs from the judge:** the dev harness rebuilds `_EST` per episode, the truth source is `inhand_reliable` (which turns off probe, gate, seatcheck, verify_seat and the watchdog), and truth plans use goals.py. Bugs hidden by this: #1, #2, #5, #12, #13, #15. Any dev number says nothing about them. Add a camera-source, multi-episode, single-process harness.
- **C3. Stale captured `seat` plus `_fix_corr` bookkeeping:** #1, #14, and the repeated-aim retries (KNOWN 6). One fix: store raw seat xy and re-read it per attempt.
- **C4. Perception writes state without checking that a measurement is fresh and consistent:** #4 (claim over a fresh detection), #11 (far rematch before the near one), #26 (bias with no measurement), #28 (polarity without a sign check), #16 (relook class overrides a vertical axis). Related: KNOWN 1 and 4.
- **C5. Head-up bolt pose is unrepresented:** perception calls it 'lying' or 'standing'; the controller assumes STANDING means head down (head-up becomes TILTED). This gives #10 and #16, and possibly KNOWN 8.
- **C6. Planner mention and coreference model, with no safety net:** #6, #7, #20, #21, #22, #24. There is no repair layer behind them: #23 (no veto), the partial-plan fallback only runs on an empty plan, 'no destination' notes are not counted as plan_missing, and #3 (no replan when unordered). Order parsing (#8) and #9 are separate rules in the same module.
- **C7. placed/held bookkeeping across recovery paths:** #12 (watchdog pops `placed`), #13 (lay-down counted as placed), #15 and #29 (held, pending and Teacher state across episodes and restarts). Also #27 and the missing 'released' hint on endgame, restart and Dropped: the hint contract between teacher and perception is incomplete.
- **C8. Compute-budget constants:** `EP_LEAN_S`=35 and `EP_HOLD_S`=50 were set for the old 90 s budget, but RULES v7 gives 60 s including transport (#30).
- **C9. Eval-profile geometry beyond the tuned bounds:** #17 (touching clutter thresholds) and #18 / KNOWN 3 (self-calibration clamp).

## (D) Weak coverage: needs a second pass

1. **Frequencies.** No sim episodes were run, so every frequency is unmeasured. Instrument counters (probe_gate_reject, laydown, claim_not_seen, plan_missing on unordered plans, restart count, ep_compute at the end, upright-in-seat re-opens) and run one camera-source batch on the eval and public profiles on the train split or fresh seeds. That would turn the PLAUSIBLE rows into numbers.
2. **YOLO and detector on real renders.** Not checked: keypoint confidence for seated or occluded bolt tips (#16), head/tip label swaps (#28), how often size mislabels survive fusion (#11). ultralytics was not installed locally, so YOLO loading is untested. `get_detector()` has no negative cache, so a failed load retries on every call and silently falls back to classical perception.
3. **Perception internals not read.** The classical part-fitting path in vision.py below line 2470, statehead.py, selfcal.py, `_assign_roles`, goal-image parsing, and how far eval jitter really moves the calibration (#18 was derived from the code bounds only).
4. **goal_views in depth.** Rule 4 sends every moved part it cannot interpret to the tray. The swap and retarget rules were not tested against real goal-image readings.
5. **Planner items noted but not audited.** Post-noun pose phrases ('the bolt leaning against…') are ignored. Nut poses are never parsed (planner.py:316). Negated order constraints are treated as decoy tails, which drops the goal. `substitute()` can pick another goal's part or a decoy the planner avoided.
6. **Controller.** fastener_safety.py governor internals. KNOWN 5 (soft_final_depth) and KNOWN 7 (washer-on-bolt verification) were not re-examined.
7. **Runtime.** Per-step compute on the judge hardware (no timing logs available). The real-arm runtime (`fastseat/runtime/realarm.py`) is not covered.
8. **Housekeeping.** The runtime auditor's imports wrote `__pycache__` folders under `submission/teacher/ghost/` and `ghost/perception/`. They are gitignored and the build script skips them; confirm they are gone before the next pack.

Synthetic evidence scripts are in `/tmp/claude-1000/-home-deploy-robotics-hack/fbc24e58-3663-45ab-9859-bb33f63aab3f/scratchpad/`: claim_test.py, match_test.py, seated_test.py, clean_test.py, leak_test.py and lying_test.py.