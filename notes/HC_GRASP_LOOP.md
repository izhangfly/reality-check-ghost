# Grasp-miss loop: "grasp missed -> estimate suspect -> ordered no-skip -> loop to step 1200"

Camera path, engine 60b22ac, det_real_v3. Each repro was re-run on sub5-build (cddca4a) with a per-step
belief-vs-truth trace: at every teacher event, each part's estimate (kit, class, xy, stamp, confidence), the point
`Teacher.pose()` aims at, and the nearest true part of that kit.

## Repros on sub5-build (before any fix here)

| repro | old log (sub3/sub4) | sub5-build cddca4a | why |
|---|---|---|---|
| cov2_through_washer_m24 s400 | 3.9 pts, loop | **79.3, done** | already fixed upstream (probes / #105 / #86) |
| cov2_nut_then_bolt_ordered s400 | 7.5 pts, loop | **81.5, done** | already fixed upstream: the old loop re-grasped a nut that was seated (engine: met, 1.0 mm) |
| bolt_and_nut_to_fixture s7000 (public) | 0.0 | **7.7, loop** | mechanism 1 below |
| s1_016_pose s0 (stress) | 3.6 | **0.0, loop** | mechanism 2 below |

## Mechanism 1: a re-look that is thrown away (b&n s7000)

The M30 nut starts on edge. Step by step:

1. Steps 510-611: the nut is read on edge (true), and the teacher pushes it. **The first push works**: the truth
   is flat at (0.774, -0.206) by step 611.
2. The wrist re-look before attempt 2 still reads "on edge" (stamp 586), so the teacher pushes a second time.
   That push's own re-look reads it flat. `push_over_nut` goes on with the push anyway, because the part is
   already in `self.pushed`. It also records a **predicted landing spot** 36 mm along the push: (0.810, -0.209).
3. The push passes over the flat nut. The nut doesn't move, and the camera correctly keeps it at (0.774, -0.207),
   2 mm from the truth.
4. `pose()` has a rule: if a pushed nut reads flat and its estimate is still within 1 cm of where it was before
   the push, the estimate must be stale, so aim at the predicted spot instead. Here the estimate is fresh and
   right, but it is "still at the pre-push spot" because the nut never moved. So **every grasp aims 36-44 mm
   off**, at an empty patch of table.
5. Miss 1, miss 2 at the same aimed spot. A forced re-look then refreshes the estimate, which is still correct
   and still within 1 cm of the pre-push spot, so `pose()` swaps it for the prediction again: "estimate suspect at
   the same spot". The re-look's new information is overwritten by the same substitution every time.
6. The planner marks b&n ordered (the instruction says "then"; the engine task itself is `ordered: false`), so
   the round loop breaks on the unmet nut goal. Rounds 2-7 each repeat the identical grasp at the same wrong spot
   (the `suspect` skip only applies in round 0). The arm parks at step 1155.

So the robot wasn't hallucinating a part. Its eyes were right, and one prediction rule ("a push moves the nut
by (t + af)/2") kept overriding them, because nothing ever told the rule that it was wrong.

**Fix `miss_refutes_push_pred`:** a grasp that misses while aimed at the push prediction (aim within 5 mm of
it) refutes the prediction for that push, and from then on `pose()` uses the camera estimate. A new push
re-arms it. b&n s7000: 7.7 -> **75.2, done at step 950** (attempt 4 grasps at the estimate, then centre, probe
and seat).

## Mechanism 2: a track frozen after the miss flings the part (s1_016_pose s0)

Three nuts, the first goal an M20 on edge. Pushes 1-2 don't change the reading. "Grasp it as is" closes on the
M16 instead (touch reads nut_m12, put back), so the goal switches to p5. At step 377, **the missed grasp of p5
flings the M20 25 cm** (truth 0.819 -> 1.054 m). From then on, p5's estimate never updates (stamp 354 for the
rest of the episode). The forced re-look hovers over the old spot, sees nothing new, and the stale estimate is
"still at the same spot", so it gets marked suspect. Every later round repeats the same grasp at empty table.
The ordered guard keeps the other two nuts untouched until the arm parks at ~step 940.

**Fix `suspect_unseen_rescan`:** in the "same spot" branch, if the forced re-look produced no new detection
(the estimate's stamp did not move), run one full re-detection from the start pose (`rescan`, the hook from
#103) before calling it suspect. On s1_016 s0 the rescan does move the estimate (372 mm), but the rep still
scores 0. The next grasp closes on the wrong nut (touch: nut_m24) and the size search runs out of time. This
stress task is a perception case (three similar on-edge nuts); the flag only stops the frozen-track loop.

Note: #103's A/B found that `miss_rescan` (a rescan after every 2 misses or after a push) costs about -1/rep,
because 75 of 113 rescans found the part where perception already had it. `suspect_unseen_rescan` only fires
when the close look saw nothing new at all, which is the case where a rescan can help.

## The ordered guard: when skipping ahead pays (score.py)

On an engine-ordered task, a later goal that is met before an earlier one sets `order_ok = False` for good, so a
completion becomes impossible. The incomplete score is then `15/0.7 * (0.7 k/n + 0.2/n * sum progress)`, with k
counting only goals met in order. Placing a later goal first adds only its progress point: **+4.3/n points**
(n = 2: +2.1; n = 3: +1.4 per goal). Waiting keeps the completion (70+) alive, but only if the stuck goal can
still succeed.

- When the stuck goal is failing **the identical way** (suspect at the same spot, round after round), the next
  round is the same plan. Its chance of success is ~0, the arm parks after round 7, and the remaining 200-400
  steps are idle. **`ordered_skip_stuck=2`:** after 2 rounds in a row with the goal suspect at the same spot,
  also do the later goals (the stuck goal is still retried first each round).
- When the planner's "ordered" is a false positive (the public b&n says "then" but the engine task is unordered),
  skipping ahead costs nothing.
- When the teacher wrongly believes the earlier goal is unmet but it is seated (the old cov2_nut_then_bolt s400),
  skipping ahead can give a full completion.
- The corrections branch's `order_skip_left=320` (with `ladder`) is the time-based version: with fewer steps left
  than finishing everything needs, completion is gone anyway. The two triggers are complementary.

## A/B (camera, sub5-build cddca4a + these flags, engine 60b22ac, det_real_v3, Tejas's Modal CPU/OSMesa)

Fresh seeds 2600+. Arms: OFF = flags off; ON = all three flags. Paired by task x seed; 368 pairs.
Sets: public b&n + tray x24 (public profile); 19 v4 nut/ordered tasks x8 (wide); 12 v3 nut/ordered tasks x8;
18 fastener_stress_v1 ordered/on-edge tasks x4 (wide).

| set | n | OFF | ON | delta | >5 better / worse | protective stops OFF/ON |
|---|---|---|---|---|---|---|
| public (b&n, tray) | 48 | 80.55 | 82.10 | +1.55 | 1 / 0 | 0 / 0 |
| v4 (wide) | 152 | 58.57 | 60.38 | +1.81 | 8 / 3 | 0 / 0 |
| v3 | 96 | 74.91 | 75.21 | +0.30 | 6 / 4 | 1 / 1 (same rep, same speed:tcp at step 497: pre-existing) |
| stress_v1 (wide) | 72 | 26.64 | 28.56 | +1.92 | 3 / 2 | 0 / 0 |
| **all** | **368** | | | **+1.40 [90% +0.22, +2.65]** | 18 / 9 | |

**Noise caveat.** These CPU containers aren't bit-identical: in a control (the `ordered_skip_stuck` arm on
unordered tasks, where it cannot fire), 4 of 39 reps still moved by more than 5 pts (-80, -70, -12, +87). So the
per-rep big swings are partly chaos. A cleaner read splits the reps whose ON JSON has events (193) by which flag
fired:

| fired in ON | n | mean delta | >5 better / worse |
|---|---|---|---|
| none (noise floor) | 141 | -0.42 | 3 / 3 |
| **miss_refutes_push_pred only** | **31** | **+6.84** | **3 / 0** |
| ordered_skip_stuck only | 6 | +13.0 | 2 / 0 |
| suspect_unseen_rescan only | 6 | -0.63 | 0 / 1 |
| two or three of them | 9 | +7.4 | 1 / 1 |

Single-flag re-runs of the changed reps: `miss_refutes_push_pred` alone rescues b&n s2620 (7.5 -> 77.5) and
s1_008 s2607 (9.6 -> 86.8). One rep where it fired lost (cov_three_nuts s2600, 74.7 -> 10.0 on Modal), but the same
rep with the flag on succeeds locally (76.7 pts, flag fired at step 432), so it looks like container chaos.

## Recommendation

- **miss_refutes_push_pred = True** for the next sub-N build. It is only active once a grasp has missed at a push
  prediction, and on the reps where it fired it is +6.8 with 0 worse. Public: +1.55 (b&n 1 rep 7.5 -> 77.9, the
  rest identical), 0 new stops.
- **suspect_unseen_rescan = False** (no measured gain alone; it does unfreeze the s1_016 track, but that rep still fails).
- **ordered_skip_stuck = 0 here.** It looks positive (n = 6), but it overlaps #115 `ordered_retry`, Alex's
  `soft_then` (b&n's 'then' is not engine-ordered: 185/384 hl1 2-goal reps are falsely ordered) and corrections'
  `order_skip_left`. One owner should merge those; the score analysis above is the input.
