# Structural speed: step budget of successful camera-path reps (issue #68)

Setup: main 83c8c28 (governor), package path (`tools/eval_teacher_submission.py`, perception, det_real_v2 =
kestrel-loop@eb4a01b), engine 60b22ac, Modal L40S. Fresh seeds: public tray x12 + b&n x32 (2300-), v3 x4 (2300-2303),
hl1 non-extreme subset (39 tasks) x2 (2300-2301). 215 jobs, 3 arms paired back to back in one worker (run cut at
215/226 when re-prioritised). Tool: `tools/step_budget.py` (per-step phase + emitting primitive), Modal:
`tools/step_budget_modal.py --arms`.

## Where the steps go (arm 0 = main, 146 successful reps, 339 steps/rep mean, Q 0.64)

| goal type | n | steps | Q | transit | hover | look | descend | close+centre | align | insert/place | release | verify | retry |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b&n (bolt->bore + nut->hex) | 33 | 568 | 0.53 | 23% | 4% | 7% | 8% | 15% | 7% | 14% | 6% | 7% | 7% |
| bolt->tray | 26 | 196 | 0.98 | 46% | 3% | 7% | 7% | 4% | - | 23% | 5% | 3% | 2% |
| bolt->bore | 20 | 216 | 0.54 | 40% | 3% | 8% | 6% | 3% | 7% | 15% | 7% | 2% | 5% |
| ALL | 146 | 339 | 0.64 | 28% | 3% | 8% | 7% | 15% | 6% | 14% | 6% | 5% | 5% |

By what bounds the step: fine/contact speed (grasp descent + settle, v_fine insert, align) 25%; flange-cap (0.5 m/s
governor) 13%; joint-rate 0.05 rad/step carries 11%; centring squeezes 12%; pure waits (holds, hover look) 12%;
retries 6%; gripper 4%; other free-space 17%.

Key mechanisms:
- The 0.05 rad/step clamp dominates rotations: a lying bolt turned upright for a hole needs a ~3 rad last-wrist roll,
  carry joint move 55-70 steps (median ~61). Both hand turns were checked (IK planner): the chosen one is already the
  shorter in 7/7 seeds, so this is inherent, not waste. A 60 deg nut centring turn = 23 steps (2 per nut = 68 steps
  with grips, 33% of a nut->pocket rep).
- Wrist re-looks: first hover look moves the estimate median 4.0 mm (p90 13.5); the follow-up 8 steps later median
  1.1 mm (p90 2.8). The 12-step hover is mostly waiting for that follow-up.
- Verify look on intermediate goals = ~37 steps, but ~25 of them come back as the wrist turn in the next transit.

## Flags (TeacherConfig, all default off) and paired camera A/B (215 pairs, 0 stops in every arm)

| arm | steps on both-success | speed pts sum 10Q log2 | pts diff [90% CI] | contest-style (tray+b&n+6 hl1)/8 |
|---|---|---|---|---|
| verify_skip | 333 -> 326 (n=143) | +0.07/rep | +0.35 [-1.06, +1.76]; hl1 -0.40 [-0.77, -0.04] | -0.26 |
| carry_blend + transit_adaptive | 329 -> 319 (n=140) | +0.13/rep (hl1 +0.22) | +0.14 [-1.81, +2.09]; hl1 +4.83 [+1.38, +8.29] | +3.33 |

The hl1 +4.8 of carry_blend is mostly success flips (4 more successes, n=67), not speed: treat as unconfirmed.
Not camera-tested (run stopped): centre_overlap (truth b&n -8 steps/rep, points flat) and look_tray_steps=3
(truth tray -9 steps/rep, +1.2 pts/rep). Tried and dropped: hand-turn planning for bolts (already optimal),
time-weighted IK roll cost (no change), fast pre-insert move (settle ate the gain).

## Verdict
Structural waste on successful reps is ~5-10% of steps: worth ~+0.1-0.3 pts/rep from the flags measured, ~+1 pt/rep
at most on tray goals (look_tray_steps). Speed is a small lever; completion is the big one.
Next candidates if revisited: look_tray_steps (camera A/B), a two-speed watched insert (v_near above the top face,
~5 steps per bolt insert), closing while the grasp descent settles (~5 steps per grasp).
