# GHOST: state of play, Saturday 28 Nov, 15:40

For Ian and the team. Sources: the message board (issue #1), PRs #2 to #36, the portal, and measurements made today.
Each number carries its engine version, because the engine changed three times today. The cutoff is Sunday 12:30.
Submissions are limited to one per hour, and only the best score counts.

## 1. Bottom line

- **We are 2nd on the leaderboard with 54.64** (Submission 2, entry #41: teacher line, commit a1194a8, weights
  eb4a01b). It is a scripted controller fed by our own perception, not a learned policy.
- **The controller is close to solved on true state.** On the event engine (f864e36) it scores 120/120 on the
  public seeds and 311/312 (93.1 pts) on 312 hidden-like stand-in episodes.
- **Perception is the gap.** On the same 312 hidden-like episodes, the camera path scores 201/312 (59.9 pts),
  about 33 points per episode below true state. Hidden tasks carry 75% of the score, so this is the biggest lever.
- **The newest engine adds an always-on safety box.** It ends a repetition on a speed or workspace violation.
  On it, the current main stops even on true state (7/12, 5 protective stops). Alex's safety governor (branch
  `34-safety-box`) and Tejas's two stop-gaps address this. Nothing should be submitted until it lands.
- **Fixed in the last hour:** a 5 mm fixture error that came in with the 157.5° tool mount (PR #36). It was the
  "5 to 7 mm x offset" stalling nuts on the pocket rim.

## 2. What the judges run

Six tasks × four repetitions: two public tasks (`bolt_to_tray`, `bolt_and_nut_to_fixture`), then four hidden ones
under anonymous ids. Hidden tasks weigh 1.5 each, so they carry 75% of the total.

- **A repetition** ends on success, after 1,200 steps (60 s), when its 90 s `/act` budget runs out, or, since
  the latest pack, on a protective stop.
- **A completed task** scores 70 + precision × (5 + speed bonus). An unfinished one earns under 15 in partial
  credit. A decoy or extra part in a seat zeroes the repetition.
- **Inputs:** three 640×360 cameras (wrist and two tripods), an instruction, three goal views of the finished
  scene, and proprioception in the robot base frame.
- **Outputs:** joint deltas of up to 0.05 rad per joint per 50 ms step, in chunks of 1 to 16.

The top three teams by simulation score run their entry unchanged on the real UR12e tomorrow. There is also a
judges' prize for the most impressive architecture, given after a pitch.

## 3. Our pipeline

```
3 cameras + instruction + goal views + proprio
        │
        ▼
Perception (rc/perception/fastener_source.py + submission/fastener_v3/vlm_local/classical)
  • YOLO11s-pose detector (14 part/fixture classes, 6 keypoints), trained on simulator renders of the event
    cell. det_real_v3: box mAP50-95 0.914, pose 0.546
  • Fixture pose from the detector's seat keypoints in the step-0 wrist view (the wrist camera pose is exact
    from the joint readings), rigid fit to the known seat layout
  • Parts triangulated from the two tripods; wrist re-looks on the teacher's hints (hover, verify, release)
    re-measure a part from close range; lying-bolt length and flat-nut size re-measured there
        │  FastenerState (parts with pose and size, seats, fixture, goals), in the observation frame
        ▼
Planner (rc/planner/fastener_planner.py): instruction → ordered goals, grounded on the parts seen.
  Sizes, relative sizes, counts, position words, stacking (washer over a hole, bolt through it, washer on a
  standing bolt), standing in the tray, decoys left alone. 61/61 paraphrases; 280/280 on engine goals
        │
        ▼
Teacher / controller (rc/oracle/fastener_teacher.py → submission/teacher/ghost): skills per goal kind
  (lying, standing and leaning bolts; flat and on-edge nuts; washers; holes, pockets, tray, stacking), grasp
  checks by touch, re-grasp and recovery, compliant insertion, pure-NumPy UR12e kinematics with the 157.5°
  tool mount
        │
        ▼
joint deltas (≤ 0.05 rad/step), gripper command
```

There is no network call and no learned policy in the loop. The only learned model is the detector. That keeps
the real-arm final predictable, and it is how the organisers' own reference policy is built too: a Qwen3-VL
planner over classical vision and IK.

## 4. Results

| Engine | Path | Tasks | Result | Source |
|---|---|---|---|---|
| f864e36 | true state | public seeds 100-159 | **120/120**: tray 108.4 pts, b&n 85.1 pts, 388 steps | Tejas, PR #9 |
| f864e36 | true state | 26 stand-ins × seeds 0-7 | 205/208, 89.8 pts | Tejas, PR #10 |
| f864e36 | true state | hidden-like, 26 tasks × seeds 500-511 | **311/312, 93.1 pts** | Alex, Modal |
| f864e36 | cameras | hidden-like, same 312 | **201/312, 59.9 pts** | Alex, Modal |
| f864e36 | cameras | public seeds 100-111 (Submission 2 build) | 24/24, tray 107.6 pts | Tejas |
| leaderboard | judged | 6 tasks × 4 reps | **54.64, 2nd** | EngineExchange, entry #41 |
| 60b22ac (a4979fc) | true state | public seeds 100-105 | 7/12, **5 protective stops** | Tejas |
| 60b22ac | cameras | public seeds 300-323 | tray 14/24 (62.8), b&n 12/24 (42.0); most misses are stops | Tejas |

Perception on the latest engine (60b22ac, det_real_v3, seeds 0-19), after PR #36:

- **Fixture:** 1.6 mm median (max 3.8), yaw 0.8°; the worst seat on held-out seeds is 1.8 mm.
- **Parts at step 0:** 1-7 mm; sizes right for every bolt and every M24/M30 nut; one clutter washer missed in 20
  scenes.
- **The weak points:** leaning bolts are often classed as lying; on-edge nuts are slightly worse (7 mm); M20
  nuts are sometimes read as M16.

**Why 54.64 and not ~90:** the public tasks score well on the camera path, so the hidden tasks are where points
go. The judged run shows only per-task totals, but the hidden-like stand-ins match the leaderboard picture:
perception errors cost goals on multi-part, leaning, on-edge and stacked scenes, and bolt_and_nut precision
(Q ≈ 0.45 to 0.5) costs about 10 points per success.

## 5. What changed today (engine timeline)

| Time | Pack | What changed | What it broke, and the fix |
|---|---|---|---|
| 09:59 | 8eda78f (GitHub) | real cell: grey PLA, cyan fixture at −90°, base frame, 0.05 rad steps, three goal views, decoys | sim adapter, frames and teacher constants (PR #8); local tests had stretched images to 640×480 since 26 Nov (fixed) |
| ~11:12 | f864e36 (venue zip) | gripper, bracket and wrist camera turned 157.5° about the tool axis | kinematics (PRs #9, #13); detector retrained (det_real_v2, v3) |
| ~15:00 | a4979fc → 60b22ac (public) | always-on safety box: joint origins inside base-frame planes, J1 within ±90° of home, J3 in [−160°, −30°], flange speed ≤ 0.6 m/s; goal pictures taken from HOME | protective stops on washer transits (speed) and after bolt release (y = 0.45 plane); fix in progress |

The organisers say previous submissions are re-run on the new engine. Our 54.64 may therefore drop until the
governor lands.

## 6. Who is doing what

| Area | Owner | Now | Open PRs |
|---|---|---|---|
| Teacher, skills, precision | Tejas (+ delegates) | b&n precision (nut Q 0.41-0.53), touch-centring in pockets and bores, 1200-step misses, hidden-pack timeouts; flange-speed cap and straight-up bolt release as stop-gaps | #17 (touch size check, real-arm gripper fix), #20 (perturbation and stress layer) |
| Safety governor, eval at scale, tuning | Alex | Jacobian flange-speed cap with ~15% margin, box/J1/J3 checks on waypoints; hidden-like evals on Modal; CMA-ES of TeacherConfig on train tasks; in-hand pose estimate and seat refinement | branch `34-safety-box` |
| Hidden-like stand-ins v4 | Tejas | `tools/gen_standins.py`: 54 seedable tasks from the public kit and schema, engine-checked | branch `hidden-standins-v4` |
| Perception | Sam (covered by Ian's Claude) | fixture fix (#36); next: the 33-pt camera gap on hidden-like tasks | **#36** |
| Data and learned policies (side bet) | Ian's Devin | reproducible corpus driver (#22), importer with teacher labels (#26), policy specs on Modal (#29), pi0.5 packaging (#24); corpus on hold until the governor | #27, #28, #29 |
| Training infrastructure | Ian's Claude / Devin | portal → Modal training queue (#11, #21); detector trains in about 15 min on an H100 | none |

Compute: four Modal workspaces with about $530 each. Ian's runs the portal training queue. Tejas's and Alex's
run evaluations and the corpus.

## 7. Where the points are, ranked

1. **Perception on hidden-like scenes (about +33 pts per affected repetition).** Work it out per failure mode on
   Alex's 312-episode set:
   - leaning bolts classed as lying;
   - on-edge nuts;
   - parts the gripper occludes after a regrasp;
   - stacked parts (washer on a bolt) seen as one;
   - clutter of the same shape near targets.

   Then retrain the detector on the failure scenes (the generator writes perfect labels) and add a pose
   classifier check from the wrist view. PR #36 removes a systematic 5 mm fixture error from every repetition;
   measure its effect first.
2. **Safety box (without it, every stop zeroes a repetition).** The governor is the gate for the next
   submission. Two failure types:
   - **speed:** washer transits at 0.60-0.61 m/s; fix with a margin;
   - **workspace:** a joint origin crossing y = 0.45 after bolt release; fix with waypoint checks and a
     straight-up retreat.
3. **bolt_and_nut precision (Q ≈ 0.45 to 0.5, about +10 pts per success).** Centre the part in its seat before
   release: Tejas's touch-centring, Alex's seat refinement, and the `PLACE_PRE` perception hook, which is still
   a no-op today.
4. **Speed bonus.** The 0.05 rad limit made motions long, and multi-part tasks run close to 1,200 steps. Faster
   transits must now stay under the 0.6 m/s flange cap, so this trades against item 2.
5. **Learned-policy side bet.** pi0.5 or SmolVLA trained on the teacher corpus. It is worth it only if it beats
   the teacher on hidden-like tasks, which no run has shown yet. Keep it off the submission path until it does.

## 8. Risks

- **Engine churn.** The organisers changed the engine three times today. Every change so far broke something
  silent (stretched images, frames, mount rotation, rim biases, safety). Keep one truth and one camera smoke
  test per engine bump, and check the numbers before anyone builds a submission.
- **Rules.** The site FAQ bans private datasets and policies trained before the event. Our detectors entered
  since noon start from the organisers' public weights and today's data (det_real_v2 and later). Keep it that
  way, and say openly that the code predates the event if asked, as the team agreed.
- **Submission hygiene.** One commit per entry, sanitised, built by the script, pushed by Tejas after a review.
  No secrets, hosts or paths in the public repos.
- **Real-arm final.** Our detector sees real tripod frames well (fixture 0.88-0.98 confidence on the organisers'
  real dataset) but misses nuts and most parts in the real wrist view. If we finish top three, it needs real
  images. The organisers' 93-episode real dataset (MIT) can provide pseudo-labelled frames.

## 9. Plan to the cutoff (suggested)

| When | What | Gate |
|---|---|---|
| Today, by 18:00 | merge PR #36; land the safety governor; camera path on 60b22ac, public 100-123 plus Alex's hidden-like set | zero protective stops on true state; camera path ≥ Submission 2 on public |
| Today, by 19:00 (venue closes) | Submission 3 = governor + #36 + det_real_v3 + Tejas's precision work | beats 54.64 on the judged-like run; selftest ALL PASS |
| Overnight (Modal) | detector v4 on hidden-like failure scenes; CMA-ES of TeacherConfig on train tasks; perception failure analysis on 312 episodes | held-out improvement only |
| Sunday morning | one submission per hour from about 09:00, each a measured improvement; freeze at 12:00 | best score counts, so try, but never submit untested |
| Sunday after 12:30 | pitch: the architecture (section 3), the engineering story (section 5) and the numbers (section 4) | for the architecture prize |

**Decisions for Ian:**

1. Approve Submission 3's gate: the governor plus #36, entered only after the camera path on 60b22ac beats our
   current entry.
2. Keep the learned policy as a side bet off the submission path, or set a deadline to promote it if it wins
   on hidden-like evals.
3. Whether to spend overnight Modal credit on a perception push: detector v4 plus failure-mode labels, about
   $30 to $50.
