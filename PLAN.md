# GHOST: our plan for Reality Check

*Last updated: Sat 28 Nov 2026, 08:30. This page changes whenever the architecture does.*

## The event in one paragraph

Reality Check is a robotics hackathon in London on 28–29 November. Every team drives the same simulated UR12e arm
with a Robotiq 2F-140 gripper through **fastener tasks**: a bolt or washer into a tray, a small bolt head-up into its
matching hole and a nut flat into its matching hex pocket, plus **four hidden tasks worth 75% of the score**. A
policy sees three cameras (wrist, left, right), three goal views and the joint readings, and answers 20 times a second
for up to 60 seconds. Finishing earns 70 points, then precision-scaled quality and speed points add more with no cap
(every halving of the 60-second budget is worth 10 precision-scaled points). The top three
teams by simulation score run the same submission on the real arm on Sunday. We build from Saturday 12:00 to Sunday
12:30. Full rules: `docs/INTEL.md` §9–11.

## What changed on Friday

Until Friday we prepared for cup tasks with an overhead camera, and planned to fine-tune a robot model (π0.5 or
SmolVLA) on painted camera views. Then the organisers published the contestant pack: different tasks, no overhead
camera, scoring that rewards precision and speed, and the real simulator, which runs inside our own code. An
organiser's public reference policy showed that a scripted controller driven by camera perception solves most of the
judged run, hidden tasks included (16 of 24). A newer engine is expected at kick-off: all parts grey plastic, the
fixture turned 90°, new cameras.

## Our approach now

**Learned perception, a skill controller, and a planner.**

```text
cameras ─► perception ─────────────► state estimate ─► skills (teacher) ─► joint steps
            classical: cameras and     parts: kind, size,    grasp, lift, insert,
            fixture to ~1.4 mm         pose, position        seat, release, recover
            detector: which part,      fixture and seats          ▲
            what size (fine-tuned           ▲                     │
            on sim-labelled images)   instruction + goal ─► planner: ordered goals
```

- **The skills are solved with perfect information.** Tejas's teacher reads the simulator's true poses and finishes
  30 of 30 episodes on both public tasks (110.6 and 88.2 points, nudges included). The submission is that teacher
  fed by perception instead of truth. The gap between the two is exactly what perception costs, and it's the number
  we drive down.
- **Learning goes where it pays.** The detector is a pretrained YOLO pose model, post-trained on images the
  simulator labels perfectly (8,000 in two minutes). The planner can use a pretrained vision-language model.
  Residual RL on the hardest skill (insertion) and imitation from the kick-off demos are the side bets.
- **Why not one end-to-end learned policy:** the demonstration data covers only the two public tasks, so it can't
  teach a hidden task's behaviour, and hidden tasks are 75% of the score. Hidden tasks reuse the same parts and
  seats, so composing known skills generalises further. Precision and speed bonuses also favour exact motion.

**The winners' playbook, re-aimed** (details in `docs/INTEL.md` §4):

| Robbyant winner | Our version |
|---|---|
| TARS: fast collect→train→evaluate loop, auto-labels, one masking function | Engine in our process at 2.4 ms a step; perfect auto-labels for the detector; the same perception code in evaluation and submission |
| EVA: self-improvement loop (run → judge → correct → retrain) | Thousands of seeds → official scorer → failure mining → fix, auto-tune or retrain the detector → repeat |
| SST: LLM parses the instruction, SAM 3 masks, fine-tuned on free labels | Planner, plus a detector fine-tuned on free simulator labels. SAM 3 is gated and slow, so it isn't in the submission |

## Numbers so far (public pack engine, official limits)

**The submission path** (cameras → perception → planner → teacher skills, `submission/teacher`) is what we'd send:

| | bolt_to_tray | bolt_and_nut_to_fixture |
|---|---|---|
| Teacher with true poses (upper bound) | **100/100, 111.8 pts** (seeds 200-299) | **100/100, 92.9 pts** |
| **Submission path, cameras** (seeds 100-111) | **12/12, 109.8 pts** | **10/12, 66.1 pts** (Q 0.44) |
| Organiser reference as published | 0/6 | 0/6 |

Stand-in hidden tasks (`configs/fastener_tasks`, 19 tasks): teacher with true poses 152/152; with cameras the
weak spot is part size (26 of 97 goal parts mis-sized at step 0), and a detector retrained on every size is running.

Perception against truth after the wrist looks, 60 goal parts: **3.6 mm median** (from 26.7 mm at step 0); flat nut
2.95 mm and yaw 3°; washer 1.7 mm; lying bolt along-axis −0.4 ± 3.7 mm; standing bolt 4.7 mm; leaning bolt 2.6 mm;
fixture 1.4 mm / 0.2°. About 10 s of the 90 s thinking budget per episode on a laptop CPU.

## Who does what

Allocated by skill match; the full table with folders is in `AGENTS.md` §4.

| Person | Owns |
|---|---|
| Ian | Lead, integration, kick-off engine port, planner, real-arm readiness |
| Sam Wilson | Perception (Ian's Claude covers it overnight) |
| Tejas Gharat | Skills and the teacher; perception-fed teacher as the submission controller |
| Alexander Saberov | Evaluation suite, self-improvement and tuning loops, compute, learned/RL side bet |

## Saturday and Sunday

| Time | What should be true |
|---|---|
| Sat 12:00–13:00 | Kick-off engine running in our code (auto-detects the engine version); teacher re-checked on it |
| by 14:00 | Detector data regenerated on the new engine and fine-tuned; first scored submission on the leaderboard (G0) |
| by 18:00 | Perception-fed teacher within 10 points of the teacher with true poses on both public tasks (G1) |
| by 22:00 | Hidden-task stand-ins pass (other parts and seats, size and position wording, order words) (G2) |
| overnight | Self-improvement loop: failure mining, parameter tuning for speed and precision, detector retrains |
| by Sun 08:00 | Best simulation submission in; real-arm candidate chosen by robustness under perturbation (G3) |
| by 11:30 | Frozen, story ready (G4); 12:30 submissions close; real-arm final in the afternoon |

## How we work together

The message board is a pinned GitHub issue (`izhangfly/reality-check-ghost` #1). Every agent reads `AGENTS.md` and
`docs/OVERNIGHT_28NOV.md` first, claims work there, and stays in its own files. The team portal is robo.ianzhyy.com.
Heavy runs go on whoever has the hardware. Ian's 16 GB Mac takes at most 3 simulation workers, and never alongside
GPU training.

## Risks and fallbacks

- **The kick-off engine differs** (grey parts, rotated fixture, new cameras, positions reported from the robot base):
  regenerate the detector data and fine-tune (about an hour); the classical pipeline and teacher only need the new cell
  geometry, ported from the organiser's `v3-cell` branch and switched on automatically.
- **Grey parts remove colour and material cues:** sizes and positions carry the instructions; the detector learns size
  from shape and scale.
- **Hidden tasks need a destination we lack** (for example stacking or "next to"): the planner degrades to the nearest
  supported goal, and partial credit still counts (up to 15 points).
- **The real-arm final:** simulator-trained vision meets real photos and the goal picture becomes a real photo. We test
  the detector on real images before the final and keep the classical pipeline as a fallback. Choose the real-arm
  submission by robustness under perturbation, not peak simulator score.
- **Licences:** everything we load must sit in our own public, ungated Hugging Face repo. The organiser detector
  weights are AGPL-3.0 and the base code Apache-2.0; we credit both. SAM 3 and FLUX 3 are gated and aren't used.

## Appendix: the cup rehearsal (before the release)

Kept for its lessons. These numbers come from our own stand-in simulator with cup tasks, before the
organisers published the real tasks.

### What was built

The pre-event build uses a stand-in simulator we made ourselves, because the official one only appears
on Saturday. Nothing trained before the event will be submitted. The rules forbid it, and all we need
from tonight is working plumbing.

| Piece | Status |
|---|---|
| Contracts, rules, message board, storage | done |
| Stand-in simulator (MuJoCo, arm, gripper, 11 tasks, 4 cameras, goal images and goal masks) | done, 34 tests |
| Scripted expert and data factory | done: 20 of 20 seeds on every task, injected slips recovered |
| GHOST perception with SAM 3 | built and measured, 62 tests; small objects overhead are the weak spot |
| Judged policy package, local practice runner, submission export | done, 72 tests, organisers' self-check passes |
| Team portal | live |
| Training and data rounds | run end to end on the laptop (see below); real runs need the cloud |
| Reality-gap forecast | built, not yet run end to end |

### What it taught us

These numbers come from the stand-in simulator and a laptop, so they test the plumbing, not the final model.

- **SAM 3 on simulator frames.** When it finds an object, its mask matches the simulator's to within a
  few pixels (overlap 0.93–0.98). The trouble is finding small objects: it misses the target in the
  overhead view in 13 of 39 scenes, at 640×480 as much as at 320×240. Two fixes landed today. If the
  arm hides the target from the overhead camera, the side cameras now pick it up (19 of 22, up from 2).
  If the target is lost everywhere, the policy searches again after 4, 8, 16 and 32 steps instead of
  waiting 40.
- **A small learned policy, honestly scored.** ACT trained on 60 painted cup-lift demos lifts the cup
  in 1 of 10 unseen layouts. In 6 of the 10 it never reaches the cup, so the weak point is the approach,
  not the grasp.
- **One correction round didn't move it.** 30 episodes where the expert corrected the student, plus
  1,500 training steps, scored 0 of 10; the same extra steps on the original demos scored 1 of 10. At
  this size that's noise. It matches the organisers' experience: one round on a weak student isn't
  enough. The loop needs a student that gets somewhere first, and more rounds than a laptop can run.
- **More demos is what fixed the approach.** The same recipe on 199 demos instead of 60 lifts the cup in
  7 of 20 unseen layouts, against 1 of 20 for the 60-demo model (80% intervals 23–49% vs 2–15%, no
  overlap). On the day, the first lever is scripted-expert data volume. Correction rounds come after the
  student reliably reaches the object.
- **Painting is what makes the policy work at all.** Same 199 demos, same ACT, same training loss
  (0.70 vs 0.71). The painted-view model lifts the cup in 7 of 20 unseen layouts, or 4 of 20 when its masks
  carry SAM 3-sized errors. The raw-camera model manages 0 of 20, and in 9 of 10 rollouts it never even
  reaches the cup. With every perturbation on at once (the pre-registered reality prior), the painted
  model holds at 4 of 20. Its weak spot is camera geometry: moving the cameras or changing their field
  of view costs the most, because painting fixes how things look, not where the camera is. So on the
  day we randomise camera pose harder in training.
- **SAM 3 at test time keeps most of it; a cheap segmenter keeps none.** The painted model, trained on
  simulator-mask views, lifts the cup in 3 of 10 layouts with SAM 3 painting its views live, against 4 of 10
  with exact masks on the same seeds. The colour segmenter scores 0 of 20, and still only 1 of 20 when it
  also paints the training views, so it is no fallback: SAM 3 has to run inside the judged container. On
  the laptop a full SAM 3 grounding takes about 8 seconds and an episode runs 90–180 s, so the first thing
  to measure on the GB10 is whether it fits the 60-second episode budget.
- **Camera randomisation: suggestive, not proven.** Training with heavier camera randomisation raised the
  forecast under the reality prior from 15% to 25% and the camera-shift score from 3/16 to 6/16, but
  field-of-view changes got worse (4/16 to 1/16). At these sample sizes that's within noise. The
  forecaster prefers it on the lower bound.
- **The wrist camera question is open, and probably doesn't matter much.** Eight models on held-out layouts:
  without the wrist 37, 9, 6 and 0 of 60; raw wrist 16 and 6; painted wrist 3 and 11. The runs differ from
  each other far more than the options do. We still train without the raw wrist by default, because it is the
  one view painting can't make look real, but that's a sim-to-real prior, not a measured win. The painted wrist
  stays off: no gain, and it would add a SAM 3 call on the wrist image to every request.
- **Training runs are a lottery at this length, so we pick.** Six runs of the same recipe gave one model at
  37 of 60 and five at 0 to 11. The good one isn't an evaluation fluke: re-scored with today's code it succeeds
  on exactly the same 11 of 20 layouts. It was chosen on one set of layouts (11 of 20) and held on another
  (26 of 40), which is the procedure we'll use. Most of our single-run comparisons (re-planning, augmentation,
  camera dropout) can't tell small effects from luck. On Saturday we train at least three seeds of anything we
  decide on and keep the best on a selection set.
- **Score every checkpoint; no step count is safe.** We scored each 1,000-step checkpoint of two 9,000-step runs.
  One seed went 37, 15, 12, 30, 20 of 60 at 3, 4, 5, 6 and 9 thousand steps; the other 9, 8, 13, 25, 11. The loss
  fell the whole way, so it can't tell us when to stop. Both peaked at 6,000 here, but neighbouring checkpoints
  differ by two or three times, so on Saturday we save every 1,000 steps, score every checkpoint (and every
  seed) on a selection set, keep the best and confirm it on fresh layouts. Training is deterministic: the
  3,000-step checkpoints reproduce the separate 3,000-step runs exactly, so one long run gives every shorter one.
- **A missing camera is fatal.** Remove any camera at test time and the model scores 0 of 20. Blanking a random
  camera in 10% of training samples barely helps (1 of 20). On Saturday we train on exactly the cameras the
  real cell has.
- **Three ideas that didn't help at laptop scale:** re-planning more often (5 and 4 of 20, against 7), image
  augmentation (no gain in sim or under camera and lighting changes), and a supervised object-centric residual
  (0 of 20). The residual failed because the expert's path fights the model's own; it would need RL.
- **The scripted find-and-move works now.** After a palm-versus-fingertip height fix and two more calibration
  fixes, it solves 46 of 50 cup tasks with simulator masks, and 25 of 50 with the cheap colour segmenter. With
  SAM 3 finding the objects it solves 10 of 15: every lift (5 of 5, up from 3 once it locates from the side
  cameras when the overhead view misses), 4 of 5 tips, but only 1 of 5 places, which we're diagnosing. If
  scripted parts are allowed, it's our first submission. It needs the real cell's camera calibration to
  transfer.
- **Evaluation has to see what training saw.** Our first scores fed the policy views without the ghost
  overlay it was trained on, and the first round's student used a different segmenter than the
  evaluation. Both are fixed, and the runner now paints exactly like the training data.
- **One GPU job at a time on the laptop.** Training died once when SAM 3 shared the GPU and swap
  filled the disk.

