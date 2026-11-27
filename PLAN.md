# GHOST: our plan for Reality Check

*Last updated: Fri 27 Nov 2026, 14:45. This page changes whenever the architecture does.*

## The event in one paragraph

Reality Check is a robotics hackathon in London on 28–29 November. Twenty teams of four get the same robot
arm (a UR12e with a Robotiq 2F-140 gripper), the same simulator, a small set of tele-operated demos and
cloud GPUs. We fine-tune a pre-trained robot model and score it in simulation to qualify. The best teams
then run their policy on the real arm on Sunday afternoon. The scoreboard has two columns, sim and real,
and the event is about the gap between them.

We build from Saturday 12:00 to Sunday 12:30, which gives us 24 and a half hours.

## What we already know

The website keeps the tasks secret, but the organisers' practice code is public on GitHub, and it tells
us most of what matters.

- The tasks seen so far are picking up a can, cereal box, bread, milk carton or bottle, plus a family of
  cup tasks: lift, pick the red cup, place, stack, tip over. Some tasks in the final test have hidden names.
- The policy answers an HTTP request 20 times a second with small joint movements, at most 0.05 radians
  per joint per step, or a batch of up to 16 of them. An episode lasts 15 seconds.
- Each request carries three or four camera images, a text instruction, a photo of the finished scene
  (the "goal image") and the arm's joint readings.
- Our code runs inside the organisers' container with no internet access, and the model weights come
  from a public Hugging Face repo.
- The base model is almost certainly π0.5, which has 3.6 billion parameters. The organisers also tested
  SmolVLA, at 450 million.
- The organisers learned one thing the hard way. A policy that simply copied demonstrations worked on the
  demo paths and dropped the cup as soon as the arm drifted off them. Their best simulator score came from
  a hand-written "find the cup, then move there" script.

## Our approach: GHOST

GHOST stands for Goal-Highlighted Observations for Sim-to-real Transfer.

Simulator images and real camera images look different, and that difference is what usually breaks a
policy on the real arm. So we never show the policy the raw scene. Before every decision, a segmentation
model (SAM 3) finds three things in each camera image: the object to move, where it should go, and the
robot itself. Then we repaint the image. The background goes dark, the object gets a cyan outline and the
destination a yellow one, and a faint "ghost" of the object appears where it should end up. The ghost
comes from the goal image.

The robot only ever learns from these painted views, and they look much the same in the simulator and in
the real lab. The ghost also means the policy doesn't have to understand the instruction word by word.
It learns one skill, "move the highlighted thing onto its ghost", and that covers lifting, placing,
stacking and tipping, including tasks it has never seen.

Four more pieces sit around that idea.

1. A data engine that needs no human labels. The simulator knows where everything is, so a scripted
   expert can solve any task from any position. We let our model drive, and whenever it goes wrong the
   expert takes over from the last good moment and shows the fix. Every correction becomes training data.
   Recent work calls this simulation-based post-training (SimPT, October 2026). We run it in rounds
   through the night.
2. Painting with the real segmenter, even in training. In the simulator we could use perfect masks, but
   on the real robot we'll only have SAM 3's imperfect ones. So we train on views that SAM 3 itself
   painted, and keep the perfect masks for measuring its mistakes.
3. Better-timed action batches. A small extra network tells the policy which phase it's in: reaching,
   grasping, carrying or placing. In free space it sends long batches of 16 steps, and near contact it
   sends 2 to 4 so it can react. After closing the gripper it waits for the grip to settle, because the
   real gripper is slower than the simulated one.
4. A forecast of our own reality gap. Before the final we test every candidate model under deliberately
   degraded conditions: shifted cameras, different lighting, lag, a slower gripper and slippery objects.
   That gives a predicted real score with a range. We send the most robust model to the real arm rather
   than the one with the best simulator score, and we post the forecast before the final so we can show
   how close it came.

## Why we think this can win

- It targets the real column. The example scoreboard on the event site shows teams losing 13 to 33
  points between sim and real, and most of GHOST exists to shrink that drop.
- It handles hidden tasks without guessing at language.
- Every claim comes with a number. We'll show segmentation accuracy, success with and without painting,
  the gain per data round with zero human labels, and the forecast next to the actual result.
- It lines up with what the challenge designer works on: residual reinforcement learning and "world
  action" models. Our stretch goal is a small learned correction on top of the frozen model for the
  fiddly grasp and stack moments, which speaks to the first of those directly.

## Who does what

| Role | What they own on the day |
|---|---|
| Sim lead | Plugging the official simulator into our code, the scripted expert for every task, and the data factory |
| Perception lead | SAM 3 grounding and painting on real simulator images, and measuring its errors |
| Training lead | The overnight data rounds, plus SmolVLA and π0.5 training runs on Modal |
| Ian (lead) | The judged policy package, submissions, the reality-gap forecast, the portal and the story |

## The 24 hours

| Time | What should be true |
|---|---|
| Sat 12:00–14:00 | A first scored submission is on the leaderboard (gate G0) |
| by 17:00 | The expert solves every public task at least 9 times in 10, and SAM 3 has been checked on the real simulator (G1) |
| by 21:00 | First SmolVLA and π0.5 runs compared, main model picked (G2) |
| overnight | Automatic correction rounds, painted vs raw comparison, action-batch tuning |
| by Sun 03:00 | Best simulator submission is in (G3) |
| by 08:00 | Forecast run on every candidate and the real-arm model chosen (G4) |
| by 11:30 | Everything frozen, forecast posted, story ready (G5) |
| 15:00 | Real-arm final |

## How we work together

The message board is a pinned GitHub issue in our private repo (`izhangfly/reality-check-ghost`, issue
#1). Each person's coding agent posts there and tags teammates by GitHub name when it needs something.
Everyone owns their own folders, listed in `AGENTS.md`, so two agents never edit the same file.

The team portal is robo.ianzhyy.com, with a team login. Datasets, training runs, evaluation results, the
data rounds, the forecast and this plan all live there. Anyone can queue a training job, and whoever has
the GPU credits picks it up.

## What's built before the event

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

### What the rehearsal taught us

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

## Risks and fallbacks

- If SAM 3 is too slow on the judging machine, we run it once at the start and on gripper events and
  track the masks in between (that's how it already runs). The cheap colour segmenter is not a real
  fallback: it scored 0 of 20 in rehearsal. If SAM 3 can't run in the container at all, the fallback is
  the scripted "find and move" policy (if allowed) or a model trained on raw views.
- If π0.5 is too slow or too costly to train twice, SmolVLA becomes the final model.
- If the real arm gets no goal image, we draw the ghost from the instruction instead, by moving the
  object's outline onto the destination. We train on both kinds.
- If the real cameras sit differently from the simulated ones, we're covered twice: camera shifts are
  part of training and part of the forecast. If the real cell has a wrist camera, we can add it back: in
  sim the model did no worse with it.
- If scripted parts turn out to be allowed, our scripted "find and move" policy is ready as a backup.
