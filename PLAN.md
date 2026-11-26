# GHOST: our plan for Reality Check

*Last updated: Thu 26 Nov 2026, 02:40. This page changes whenever the architecture does.*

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
| Stand-in simulator (MuJoCo, arm, gripper, all task families, 4 cameras, goal images) | in progress |
| Scripted expert and data factory | in progress |
| GHOST perception with SAM 3 | in progress |
| Judged policy package, local practice runner, submission export | in progress |
| Team portal | in progress |
| Training, data rounds, forecast | next |

## Risks and fallbacks

- If SAM 3 is too slow on the judging machine, we run it once at the start and on gripper events and
  track the masks in between. A cheap colour-based segmenter is the last resort.
- If π0.5 is too slow or too costly to train twice, SmolVLA becomes the final model.
- If the real arm gets no goal image, we draw the ghost from the instruction instead, by moving the
  object's outline onto the destination. We train on both kinds.
- If the real cameras sit differently from the simulated ones, we're covered twice: camera shifts are
  part of training and part of the forecast, and the wrist camera, which sees the object close up, stays
  unpainted.
- If scripted parts turn out to be allowed, our scripted "find and move" policy is ready as a backup.
