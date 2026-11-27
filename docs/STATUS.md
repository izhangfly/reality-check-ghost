# GHOST status, Thursday 26 Nov (before the event)

Everything below was measured on our own stand-in simulator (MockCell) and a 16 GB laptop. It tests the pipeline,
not the final model. Numbers are successes out of unseen layouts (seeds the model never trained on).

## Built and verified

| Piece | State |
|---|---|
| Judged policy package | Passes the organisers' self-check; served over HTTP, answers retries identically, 135 ms median |
| Stand-in simulator, 11 tasks | Done; scripted expert solves 20 of 20 on every task |
| Official-engine adapter | Sim truth derived from any MuJoCo scene; expert 55 of 55 through it on a fake engine. Real API unverified |
| Data factory | Parallel (2 workers = 2x on the laptop), resumable, can generate from the official engine (`--env`) |
| GHOST painting with SAM 3 | Works live in the policy; 62 perception tests |
| Training (ACT, SmolVLA, π0.5 configs) | ACT trained end to end; SmolVLA only on toy data; π0.5 never (needs cloud GPUs and the gated tokenizer) |
| Correction loop, forecaster, portal job queue | All run end to end |
| Overnight runner (`tools/overnight.sh`) | Unattended loop of demos, correction round, train, eval, promote. Survived a forced crash, resuming at the failed step. Stops at a deadline, a STOP file or the disk floor. Live report on the portal |
| Portal | Every function on the command line for agents: `docs/PORTAL_CLI.md` |

## What the rehearsal measured (cup lift, ACT, laptop)

| Experiment | Result |
|---|---|
| 60 vs 199 demos | 1/20 vs **7/20**: data volume is the first lever |
| Painted vs raw views, same 199 demos | **7/20 vs 0/20**: painting is what makes it work |
| Painting at test time | exact masks 4/10, **SAM 3 3/10**, colour segmenter 0/20 |
| One correction round (30 episodes) | no gain (0/10 vs 1/10 control) |
| Heavier camera randomisation | forecast 15% to 25%, camera shift 3/16 to 6/16, field of view 4/16 to 1/16: within noise |
| Reality-gap forecast | painted model holds 4/20 with every perturbation on; raw 0/20 |

**Why these are far below the organisers' 0.95.** Their 0.95 came from a hand-written script (colour blobs, a camera
calibration, inverse kinematics), not a learned model. Their learned ACT "lost the grasp as soon as the arm left the
demo states". Our comparable number is the scripted expert: 20 of 20. Our 35% is a 52-million-parameter ACT trained
for 16 minutes (about 2.5 passes over 199 demos of one task). Their lift ACT trained 54,000 steps; we did 3,000.
The final model will be a pretrained vision-language-action model (SmolVLA or π0.5) with thousands of demos
per task on cloud GPUs.

## Assumptions that did not hold

1. One correction round on a weak student helps. It didn't. The student has to reach the object first.
2. A cheap colour segmenter is a fallback for SAM 3. It isn't: 0/20, and 1/20 even when it paints the training views too.
3. Higher resolution fixes SAM 3's misses. It didn't. The fix was finding the target in any camera, not just overhead.
4. The scripted "find and move" policy is a ready Plan B. It isn't yet: after calibration its gripper-height model is
   off and it pushes the cup down (0/20). Fixable, but not fixed.
5. Our first evaluations were fair. They weren't: they hid the ghost overlay the model trained with. Fixed.
6. Four parallel data workers fit on the laptop. They don't (one was killed for memory). Use two.

## Pipeline now

**Still doing:** GHOST painting with SAM 3 · scripted expert and parallel factory, with data volume first ·
pretrained backbone (SmolVLA; π0.5 if the tokenizer can ship) · adaptive action chunking · reality-gap forecast to
pick the real-arm model · correction rounds, but only after the student reliably reaches the object ·
camera randomisation (cheap, keep).

**Dropped:** the colour-segmenter fallback · API vision-language models for parsing instructions (no internet in the
container) · reverse-video SAM fine-tuning · correction rounds from the start · ACT as the final model (it stays for
quick experiments).

**Stretch only:** RECAP quality tags, the DICE-RL residual head, a local vision-language grounder.

## Bottlenecks

| Bottleneck | When it clears |
|---|---|
| Compute (data and training) | Saturday: GB10 + Modal credits |
| Official engine API: the adapter's names are guesses | First 30–60 min on Saturday |
| **SAM 3 speed in the judged container vs the 60 s episode budget** (laptop: 8 s per full pass, 90–180 s per episode) | First measurement on the GB10 |
| Expert kinematics for the UR12e + 2F-140 | Adapter uses the engine's own model; check the expert reaches 9/10 |
| Organiser answers (INTEL questions 3, 4, 9, 10) | Kick-off |

**Blocked on the organisers:**
- Q3: are scripted or IK parts allowed in the policy? This decides Plan B and the hybrid below.
- Q4: weights size limit, and can SAM 3 and the PaliGemma tokenizer ship in `/weights`?
- Q9: is pre-event code allowed?
- Q10: does the policy container get the GPU during judging?

## Saturday morning order

1. Point `RC_ENGINE` at the official repo and fix the adapter names. The adapter tests must pass, and the expert
   must reach 9/10 per task.
2. Time SAM 3 on the GB10: one full pass, and a whole episode against 60 s. Bench it on official renders.
3. Factory at scale on the GB10 (`--workers` sized to memory), at least 200 demos per task, painted with SAM 3.
4. First SmolVLA run on Modal, then submit (G0). π0.5 if the tokenizer question is settled.

## New ideas worth trying (from the news radar), in order

1. **Pretrained VLA, trained longer.** The BEHAVIOR 2026 winners' main lesson was that models were undertrained.
   Biggest expected jump over our ACT. Already planned.
2. **Scripted reach + learned grasp (hybrid).** Our failures are in the approach, and scripts approach well. If Q3
   allows it: inverse kinematics to the pre-grasp pose from SAM 3 masks, then the learned policy near contact.
   This is in the spirit of DICE-RL (a residual on a fixed base), but the base is a script. Needs the geom height bug fixed.
3. **Agent-written experts for hidden tasks** (RAPID, AdaRSI). The adapter is ready, so coding agents can write an
   expert for a newly revealed task in minutes.
4. **A small local vision-language grounder** (LFM3-VL-2B) as a third route for picking the target. Text prompts
   alone pick the right object only 33% of the time on sim objects. Only if SAM 3 leaves time in the budget.
5. **πR² reactive chunking** if the final model is a flow model: new observations can enter mid-chunk.
6. **S² sensorimotor alignment**: a training-free score for ranking checkpoints, alongside the forecaster.
7. **DICE-RL residual head** (the challenge designer's own method): stretch goal, only on a working base.

Not worth it here: world-action models (latency), language-reasoning RL (too slow for 20 Hz), audio, real-to-sim
scene builders (no real-cell access before the final).

## Thursday night results (Mac, cup lift unless noted)

| Experiment | Result | Decision |
|---|---|---|
| Wrist camera: none, raw, or painted (3,000 steps, held-out seeds 50–109, every model scored once) | No wrist: **37, 9, 6, 0** of 60 (four models). Raw wrist: **16, 6**. Painted wrist: **3, 11**. On the same dataset (`lift_v2w`), painted 3 and 11 vs none 6 and 0 | **No measured difference**: the spread between training runs is larger than any gap between the options. Default stays without the raw wrist (the one view painting can't make look real); painted wrist stays off (no gain, and SAM 3 would run on the wrist every call) |
| Same recipe, six training runs (3,000 steps, about 2.5 epochs) | 37/60 for one model; the other five 0–11/60. Re-scoring the 37/60 model with today's code gives the same 11 seeds out of 50–69, so the evaluation is deterministic and nothing regressed | **One run in six was good.** Saturday: ≥ 3 seeds per recipe, pick on one set of layouts, confirm on another. The 37/60 model was picked on 50–69 (11/20) and held on 70–109 (26/40). Longer training (9,000 steps) is being tested |
| Train longer: same recipe to 9,000 steps, two seeds, every 1,000-step checkpoint scored (7k and 8k lost when the SD card was removed) | Seed 1000 at 3k/4k/5k/6k/9k: **37, 15, 12, 30, 20** of 60. Seed 2026: **9, 8, 13, 25, 11**. The 3k checkpoints reproduce the separate 3k runs exactly, so training is deterministic. Loss falls steadily (0.83 at 3k, 0.29 at 5k, 0.15 at 9k) | **Success jumps by 2–3× between neighbouring checkpoints**, so no step count is a safe recipe. Both seeds happened to peak at 6k, but 4k and 5k were poor for both. Saturday: save every 1,000 steps, score every checkpoint on a selection set, keep the best, confirm on fresh layouts |
| Any camera missing at test time | 0/20 (10% camera dropout in training: 1/20) | Train on exactly the real cell's cameras (INTEL Q1) |
| Re-plan every 4 / every 2 steps | 5/20, 4/20 vs 7/20 | Keep adaptive batch length |
| Image augmentation (colour jitter + affine) | 5/20 clean; no gain under camera or lighting changes | Off by default |
| Augmentation + camera dropout + state noise together | 5/20; forecast lower | Off by default; state noise stays available |
| Supervised object-centric residual | 0/20, even joints-only at 0.01 rad | Parked: needs RL or grasp-only gating |
| Scripted find-and-move, after three calibration fixes | **46/50** on the 5 cup tasks with sim masks; 25/50 with the colour segmenter | Plan B / first submission if scripted parts are allowed |
| Same, with SAM 3 and the side-camera fallback | **10/15**: lift 5/5 (was 3/5), tip 4/5, place 1/5; 42 s per episode on the laptop | Place is the gap; `tools/diag_geom_place.py` queued |
