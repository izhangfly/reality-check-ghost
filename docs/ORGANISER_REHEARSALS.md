# What the organisers tried before the event (from their public repos, 9–24 Nov)

Two organisers published rehearsal policies: Desmond Zee (`desmondzee`, designs the challenge) and Lucas Lim
(`lucasucal` on GitHub, `lucaslim` on Hugging Face). These are dress rehearsals of the submission flow, not
competition entries. Only one score was published.

| # | Repo (date) | What it is | Weights | Result |
|---|---|---|---|---|
| 1 | `desmondzee/reality-check-demo` (9 Nov), first commits | **ACT** behaviour cloning on scripted-oracle demos for the 5 cup tasks (overhead 128×128 image + 20-d proprio) | not published | "Matched the demos open-loop and lost the grasp as soon as the arm left those states" |
| 2 | same repo, `train/dagger.py` (9 Nov) | **One DAgger round**: roll the ACT (β = 0.5 mix with the oracle), label every visited state with the oracle, retrain | not published | No score published; superseded the same day |
| 3 | same repo, final (10 Nov) | **Scripted, no learning**: segment red/blue/green blobs in the overhead image, map pixels to the table with an affine fit (median residual ~1.5 mm), then follow the oracle's IK waypoints | `akoniti/reality-check-demo-act` = `affine.json` + `config.json` (`{"kind": "affine-blobs"}`); no network | **0.95 mean success**, seeds 0–19: lift 0.90, pick 0.95, place 0.95, stack 0.95, tip 1.00 |
| 4 | `lucasucal/rc-ur12e-cups-bc` (10 Nov) | Behaviour-cloned visuomotor policy, 8-step action chunks, overhead JPEG + proprio | `/weights/model.pt` (not public) | none |
| 5 | `lucasucal/rc-ur12e-lifts` (11 Nov) | **LeRobot ACT** for the 5 lift tasks (can, cereal, bread, milk, bottle), ResNet-18, temporal ensemble (`n_action_steps=1`, coeff 0.01), 6-D joint-delta actions, **trained from privileged expert demonstrations**, step 54,000 | `lucaslim/ur12e-lift-act` (MIT, public) | none |
| 6 | `lucasucal/rc-smolvla-example` (21 Nov) | SmolVLA adapter dress rehearsal for the pinned runtime | `lerobot/smolvla_base` (untrained) | none (contract test only) |
| 7 | `lucasucal/reality-check-organizer-pi05-test` (21 Nov) | π0.5 adapter scaffold; private, "cannot be submitted yet" because of the gated PaliGemma tokenizer | none | none |
| 8 | `lucasucal/policy-a` (22 Nov) | BC MLP on proprio + a 16×12 wrist thumbnail | `lucaslim/policy-a-weights` | none |
| 9 | `lucasucal/policy-b` (22 Nov) | Frozen CLIP on wrist image + goal image, tiny MLP head | `lucaslim/policy-b-weights` | none |
| 10 | `lucasucal/policy-c` (22 Nov) | SmolVLA, up to 3 views + instruction; ships the VLM tokenizer in `vlm/` so it loads offline | `lucaslim/policy-c-weights` (= smolvla_base, unchanged) | none |

## Their commands (from the READMEs)

```sh
# Desmond's demo: build the engine and the policy image on a DGX Spark, then practise
docker build -t rc-engine:dev engine/
docker build -t rc-demo-act /path/to/reality-check-demo
docker run -d --name rc-engine --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all -p 127.0.0.1:8090:8090 rc-engine:dev
docker run -d --name rc-policy -p 127.0.0.1:8080:8080 -v /path/to/runs/localizer:/weights:ro rc-demo-act
cd runner && uv run python -m rc_runner.practice --engine http://127.0.0.1:8090 --policy http://127.0.0.1:8080 --seeds 0-19
# Training side
uv run python collect_demos.py --seeds 0-19        # oracle demos, JPEG q90 round trip, 128x128
uv run python train_act.py ; uv run python dagger.py --beta 0.5 ; uv run python eval_cup.py --seeds 0
```

## What this tells us

1. Their best number came from **perception + IK, not learning**. A learned policy has to beat 0.95 in sim, so
   for the sim column a hybrid (Plan B) is a real option if the rules allow scripted parts.
2. **Plain BC on oracle demos fails closed-loop** (their words). They tried one DAgger round and then switched
   to scripting. GHOST's correction loop is the systematic version of the thing they abandoned after one round.
3. Their learned checkpoints are small (ACT, MLP, CLIP head) and use the **overhead camera only**. None used
   the goal image except policy-b, and none painted or masked the input.
4. **Packaging tricks to copy**: policy-c ships the VLM tokenizer inside the weights (`vlm/`), which is how
   π0.5's tokenizer could ship too. Lift-ACT uses joint-delta actions and a temporal ensemble.
