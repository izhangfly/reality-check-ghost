# FAQ: questions from Ian's notebook (26 Nov)

**Where is the portal passcode?**
In `~/reality-check-hack/.secrets/portal.env` on Ian's Mac, variable `ROBO_TEAM_PASSCODE` (the file also holds
one API token per teammate). Show it in your own terminal with `grep ROBO_TEAM_PASSCODE ~/reality-check-hack/.secrets/portal.env`.
To choose your own (signs everyone out):
`ssh hetzner`, then `cd /opt/robo-portal && sudo -u roboportal env ROBO_STATE_DIR=/var/lib/robo-portal venv/bin/python manage.py set-passcode`
and type the new passcode. Also update `ROBO_TEAM_PASSCODE` in the Mac's `.secrets/portal.env` so it stays the reference copy.

**π0.5 tokenizer?** π0.5 reads instructions through Google's PaliGemma tokenizer. Google gates PaliGemma on
Hugging Face: you must be logged in and accept the Gemma terms (usually approved instantly). The judged
container is offline and the organisers' model cache refuses gated models, so the tokenizer has to ride inside
our own `/weights` repo, as the organisers' policy-c already does for SmolVLA's tokenizer (`vlm/`). Whether
redistributing it is allowed is a question for kick-off. Fallbacks: (1) SmolVLA as the final model (ungated);
(2) because GHOST puts the task in the picture, prompts come from a small fixed set, so their token ids can be
precomputed and shipped as numbers instead of tokenizer files (idea, not built).

**"Why is the tokenizer gated? Just use SAM 3."** They do different jobs. The tokenizer turns the instruction
text into numbers for π0.5's language model; π0.5 can't run without it. SAM 3 finds objects in images; it
replaces the Qwen/DeepSeek step, not the tokenizer.

**No Qwen access. How do we get around it? Is the offline alternative good enough?** "No Qwen" only means no
*API*: the judged container has no internet. Small Qwen-VL models (e.g. Qwen3-VL-2B, Apache-2.0, ungated) could
run *inside* the container from `/weights` (transformers 5.22 is in the image). We don't need it yet:
- SAM 3 accepts text prompts directly ("red cup"), and a closed-vocabulary parser covers the known objects.
- Goal-image diff finds the target even when the words are unfamiliar.
The perception bench (SAM 3 vs simulator truth) decides: if the text route misses targets, we add local
Qwen-VL as a grounding fallback, run once per episode like TARS did (they spent 14.2 s once).

**SAM 3 gated as in needs login?** On Hugging Face, `facebook/sam3` needs a login plus a manual access request
that Meta approves, and some requests have been rejected. We use `ml-resources/sam3`, an ungated mirror with the
same files, and the SAM licence allows redistribution if the licence travels with it. In the judged container
SAM 3 loads from our `/weights` folder, so nobody logs in at run time.

**The organisers' own lesson: what exactly did they try?** See `docs/ORGANISER_REHEARSALS.md`. In short:
- ACT on oracle demos failed closed-loop, and one DAgger round was not enough.
- Their **0.95** came from a script: colour blobs, an affine map, then IK waypoints.
- Lucas also trained a lift-only ACT (54k steps) and packaged SmolVLA, an MLP and a CLIP head. No scores were published for those.

**Should we start training from desmondzee/reality-check-demo's weights?** No. That repo's "weights" are just
`affine.json` (a pixel-to-table calibration for the hand-written script). There is no network to fine-tune. The
only real learned checkpoint is Lucas's `lucaslim/ur12e-lift-act` (ACT, lift tasks only, overhead camera),
which is not our architecture. It's useful as a baseline to beat on Saturday. Starting from it would need the
organisers' OK, since the FAQ bans policies trained before the event.

**Does "unlimited demos" mean identical paths? That would give no generalisation.** Not identical. Every
seed lays the objects out differently, and domain randomisation changes lighting, textures, camera pose,
friction, latency and gripper speed. DART noise pushes the arm off the ideal path, injected slips force
regrasps, and in the correction loop the expert labels the states *our model* drives into. What stays uniform
is the expert's *style* (one way to grasp): consistent demos help behaviour cloning, but the policy only sees
one strategy. Variety comes from scenes and perturbations, not from different strategies.

**What's the 35-rule audit?** A Robbyant finalist's data check. They analysed the 647 official demos, set 35
threshold rules from their distributions, scored every self-collected demo, then a human reviewed first and last
frames. They kept 323 of 615. The checks included failed or repeated grasps, start pose far from home, early
recording stop, pauses while approaching, and the arm still when releasing. Ours is `rc/data/gate.py`
(regrasp loops, stalls, early stop). On Saturday we derive thresholds from the official tele-op set the same way.

**What does "auto-correction on a cheap model" mean? How does it transfer from SmolVLA to π0.5?**
- **Why the cheap model:** each correction round is "let the model drive, let the expert fix it, retrain". With π0.5 a retrain takes hours, so rounds run on SmolVLA, which takes minutes to an hour.
- **How it transfers:** through the data, not the weights. A round produces states plus expert actions, which any model can train on. π0.5 then trains on everything gathered.
- **Caveat:** those states are SmolVLA's mistakes, not π0.5's. If time allows, one last round lets π0.5 itself drive.

**MILER paper: pull it out into a folder.** Done: `docs/papers/` (MILER, GeoAAC, SimPT, DICE-RL, GUILD,
π*0.6/RECAP). Kept out of git.

**Adaptive chunking: can we use GeoAAC? Repo or reverse-engineer the paper? Why not full GeoAAC?** Full GeoAAC
is now in (`rc/policy/geoaac.py`, chunk mode `geoaac`). No code was released (the authors' repo is only a
homepage), so it's implemented from the paper's equations. It records the flow head's velocity at each
denoising step through a hook, with no changes to LeRobot, and it's verified inside a real SmolVLA
checkpoint. The earlier "proxy" existed only because recording velocities needed that hook. Other options: LeRobot's built-in Real-Time
Chunking, the BEHAVIOR winner's soft inpainting (already in our chunker), and πR² (paper only).

**What's the IK part?** Inverse kinematics: turning "put the gripper at this 3-D point" into joint angles. The
scripted expert knows where objects are (simulator truth), plans gripper waypoints (above the cup, down, close,
up, over the plate), and IK converts each waypoint into joint moves of at most 0.05 rad per step. The scripted
baseline policy does the same from camera-estimated positions.

**What does Modal do? And Docker?** Modal rents cloud GPUs by the second. You write a Python function and mark
it `gpu="H100"`; Modal builds the container image from a Python description (no Dockerfile, no local Docker),
runs it, and shuts down. The sponsor gives credits at kick-off. Our `rc/train/modal_app.py` is that function.
It has nothing to do with the judged container, which is the organisers' fixed image.

**What are W0, W1...?** Workstream numbers from `docs/BRIEF.md`:
- W0: contract kit and runner
- W1: stand-in simulator (MockCell)
- W2: expert and data factory
- W3: trainer
- W4: correction loop
- W5: perception
- W6: chunking and safety
- W7: forecaster
- W8: notebook and pitch
- W9: residual head

**What's MockCell? The flywheel? The oracle?**
- **MockCell** is our own MuJoCo copy of the event cell (UR arm, gripper, cups, cameras), so everything can run before the official simulator appears.
- **The oracle** is the scripted expert: it reads exact object positions from the simulator and solves every task (20/20 seeds on all 11 tasks).
- **The flywheel** is the correction loop: model drives, expert fixes, retrain, repeat.

**Is the scripted expert using RAPID/AdaRSI code?** No. It's hand-written by our sim agent: closed-loop
damped-least-squares IK, a skill library and a regrasp skill. RAPID and AdaRSI inspired the *plan* to have coding agents write experts for
new tasks on Saturday. Their code isn't used.

**RECAP ✓.** Being added: every training segment gets a quality tag ("good" from expert actions and successful
progress, "bad" from the student's own actions that led to failure), and the policy is asked for "good" at test time.

**Is the DICE-RL residual head in the plan?** Yes, as stretch workstream W9. The code exists and works on a toy problem
(`rc/train/residual.py`); it is not yet wired into the judged policy.

**What device do we get on Saturday? Can we start cloud training on the REAL data and tasks now?**
- **Hardware:** a Dell GB10 (DGX Spark: NVIDIA Grace-Blackwell, 128 GB unified memory, arm64) on site for local evaluation, plus Modal cloud GPUs for training.
- **Real data:** not published. The engine and dataset sit in the organisers' private repo, and the FAQ bans policies trained before the event anyway.
- **What we can do now:** open a Modal (or RunPod) account and rehearse the cloud π0.5 run on MockCell data, to check memory, speed and the tokenizer. That run must never be submitted.

**Are the real data and tasks published in those repos?** No. Only the task ids, the HTTP contract, the
runtime image and the rehearsal policies are public. `rc_engine`, `rc_runner` and the tele-op dataset sit in
their private `reality-check` monorepo.

**Can the server talk to Mac training, cloud training and the on-site device?** Yes, through the portal's job
queue. It's a pull model: any machine runs `python -m rc.portal_client.cli worker --kinds train,eval` and
fetches jobs over HTTPS. The server never connects into them, and it doesn't train itself (2 CPUs). This works
for the Mac, a laptop launching Modal jobs, and the GB10 if it has internet. Without internet, run the job on
the GB10 by hand and post results with `rc.portal_client.cli post-eval`.
