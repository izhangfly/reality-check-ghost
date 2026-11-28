# Reality Check (London, 28–29 Nov 2026): what we actually know

Compiled 2026-11-26. Each fact is marked **[site]** (official page), **[org-repo]** (organisers' public
rehearsal repos, which may change before Saturday) or **[inferred]**. The official site still says
"tracks: to be announced" and "access methods will be shared with participants", so treat everything
marked [org-repo] as a strong preview, not the rules.

## 1. Format and timeline [site]

| When | What |
|---|---|
| Thu 26 Nov 17:30–21:00 | Kick-off drinks at Wayve (York Way). Organisers present, so ask the questions in section 7 there |
| Sat 09:30–12:00 | Kick-off, challenge and evaluation briefing (Desmond Zee), partner demos, team matching |
| **Sat 12:00 → Sun 12:30** | **Heads-down build: 24.5 h.** Climb the sim qualifier leaderboard |
| Sun 13:00–15:00 | Sim evaluation, plus a qualitative judging session (in parallel) |
| Sun 15:00–16:00 | **Sim-to-real final**: operators load each qualified team's *selected checkpoint* onto real arms |

- 20 teams of 4. Scoring is objective and automated across multiple tasks on one robot. A separate
  **bounty panel** awards side prizes for *approach and data strategy*. No slides.
- The leaderboard has two columns, Sim and Real. Sim gets you into the final; Real decides it.
- Rules: open-source base models are allowed. Synthetic data generated during the event is "very much yes".
  Private datasets and policies trained before the event are not allowed. "Around 3B parameters is the
  sweet spot". "Bring an opinion about action chunking".

## 2. Sponsors → what each gives us [site]

| Sponsor | Resource | How we use it |
|---|---|---|
| Modal | Cloud GPU training | All fine-tuning runs |
| Dell | GB10 (DGX Spark, **arm64**, 128 GB unified memory) on site | Local eval; same box the judged runner uses |
| Whistle Robotics | Physical arms for the final | The UR12e cell (they publish `ur-ros2-starter`) |
| NVIDIA | Isaac Sim, Omniverse, Cosmos | Optional. The judged engine looks like MuJoCo, not Isaac (section 3) |
| Project Sim (Kaedim) | Sim-ready, physics-tagged 3D assets | Object-variation randomisation |
| Black Forest Labs | FLUX models | Background and texture randomisation (counts as synthetic data) |
| Prolific | Human data curation | Optional label QA |
| Cognition | Devin | Extra coding agent |
| OpenAI | API models | Dev-time only: the judged container has **no network** |
| Hugging Face, LeRobot | Model support | LeRobot 0.7.0 is baked into the judged image |

## 3. The real setup (from the organisers' public rehearsal repos) [org-repo]

Sources: `desmondzee/reality-check-demo` (9–10 Nov) and `lucasucal/{rc-ur12e-arm, rc-ur12e-lifts,
rc-ur12e-cups-bc, rc-smolvla-example, reality-check-organizer-pi05-test, rc-policy-image, policy-a/b/c}`
(10–24 Nov). Desmond Zee and Lucas Lim are the listed technical organisers.

**Embodiment**: **UR12e + Robotiq 2F-140**. The Franka on the website is decoration. Joint order:
shoulder pan, shoulder lift, elbow, wrist 1, wrist 2, wrist 3. Home pose
`[-0.2055, -0.60, 1.15, -3.60, 1.5708, 0.0]`. On the real arm, each delta becomes an absolute command
sent through `servoj` at 20 Hz (ROS 2 `forward_position_controller`).

**Sim engine**: `rc_engine` (in a private `reality-check` monorepo), **MuJoCo-based**
(`rc_engine.tasks.cups.CupsEnv`, `rc_engine.schema.JointDelta`, `kin/ur12e_kin.xml`). It runs as a GPU
container on the Spark (`rc-engine`, port 8090). Practice scoring: `rc_runner.practice --engine ... --policy ... --seeds 0-19`.
The organiser's oracle reads **privileged state** (true object and target poses) straight from the env.

**Task families seen so far** (expect these or close variants, plus hidden ones):
- `bench_lift_{can,cereal,bread,milk,bottle}_v0`: robosuite-style objects
- `cup_lift_v0`, `cup_pick_red_v0`, `cup_place_v0`, `cup_stack_v0`, `cup_tip_v0`: red, blue and green cups
- `task_id: "hidden"` for tasks whose name is not public, so the policy must work from the instruction
- The website's toy demo is "move a cube into the green bin; *some grasps are configured to slip*"

**Episode and control**: 20 Hz, **300 steps = 15 s** per episode. The evaluator allows up to **60 s
of scenario wall time per repetition**, so the average budget is about 200 ms per step unless we chunk.

**Observation** (`POST /act` JSON):
- `episode_id`, `step`, `task_id`, `schema_version: 2`, `instruction` (newer), `goal` (newer: an image of the finished scene)
- `images`: v0 had only `top` (640×480 JPEG, quality 90). Newer examples use `three_view` = **`wrist`, `left`, `right`**, plus `overhead`. Booth and side cameras exist on the cell
- `proprio`: `joint_pos[6]`, `joint_vel[6]`, `gripper` (0 = closed, 1 = open), `ee_pos[3]` (m, base frame), `ee_quat[4]` (**wxyz**). Twenty dimensions in all

**Action**:
- `{"type":"joint_delta","values":[6 × Δq, each ≤ 0.05 rad],"gripper":0..1}`, where gripper is an absolute opening, or
- `{"type":"action_chunk","actions":[1..16 joint_delta]}`, applied with no new observation in between. Server capability `chunking: true`
- There is no Cartesian command. Unknown fields are rejected unless the name starts with `_`. The same `(episode_id, step)` can be re-sent and must return a valid action (memoise it)

**Submission (newest, rc_runtime v8–v10)**:
- A public code repo holding `manifest.json` `{"contract":"v0","entry_point":"pkg.module:PolicyClass","port":8080}` plus pure Python.
  **No Dockerfile and no install step.** It runs inside the pinned image `ghcr.io/lucasucal/rc-policy:vN`
- Weights: a **public, ungated HF model repo** linked in the dashboard, mounted read-only at `/weights`
- Hardened run: `--network none --read-only --user 10001 --cap-drop ALL`, `/scratch` tmpfs. **No internet at inference**, so no Qwen, DeepSeek or OpenAI calls
- Image contents: torch 2.14.1 (CUDA 13), JAX 0.12.1, `lerobot[smolvla,pi,diffusion]` 0.7.0, transformers, onnxruntime, opencv, open3d, casadi, pinocchio, scipy. An offline curated HF cache `/hf-base` holds ungated base models (e.g. SmolVLM2). **The cache tool refuses gated models**
- Memory: 16 GB container default, 100 GB documented cap for big policies. Sim and policy share the Spark's 128 GB

**Base models the organisers rehearsed**: SmolVLA (`lerobot/smolvla_base`, 450M, Apache-2.0, works offline),
**π0.5** (`lerobot/pi05_base`, 3.6B params, 14.5 GB fp32. "~3B" on the site almost certainly means this),
ACT, an MLP, and frozen CLIP plus an MLP head. The π0.5 snag: its tokenizer `google/paligemma-3b-pt-224` is **gated**,
so the organisers' π0.5 scaffold is marked "private, cannot be submitted yet". Ask whether they will provide it.
The π0.5 base config expects 3 views at 224², 32-d padded state and action, 10 flow steps and a 50-action queue.

**The organisers' own lesson** (most important line in their repos): *"Action-chunk cloning matched the
demos open-loop and lost the grasp as soon as the arm left those states."* They added a DAgger round, and
their best sim score (**0.95 mean** on the 5 cup tasks) came from a non-learned pipeline: segment the
overhead image, map the target to the table with an affine fit, then follow the oracle's IK waypoints.

## 4. What the winners elsewhere did

**Robbyant / 蚂蚁灵波 LingBot challenge** (48 h, real arms, LingBot-VLA 2.0 for everyone), from your transcripts and slides:
- **TARS, 1st (82.5)**:
  - Efficient infra loop: collect → batch-merge → train → open-loop eval → scheduled real eval, with training **4.7× faster**
  - **Qwen-VL masking**: box the first frame once (14.2 s), track on CPU after that, paint out up to 16 distractors. The *same `paint()` runs in training and inference*
  - Re-designed the grasp affordance: held the dustpan rim instead of the handle, slips 43 → 0, and dropped all 216 official demos
  - Gravity-sag compensation table measured with a water-bottle weight
  - Auto-grounding labels: before/after diff "finds the target", gripper projection "verifies the target"
- **EVA, 2nd**: RSI loop of autonomous run → auto judge (1,053 auto-labels) → DAgger takeover (24 segments) → retrain. 7 rounds, 705 episodes recycled
- **SST, 3rd**:
  - DeepSeek parses the instruction, then SAM3 makes the mask; background ×0.1 with a 2 px outline on the main camera, wrist camera left raw
  - SAM3 fine-tuned from **reverse-played demo videos**: the object the gripper last held is the free label. They froze the trunk and trained class adapters
- **Another team**: data audit with 35 rules derived from the official demos (self-collected demos passed only 52.5% against 78.5% for official), keeping 323 of 615
- **Tongji (微达)**: adaptive chunk blending, GeoAAC-style
- **The sim-first team underperformed** because of the sim-to-real gap and time

**LeRobot Worldwide Hackathon 2025** (3,000+ people, 250 submissions): SmolVLA gave better results with
fewer episodes than GR00T or π0 for most teams. The #2 team: π0 "persistent but failed to complete", SmolVLA about 70%.

**BEHAVIOR Challenge 2025, 1st** (Larchenko, *Zarin*, Karnatak; Gleb Zarin speaks on Thursday):
- π0.5 with correlated noise for flow matching
- Language replaced by learned task embeddings
- One multi-task model fine-tuned into 4 checkpoints routed by task
- Soft inpainting: predict 30, execute 26
- Code: `IliaLarchenko/behavior-1k-solution`. Runner-up `mli0603/openpi-comet` (also π0.5)

**Relevant items from the news-radar digests**:
- GeoAAC adaptive chunking (arXiv 2609.20776)
- EXIMO, VLM-guided exploration for VLA fine-tuning (2608.19891)
- RPG "Reconstruct, Practice, Go Real" (2610.02204)
- MILER: a *semantic mid-level representation* closes the sim-to-real gap (2609.20747), which is the academic justification for masking
- T2-z and PhysCalWorld: test-time physics-latent calibration (2610.22364, 2610.30125)
- facebook/sam3 has been the #1 trending CV model for weeks, but it is **gated** on HF
- "One Policy for 100 Household Tasks" (BEHAVIOR 2026, Larchenko and Zarin, 2611.14432)

## 5. What this means (analysis)

1. **We can make unlimited expert data and corrections in sim.** The engine exposes privileged object
   poses, so a scripted IK oracle labels any state. Demo generation, **DAgger labels**, recovery data and
   failure-state mining are all free and automatic, with no human in the loop. This is our version of
   EVA's RSI flywheel, and it is cheaper.
2. **Pure behaviour cloning on demos will fail closed-loop.** The organisers proved it on this exact cell. Every plan needs on-policy correction (DAgger) or a structured perception front-end.
3. **For the real final, the visual gap is the main risk.** Joint-delta control on a UR12e through servoj tracks well (little sag),
   proprio is exact, and the 2F-140 is slower and slippier in reality. MuJoCo renders do not look like real cameras.
   That makes **masking a sim-to-real tool, not only a distractor filter**: a dimmed background plus a
   highlighted target looks much the same in sim and on the bench.
4. **No network at inference.** Every VLM or segmenter must ship inside `/weights` and run on the GB10
   alongside the policy within the time budget. SAM3 and the PaliGemma tokenizer are gated, so check the licences and ask the organisers.
5. **Latency and chunking matter.** 300 steps in ≤60 s while π0.5 runs 10 flow steps per call means
   multi-step `action_chunk` replies are required. The best length is a real "opinion about action chunking".
6. **We choose the checkpoint for the real final separately** ("your selected policy checkpoint"). Optimise the qualifier for sim score,
   then choose the real-final checkpoint by **robustness under perturbation**, not by peak sim score.

## 6. Open questions to resolve Thursday night or Saturday morning

1. Final task list, weights, and number of hidden tasks. Will `goal` and `instruction` always be present? Which cameras in sim, and which in the real final? Do the real camera poses match sim?
2. Do contestants get `rc_engine` source, so privileged state and the oracle are possible? Any practice-runner quota? Leaderboard submission rate limit?
3. **Are scripted or IK components allowed inside the policy, or must a fine-tuned pretrained model produce the actions?** (This decides plan A or B)
4. Size limit for `/weights`? Can it hold several models (VLA plus segmenter)? Will they supply the PaliGemma tokenizer or SAM3 in `/hf-base`?
5. Does sim time pause during `/act`? In the real final, does the arm hold position while waiting for a reply?
6. Modal allocation (GPU type and hours)? How much Spark time per team?
7. Is the tele-op dataset sim or real? What format (LeRobot v3?) and which cameras?
8. Can the real-final checkpoint differ from the best sim submission?
10. **Does the policy container get the GB10's GPU (CUDA) during judging?** GHOST needs SAM 3 in the container: in
    rehearsal the cheap colour segmenter as a fallback scored 0/20 where simulator-quality masks scored 7/20.
11. **Will the real cell's camera calibration be provided** (intrinsics and extrinsics, or an affine pixel-to-table
    fit like the organisers' demo used)? Our scripted find-and-move scores 20/20 on cup lift in simulation, but it
    needs calibration to turn mask centres into table positions; the learned painted policy does not.
9. Is code and tooling written before the event allowed (the FAQ only bans private datasets and policies trained beforehand)? If yes, we say so openly; if not, we rebuild on the day.

## 8. Who the organisers are, and new rehearsal repos (added 26 Nov, evening)

- **Team:** Desmond Zee (Cambridge) with Lucas Lim, Wee Joe (Joe) Tan and Shashank Durgad (UCL CS).
  - They won AI Engine's earlier hackathon (UCL AI Festival, 24 h, open-ended). Their project, Sentrix, was a
    "police force" for autonomous agent workflows.
  - They then won the **Intel Physical AI Challenge at Junction 2026** (Espoo, 13–15 Nov): an SO-101 arm
    teleoperated for demos, a VLA fine-tuned in Intel Physical AI Studio, Anomalib for defects. The arm picks Duplo
    bricks, shows them to an inspection camera and sorts them into good and defective bowls, all on an Intel Core
    Ultra laptop through OpenVINO.
  - Judging there: task success 25, Intel tech 25, dataset and pipeline quality 20, efficiency 20, creativity 10.
  - Their own Junction project isn't public. Second place (Ricotta Pi) fine-tuned π0.5 on 316 demos, with one
    policy switched by language instruction and PatchCore for defects.
- **Research taste:**
  - world-action models (FastWAM, FasterWAM, H3-WAM) and DICE-RL residual RL;
  - "weight-space programming": LLM agents editing a model's weights. `shashankdurgad/wsp-robotics` asks whether an
    LLM can repair a failing robot policy by editing its weights, with pre-registered success criteria and strict
    train/dev/test seed splits. They value that kind of rigour.
- **New rehearsal repos (26 Nov):**
  - `lucasucal/rc-mock-smolvla`: fine-tuned weights `lucaslim/rc-mock-smolvla-ft`.
  - `lucasucal/rc-mock-flux3`: wraps **LeRobot FLUX 3 Action** (`lerobot.policies.flux3`, base model
    `black-forest-labs/flux-3-action-base`), which is in our lerobot 0.7.0. A backbone candidate: check its size,
    licence and speed.
  - **FLUX 3 Action facts** (public reports, 26 Nov): a 7B diffusion-transformer world-action model (Black Forest Labs,
    23 Sep 2026); 42.9% on NVIDIA RoboLab-120, first place; outputs 32 future actions (plus optional video);
    gated under the FLUX Kommunity License; SO-101 and DROID checkpoints in LeRobot. Black Forest Labs say a new
    embodiment needs its own action head and fine-tuning. For us: twice π0.5's size, so Modal H100 or B200 and a
    latency check on the GB10; the gated weights must ship in `/weights` if the licence allows. It's a
    world-action model, which is Desmond's research area.
  - `lucasucal/rc-mock-scripted`: a pure scripted routine whose `load()` ignores `/weights`. A scripted
    submission works mechanically; whether the rules allow it is still question 3.

## 9. The official contestant pack is out (added 27 Nov, 13:30) [pack]

`lucasucal/reality-check-contestants`, published 26 Nov 16:17, last updated 27 Nov 11:57. It has the rules, the
policy API, the starter, the **public simulator source (`rc_engine`)** and the practice tool. Local copy:
`$RC_STORE/org/reality-check-contestants`. This replaces most of sections 3 and 6.

**What changes for us:**

| Topic | What we assumed | The pack says |
|---|---|---|
| Tasks | Cups (lift, place, tip) | **Fasteners.** Public: `bolt_to_tray` (even seeds the M30×100 bolt, odd seeds the M33 washer) and `bolt_and_nut_to_fixture` (smaller bolt head-up in its chamfered hole, nut flat in its hex pocket with flats aligned, either order). 4 hidden tasks (anonymous ids "1"–"4") from the same parts package; hidden carry 75% of the total |
| Cameras | overhead, left, right, wrist | **`wrist`, `left`, `right` only**, 640×360 JPEG (Orbbec Gemini 336). No overhead. Tripods jitter ±1.5 cm / ±1.5°; wrist fixed |
| Goal image | One per camera | **One 640×480 image from a separate "goal" camera** (pose in `engine/rc_engine/tasks/tabletop.py`). In the real final it's a photo of the finished real scene |
| Episode | 300 steps | **1,200 steps (60 s at 20 Hz)**, 90 s cumulative `/act` budget, chunks of 1–16 |
| Score | Success rate | Completed: 70 + precision × (5 + speed bonus); not completed: under 15 (partial credit for placements and distance). Precision = worst measurement over every part and the whole hold. Decoy in a seat scores 0 |
| Judged run | ? | 6 tasks × 4 reps, fixed unpublished starts, some with a mid-episode **nudge** (part moved 3–6 cm, up to 45°). Policy restarts before each task |
| Hardware | GB10 | **RTX PRO 6000, amd64**; one combined CPU+GPU memory limit (value TBD); 8 CPUs; `/scratch` 8 GB |
| Weights | `/weights` | Our **own public, ungated HF repo**, everything inside it, even unchanged pretrained models. **Gated repos can't be submitted** (SAM 3 and FLUX 3 Action are gated: check their licences allow a public re-upload before relying on them) |
| Code | ? | Public GitHub repo, Python only, `manifest.json` (`contract: v0`, class or program entry point) |
| Approach | Scripted allowed? (question 3) | "One track, any approach … anything that works from the cameras." Pretrained models and any public data allowed |
| Submissions | ? | 1 per team per hour, best score counts, 8 team-caused failures per hour; cutoff **Sunday 12:30** |
| Final | ? | Top 3 by sim score run their best submission unchanged on the real arm, once per public task; real parts are 3D-printed copies |
| Data | ? | Same demonstration data and parts package for every team at kick-off |
| Parts | — | Bolts M16×50, M24×70, M30×100; nuts M24, M30, M36; M33 washer; M12–M20 clutter. Nylon, stainless, brass or aluminium per seed (15 g to 0.8 kg, different looks). Instructions may pick parts by material, size or position |

**The simulator runs natively on macOS** (`cd engine && uv sync && MUJOCO_GL=cgl .venv/bin/python -m rc_engine`, port 8090,
about 20–30 steps/s). Same seed and actions give identical pixels. The rehearsal cups tasks are still in the catalogue
(non-default).

## 10. An organiser's reference policy (added 27 Nov, 13:30) [org-ref]

`w3joe/rc-qwen-visionik-policy` (Tan Wee Joe, one of the four organisers), one commit at 27 Nov 03:01. Its README
says "private until submission" but the repo is public. Apache-2.0. Local copy: `$RC_STORE/org/rc-qwen-visionik-policy`.

- **Stack:** Qwen3-VL-8B plans once per episode (instruction + goal image + candidate parts → ordered goals, with a
  hard-coded parser as fallback). Then **classical colour/shape segmentation, multi-view triangulation and NumPy
  damped-least-squares IK** do all the motion, with per-goal skills (tray, bolt → hole, nut → hex pocket), grasp
  checks from proprioception, nudge recovery and a contact-guided insertion "finisher". Milliseconds per `/act`
  after the plan.
- **Judged-path result** (full plan with the 4 hidden tasks, H100, older 60 s budget): **16/24**, engine-v2 points
  about 46–66 depending on precision. Per task: bolt_to_tray 4/4 (113 steps), bolt_and_nut 3/4, hidden_1 4/4,
  hidden_2 2/4, hidden_3 3/4, **hidden_4 0/4**. Peak memory 19.6 GiB, load ~18 s.
- **What it tells us:** the organisers themselves reach for a scripted vision-IK controller with a VLM only for
  planning, which is close to our scripted geom policy plus GHOST grounding. That's the bar to beat. Precision and
  speed decide the ranking among finishers.
- **Etiquette:** it may have been made public by mistake. Learn from it; ask the organisers before reusing its code.

## 11. Organiser activity on 27 Nov (checked 28 Nov, 00:20) [org-ref]

No new commits to the contestant pack since 27 Nov 11:57. Everything new is in the organisers' own repos.

- **`w3joe/rc-qwen-visionik-policy`, branch `v3-cell` (27 Nov 23:40–23:50): the simulator is being moved to
  the real-arm cell.** Commit "Port to the real-arm cell (engine ad65e2e) … schema v3". The published pack is
  engine 742e99b, so **expect a new engine and API schema at kick-off**. What that branch says about it:
  - Observations (`ee_pos`, `ee_quat`) are in the robot **base frame**; the table top is 0.187 m below the base.
  - New side-camera poses from the engine's `cell.json` (vertical FOV 54.9°); the wrist camera becomes a
    **Gemini 335Lg, 61.1°**. The fixture's nominal pose is (0.594, 0.009) m at −90° yaw.
  - **"Every part is the same grey plastic: parts differ only in shape and size, never colour."** Kit sizes:
    bolts M16×50, M24×70, M30×100; nuts M24/M30/M36; washer M33; M12–M20 clutter. So material and colour
    words may stop picking parts out, and size and position carry the instructions.
  - A second branch, `v2-detector-latest-engine`, swaps the colour segmentation for a YOLO detector
    (AGPL-3.0 weights).
- **Dataset `w3joe/rc-public-sim-episodes` (Hugging Face, public, ungated):** 7,425 verified demos (bolt_to_tray
  2,841; bolt_and_nut 4,584), 167 GB, three RGB cameras at 20 Hz plus goal, state and action per episode.
  Recorded on engine 8651b1b (25 Nov), so camera poses and the base frame may not match the real-cell
  engine. The rules allow any public data.
- **`whistlerobotics/ai-engine-hackathon-2026`** (forked by Desmond and Lucas on 27 Nov): the real test stand's
  ROS 2 policy runner (UR12e, Robotiq 2F-140, Orbbec Gemini 336). Its `API.md` is older than the pack (one `top`
  camera, 15 s episodes; a 26 Nov commit cut real episodes to 30 s). The contestant pack is the authority.
- **Shashank's `rc-e2e-starter`, `rc-e2e-fail`, `rc-e2e-openvla` (27 Nov evening):** end-to-end tests of the
  submission system with mock teams. The OpenVLA one maps OpenVLA-7B end-effector deltas to UR12e joints; not
  a competitive policy.
- **Hidden tasks:** the reference planner's prompt describes destination kinds beyond the public tasks. The
  rules say not to try to learn hidden task contents, so we don't build on it.

## 12. Lessons from earlier assembly competitions and papers (28 Nov, 08:50)

Searched at Ian's request for solutions to our open problems: seat centring, telling similar sizes apart, sim-to-real
detection.

- **Seat centring and insertion.** Proprio-only tilt search beat spiral search in simulation: 596/600 vs 509/600, at
  10.2 s vs 102.9 s ([arXiv 2404.03943](https://arxiv.org/abs/2404.03943), 5 N, chamferless). The tilt direction reveals
  the hole; then move straight to it. WRS 2020's "non-jamming insert" pushes slightly opposite the largest sensed force
  ([arXiv 2103.15236](https://arxiv.org/abs/2103.15236)). For us, without force sensing: use the command-lag contact
  signal to bracket the seated part wall to wall and release at the midpoint. Expected effect: Q ~0.45 → ~0.9 on
  bolt_and_nut.
- **Spiral search** time grows quadratically with the initial error ([arXiv 2206.08800](https://arxiv.org/pdf/2206.08800)).
  It's fine for errors of 1–2 mm and slow beyond that.
- **Perception layout.** WRS 2020 (UR5e) chose wrist cameras over fixed ones to avoid occlusion. Its 6D pose network
  struggled most with "very small" nuts.
- **Recovery hierarchy.** Behaviour-tree retries, then re-detection from a keyframe pose, then a watchdog. This took
  mean time between interventions from 7 min to over 3 h.
- **Sim-to-real detection.** Synthetic-only YOLO trained with domain randomisation transfers, but a 1:1 mix of real and
  synthetic images was best ([arXiv 2509.15045](https://arxiv.org/pdf/2509.15045v1),
  [arXiv 2311.11039](https://arxiv.org/abs/2311.11039v2)). Get real frames of the cell at the event.
- **Hackathon write-ups** (LeRobot worldwide, Seeed embodied AI, AMD Tokyo) are SO-101 imitation-learning projects.
  Nothing transfers to precision fastener seating.

## 13. The real-cell engine is the contestant pack now (28 Nov, 09:59) [pack]

`lucasucal/reality-check-contestants` 8eda78f (organiser monorepo d2d6c871). Local copy: `$RC_STORE/org/reality-check-contestants`
(the 742e99b pack is kept as `reality-check-contestants-742e99b`). From the `contestants/RULES.md` diff and the engine:

| Topic | Before (742e99b) | Now (8eda78f) |
|---|---|---|
| Parts | nylon / stainless / brass / aluminium per seed | **all grey PLA** at print mass (M30x100 ~65 g, M16x50 ~9 g, M33 washer ~7 g) |
| Instructions | could name material or colour | kind, size or position only; hidden tasks "may tell parts apart by size alone" |
| Joint step limit | 0.10472 (pan, lift) / 0.15708 rad | **0.05 rad per 50 ms step, every joint**; larger deltas make the action invalid (held) |
| Frames | world = base, table at z 0 | world table top z 0, robot base at (0, 0, 0.187); proprio in the base frame |
| Goal | one 640x480 picture | three 640x360 views (wrist, left, right) of the finished scene |
| Scene | grey fixture at (0.66, 0.15, 0 deg), 3 rooms | **cyan fixture** at (0.594, 0.009, -90 deg) +-4 cm / +-15 deg, dark wood table, 4 rooms (one is the venue) |
| Public tasks | bolt or washer; small bolt + nut | same goals, plus **decoys**: in bolt_and_nut the M24 bolt in any hole zeroes the episode; `spawn_swap` on odd seeds |
| Disturbance | nudge option | no nudge; judged scenes "vary the scene more than the public ranges" |
| Safety | measured | measured; an opt-in protective stop exists, off in judged runs |
| Team size | exactly 4 | 3 or 4 |
| Real-arm final | goal photo | photos from all three views; the fixture fixed at its nominal pose |

Task schema (public engine, `tasks/tabletop.py`, `variation.py`): goals are `{part, seat}`, `{part, seat: tray, pose:
standing}`, `{part, seat: bore_*, on: <washer>}` or `{part, on: <standing bolt>}`; `decoys: [{part, not_in: [...]}]`;
2-4 per-seed `variants`; phrasings may carry `when: ["nearest:<part>:<tray|robot>"]`; spawn layouts must keep parts
apart (checked at load). Our port: `docs/OVERNIGHT_28NOV.md` section 8a.

## 14. Rules and task-release audit (28 Nov, 14:30) [pack]

Audit of the public organiser materials plus this repo's notes. **Fact:** the Main/Open track split and Open rubric
appeared only in the first fastener pack (`f9a7509`, 26 Nov 16:18) and were removed 59 minutes later (`187eff7`).
The actual current contract is one track, any approach. Its scoring core has been stable: hidden tasks are exactly
four anonymous ids `"1"`–`"4"`, weighted 1.5 each against public weight 1, hence 75%; total
`(p1+p2+1.5(h1+h2+h3+h4))/8`; a completion is `70 + Q(5+B)`, `B = 10 ln(1200/t)/ln 2`, **uncapped**; partial credit
stays under 15 (`15/n` per counted placement, at most about `4.29/n` progress per unmade placement); task score is
the mean of 4 repetitions and best accepted submission counts. Current public rules also say a task has **n = 1 or
2 placements**.

**Negative audit result:** no public history of the contestant pack contains the hidden task pack. `packs.py` says
packs are mounted at runtime and never baked into the public image, and no `engine/packs-hidden/` files exist in the
public Git history. The earlier published tasks were five rehearsal cup tasks, five bench-lift tasks, then the two
public fastener tasks. Therefore there is **no evidence that four previously published fastener tasks are the exact
hidden tasks**. Our `configs/fastener_tasks*` files are team-authored stand-ins, explicitly not organiser content.

**Inference only:** hidden tasks plausibly stress size-only discrimination, all nut sizes, two-part ordered goals,
decoys and the schema's washer-over-hole / washer-on-bolt / bolt-through-washer relations, because the official text
and schema support those capabilities and the organiser reference policy builds some of them. The reference policy's
branch names and hidden success rates are not proof of hidden task identities.

**Pack versions:** latest publicly auditable pack is GitHub `8eda78f`. Team notes then use event pack `f864e36`;
its existence inside the team bundle is repo-local evidence, not publicly auditable. Known deltas encoded here are
the tool assembly clocked `7π/8`, the engine start pose, and the M16 leaning face/angle. Do not assume detector or
geometry data from `8eda78f` transfers exactly to `f864e36`; KSI-023 also means all pre-28-Nov demo data is old-cell
data. Training/eval coverage should therefore be judged-like: 2 public tasks weight 1 plus rotating groups of four
1–2-goal stand-ins weight 1.5 each, with wider-than-public scene variation and full camera-path evaluation, not just
truth-state teacher success.
