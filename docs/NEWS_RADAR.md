# news-radar digest: robot learning and deployment items that help us at Reality Check

Source: github.com/datnguyenquy94/news-radar. All **1,204 issues** (28 Jul → 25 Nov 2026) were scanned:
324 unique robotics-related items after removing duplicates, and every one was read. The repo is a set of daily
auto-digests (ArXiv, HF trending, HN, GitHub trending, official AI blogs, community). It has no hand-written
robotics issues. Below is everything that bears on our pipeline, grouped by the stage it feeds.
Issue numbers are given as `#n`.

## A. Data and correction loops (feeds W2 and W4)

| Item | Where | What it says | How we use it |
|---|---|---|---|
| **GUILD: Guided Iterative Data Collection for IL** (arXiv 2611.05368) | #979, 4 Nov | Alternates task proposal and data collection with data evaluation: actively chooses *which* data to collect rather than filtering afterwards | Spend the oracle budget where the student is weakest: per-family success decides how many episodes and DAgger states each family gets next round |
| **AdaRSI: on-demand recursive self-improvement** (2610.20474) | #770, 15 Oct | A coding agent refines tools and procedures, collects demos for unreliable sub-steps, tests their value with *temporary fine-tuning probes*, then pools them into a specialist VLA | (1) A coding agent writes or patches the oracle for a newly revealed task. (2) "Probe" fine-tunes on the cheap student before data enters the big run |
| **EmbodiedRSI** (2610.10498), **RoboRSI** (2610.12424) | #698, #720 | Hypothesis-guided co-evolution of data strategy and model; self-modifying robot code with a replay buffer | Background for the RSI story. Ours is simpler and fully automatic |
| **Skill-Space Shooting** (2609.38178) | #638 | Self-improvement by shooting trajectories in a learned skill space with a dynamics model, no human demos | Not needed: we have a real simulator |
| **X-Reset: cross-embodiment resets** (2609.35715) | #627 | Diverse reset distributions solve exploration | Supports *failure-state resets* (restart from snapshots near where the student failed) |
| **Selective Agent Guidance via Entropy (SAGE)** (2609.01567) | #344 | Ask an expensive, imperfect teacher only when the learner is uncertain; weight advice by advantage | Our oracle is cheap and exact, so we query every step. Use the idea only if we ever use a VLM as teacher for hidden tasks |
| **Capable Teacher, Myopic Scorer** (2610.28586) | #834 | In on-policy distillation, fixing the *teacher's* horizon resolves compounding error | DAgger hygiene: the oracle must re-plan from the *current* state (closed-loop waypoints), never replay a stale plan |
| **Twin-World credit assignment** (2610.31544) | #854 | Re-use the same rollout noise for factual and counterfactual branches | Cheap in sim: from one snapshot, roll the student and the oracle to compare. Useful for A/B-testing checkpoints with less variance |
| **SymmGrid** (2607.26985) | #30 | Parallel symmetry augmentation speeds on-robot RL | Mirror-symmetric task layouts give extra demos only where kinematics allow; low priority |
| **Dreaming the Sound of Contact** (2609.19137) | #502 | Video plus audio generation synthesises contact-rich trajectories | Skip (no audio input) |

## B. Inference and action chunking (feeds W6, the "opinion about action chunking")

| Item | Where | What it says | How we use it |
|---|---|---|---|
| **GeoAAC** (2609.20776) | #510, 18 Sep | Chunk horizon adapts to prediction reliability, read off the geometry of flow-matching denoising trajectories | Our ChunkScheduler: a cheap proxy (spread across 2 seeded samples, plus phase cues) picks 1–16 steps per `/act` |
| **πR²: Reactive Real-time Flow Policies** (2607.26055) | #21, 29 Jul | Diffusion-forcing noise schedule lets a flow policy take in new observations *within* a chunk, so it stays reactive at large-backbone latency | Story and option: shorter committed prefix plus re-conditioning. LeRobot's built-in RTC is our practical version |
| **Rolling-WAM** (2609.30247), **WAM-Diff2** (2608.01035) | #584, #78 | Rolling latent buffer or parallel diffusion cuts world-action-model latency | Only relevant if we try a WAM |
| **Pruning Autonomous Driving VLAs** (2611.31240) | #1187 | What to keep when pruning VLAs | Only if π0.5 latency on the GB10 is too high |

## C. Sim-to-real and perception (feeds W5 and W7)

| Item | Where | What it says | How we use it |
|---|---|---|---|
| **MILER: semantic mid-level representation for sim-to-real** (2609.20747) | #510 | Learning on semantic mid-level inputs transfers sim to real | The academic justification for masking: dimmed background plus target and goal masks is a mid-level representation |
| **VisionSIM** (2611.08368) | #1012 | Simulator modelling realistic sensor noise, latency and cross-modal interference | Items for the perturbation battery: JPEG, noise, latency, exposure |
| **T2-z** (2610.22364), **PhysCalWorld** (2610.30125) | #782, #844 | Test-time inference of hidden physics (friction, mass) from a few observed outcomes | Not usable blind; mention as future work for the real cell |
| **Sensorimotor Alignment (S²)** (2610.31670) | #866 | A training-free offline metric (how a model's sensory representation aligns with motion geometry) that correlates with rollout success | A cheap extra signal for ranking checkpoints when rollouts are scarce (W7 stretch) |
| **facebook/sam3** | HF trending #741–#1189 | #1 trending CV model for weeks: video masks and text prompts | Best mask quality, but **gated**. Licence and offline packaging need an organiser OK |
| **LiquidAI LFM3-VL-2B** | #931, 30 Oct | 2B VLM tuned for visual grounding (high RefCOCO), low latency on Jetson | Candidate **offline instruction → box grounder** inside the container (check its licence) |
| **PANORAMA** (2609.19143) | #502 | Captions grounded to pixel masks via mask-proposal selection | Background |
| **AdaRoboVLG** (2609.04096) | #368 | Decouple foundation-model grasp priors from the policy; transfer across hands | Background for "grasp affordance" choices (TARS changed the grasp) |
| **SceneRig** (2610.28585), **Uranus** (2609.24815) | #834, #551 | Single image → sim-ready rigged scene; trajectory-conditioned data-driven simulator | Real-to-sim from a photo of the real cell is too slow to do this weekend |

## D. Policy and model families (choosing the backbone)

| Item | Where | Note |
|---|---|---|
| **BEHAVIOR 2026: One Policy for 100 Household Tasks** (2611.14432) | #1054 | π0.5-based. Main lesson from 2025 was *the model was undertrained*: longer training and lower gradient noise mattered more than tricks. Task and stage embeddings. Co-author Gleb Zarin speaks at the Thursday kick-off |
| **Facet-0** (2609.01596) | #344 | Contact-rich precise-manipulation foundation model |
| **UniWALM** (2610.28626), **ThinkWorld** (2610.37666), **One Prior, Two Dynamics** (2611.26617), **Surgical WAM** (2608.11204), **DexTacWAM** (2609.24976) | various | World-action models and video priors are the hot direction. The organiser works on these (see ARCHITECTURES.md) |
| **R³: robots reason in language via RL** (2608.26053) | #286 | +22% long-horizon. Too slow for 20 Hz control |
| **HAF** (2608.16837), **TANGO** (2609.09158), **DeCAL** (2609.09119), **VioLA** (2610.12435), **FLORE** (2610.35862) | various | Humanoid or dexterous; not relevant to a UR12e gripper cell |

## E. LLM or agent as the robot controller (the "Plan B / hidden tasks" angle)

| Item | Where | Note |
|---|---|---|
| **EBench: from direct control to harness with policy** (2610.35832) | #894 | Measures frontier multimodal LLMs driving VLA policies. Relevant to a VLM-planner-over-VLA hybrid |
| **Show-Harness: just a VLM agent can play robots** (2609.10522) | #427 | A compact semantic interface lets a VLM control robots without fine-tuning |
| **RAPID: robot agentic programming from demonstrations** (2609.30249) | #584 | A coding agent writes, verifies and refines robot programs from one demo. **Use**: agent-written oracles for newly revealed tasks |
| **Coding agents with an obstacle-aware harness for safe manipulation** (2609.20822) | #510 | Safety harness for LLM-written controllers. Feeds our Safety layer (clip, workspace bounds) |
| **AgentRoboCritic** (2611.26613), **Mind2Act World** (2611.26444), **LIBERO-10 frontier-model benchmark** (2610.30051), **RobotWorld** (2610.10409) | #1145, #1156, #844, #698 | Frontier agents still fall short at low-level control. Supports "VLA for control, LLM for planning only" |
| Anthropic **Project Fetch phase 2** (Claude programs a Go2 to fetch), **Project Pilot / Drone-Bench**, **Model Hardware Standard** | #863, #1, #299 | Context: LLMs writing robot programs is mainstream. My own GPT Arm benchmark sits in the same space |

## F. Infrastructure and context

- **google-deepmind/mujoco** trending, with GPU support (#1031): the judged engine is MuJoCo, so parallel CPU/GPU rollouts are the data factory's throughput lever.
- **Gemini Robotics 2** (#41/#51), **Gemini 4 Argon for Robotics** (#760), **GPT-6 Astra robotics control** (#389), **OpenAI disbands its robotics team as general models run robots** (#1084): context for the pitch. Frontier labs are folding robotics into general models; our bet is cheap automated post-training of a small open VLA.
- **openarm** (#491/#525), **pollen-robotics/microduck_rl** (#331), **Needle 14 MB edge model** (#161): not relevant.
- "**Reasons robotics is hard**" (#357) and "**The hardest part of robotics AI isn't the AI**" (#836): integration, safety loops and synchronisation dominate. Supports spending real effort on W0 (contract) and W6 (safety and timing).

## Bottom line

The radar adds four things to the plan:
1. **GUILD + AdaRSI**: allocate collection by weakness, and test data value with cheap probe fine-tunes.
2. **GeoAAC + πR²**: the citation base for our adaptive chunking.
3. **MILER + VisionSIM + S²**: support for masking and for robustness-based checkpoint selection.
4. **RAPID / AdaRSI**: coding agents write oracles for newly revealed tasks within minutes.

It does *not* change the core plan in BRIEF.md.
