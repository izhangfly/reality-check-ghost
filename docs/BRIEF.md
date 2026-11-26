# BRIEF: Reality Check hackathon pipeline (kick-off for the build agents)

Read `INTEL.md` first: it holds the facts and sources. `ARCHITECTURES.md` explains why this stack beats the
other 2025–26 post-training recipes for this event, and `NEWS_RADAR.md` lists the supporting papers. This file
says what to build, how the parts fit together, who owns what, and how we know each part works.

**Team**: 4 people, plus coding agents. **Build window**: Sat 28 Nov 12:00 → Sun 29 Nov 12:30 (24.5 h).
**Pre-event window**: now → Fri night. During it we build *infrastructure only*: the contract kit, mock cell,
oracle skills, training scripts, flywheel controller, perception bench and eval suite. The rules forbid bringing a
policy trained before the event, so nothing trained on the mock cell is ever submitted.

---

## 1. Mission

Win both columns: qualify on the **sim** leaderboard, then score highest on the **real** UR12e in the final.
On the side, take the **approach and data-strategy bounty** with a clear, measured story.

The one-line story:
> *A privileged sim oracle labels every state the student visits (automatic DAgger with no human in
> the loop). Grounded masking gives the VLA the same simplified view in sim and in reality. We choose the
> real-final checkpoint by robustness under perturbation, not by peak sim score.*

## 2. The architecture

```
                ┌──────────────────────── SIM SIDE (Modal + Spark) ────────────────────────┐
 task_id /      │                                                                            │
 instruction ─► │  EnvAdapter ──► Oracle (privileged poses → IK waypoints) ──► DataFactory   │
                │   (rc_engine    │   + DART noise, domain randomisation       (LeRobot v3,   │
                │    or MockCell) │                                             quality gate) │
                │       ▲         ▼                                                  │        │
                │       │   Flywheel / DAgger controller ◄── student rollouts ◄──────┤        │
                │       │   (oracle labels visited states, failure-state mining)     ▼        │
                │       └──────────────────────────────────────────────────────── Trainer    │
                │                                                     (SmolVLA | π0.5 | ACT,  │
                │   RobustnessSuite (perturbed sim) ──► CheckpointSelector ◄──────  Modal)   │
                └────────────────────────────────────────────────────────────────────────────┘
                                                   │ public HF repo (/weights)
                ┌──────────────── JUDGED CONTAINER (offline, read-only, GB10) ───────────────┐
 /act request ─►│ Memo ─► Perception: parse instruction → detect/segment → paint()           │
                │         (same paint() as training)                                         │
                │       ─► Policy backend (VLA) ─► ChunkScheduler (1–16 steps, adaptive)     │
                │       ─► Safety (clip ±0.05, grasp-confirm, stall-retry) ─► /act reply     │
                └────────────────────────────────────────────────────────────────────────────┘
```

**Plan A (default)**: a fine-tuned VLA (backbone chosen at gate G2) behind grounded masking, trained on
oracle demos plus automatic DAgger rounds, with adaptive chunking.

**Plan B (only if the organisers say scripted components are allowed, question 3 in INTEL)**: a hybrid.
For recognised public task families, a perception → IK skill executor (the organisers' own approach
scored 0.95 in sim). The VLA handles `hidden` tasks and acts as the fallback. Build the oracle skills so
they can run *inside* the container from perceived poses as well as privileged ones. Plan B then costs about 3 extra hours.

## 3. Shared interfaces (the lead owns `rc/common/`; change them only via a board post)

```python
# rc/common/types.py
Obs = dict        # EXACTLY the /act request envelope: episode_id, step, task_id, instruction?, goal?,
                  # images{wrist,left,right,overhead|top: base64 JPEG q90}, proprio{20-d as in INTEL §3}
JointDelta = {"type": "joint_delta", "values": [6 floats, |v| ≤ 0.05], "gripper": float}  # 0 = closed
TaskSpec  = {"family": "lift|pick|place|stack|tip|bin|unknown", "target": str, "destination": str|None}

class EnvAdapter:               # two implementations: RcEngineEnv (Saturday), MockCellEnv (now)
    def reset(self, task_id: str, seed: int) -> Obs: ...
    def step(self, a: JointDelta) -> tuple[Obs, bool, bool]: ...   # obs, success, done
    def privileged(self) -> dict: ...  # object/target poses (base frame), gt masks {cam: {name: HxW bool}}
    def snapshot(self) -> bytes; def restore(self, b: bytes): ...  # for failure-state resets
    episode_length: int = 300; cameras: tuple[str, ...]

class Oracle:
    def reset(self, env: EnvAdapter, spec: TaskSpec) -> None: ...
    def act(self, env: EnvAdapter) -> JointDelta: ...   # closed-loop; reads env.privileged()

def paint(images: dict[str, np.ndarray], masks: dict[str, dict[str, np.ndarray]], cfg) -> dict
    # ONE function used by the data writer (training) and by the container (inference).
    # Default: third-person cams → background ×0.1, target + destination kept, 2 px outline; wrist raw.
```

**Dataset**: LeRobot v3. Features:
- `observation.images.{wrist,left,right,overhead}` (raw)
- `observation.state` (20-d)
- `action` = 7-d `[joint_target(6), gripper]` *and* `action_delta` (7-d). Store both and decide per backbone
- Side store `masks/{episode}/{frame}.npz` (GT masks by object name) plus `meta/taskspec.json`

Painting happens at **load time** with mask-noise augmentation, so we never need to re-render.

**Container package** `rc_policy/` with `manifest.json` → `"entry_point": "rc_policy.main:RCPolicy"`:
- Loads everything from `/weights/{vla,perception,config.json}`, offline, no installs
- Memoises `(episode_id, step)`. Seeds all sampling from the hash of `(episode_id, step)`
- Must pass `rc_runtime --selfcheck` in the pinned image

## 4. Workstreams

Priorities: P0 = needed to score at all, P1 = needed to win, P2 = story and bonus. "Pre" = build before Saturday; "Sat" = needs the real engine.

| ID | Workstream | Owner | Pri | Pre-event deliverable (agents) | Acceptance test |
|---|---|---|---|---|---|
| W0 | Contract kit and local runner | Ian | P0 | `rc_policy/` skeleton, `manifest.json`, fake runner (300 steps, byte-identical retries, chunk semantics, 60 s budget, unknown-field rejection) | Selfcheck passes in `ghcr.io/lucasucal/rc-policy` (run on the Dell, Ubuntu laptop or Modal: the Mac has no Docker); fake runner passes with a dummy policy |
| W1 | EnvAdapter and MockCell | A | P0 | MuJoCo mock: UR arm + 2-finger gripper (Menagerie UR10e/UR5e + Robotiq 2F-85 as stand-ins), table, red/blue/green cups, can, bin; cameras top/wrist/left/right; GT segmentation; success functions for lift/pick/place/stack/tip/bin. `RcEngineEnv` stub that wraps `rc_engine.tasks.*` | `MockCellEnv` obs validates against the `/act` schema; 100 random resets without error; GT masks line up with renders |
| W2 | Oracle skills and DataFactory | A | P0 | Damped-least-squares IK (as in the organisers' `train/oracle.py`), skills approach / grasp / lift / carry / place / release / tip / stack, TaskSpec-driven; **agent-compiled oracles** for new tasks (a coding agent composes skills from the task text and the privileged-state API; accepted at ≥ 90% over 20 seeds; see RAPID and AdaRSI); DR config (light, textures, camera pose ±2 cm/±3°, JPEG, object pose and colour); DART noise; success filter; quality gate (no regrasp, no stall >1 s, no early stop, rules à la the 35-rule audit); LeRobot writer | Oracle ≥ 90% success per family on the mock; factory ≥ 200 episodes/h per process; gate rejects injected bad episodes |
| W3 | Trainer on Modal | B | P0 | Modal apps for SmolVLA (full FT), π0.5 (LoRA and full, bf16), ACT; dataset on a Modal volume; checkpoint → public HF repo layout `/weights/vla`; offline-load test in the pinned image (π0.5 tokenizer: see INTEL Q4) | A 200-step smoke run of each backbone on a public LeRobot dataset; the checkpoint loads with `--network none` |
| W4 | Flywheel (oracle-DAgger and RSI, SimPT design) | Ian | P0 | Round controller: roll out the student (β-mixed with the oracle) → oracle labels every visited state → failure mining with a **progress graph** of stages from privileged state (reach, grasped, lifted, over target, placed) and a snapshot per stage; the oracle recovers from the *most advanced* stage first and falls back to earlier ones (SimPT 2610.29161) → aggregate → fine-tune → open-loop eval → closed-loop eval → gate → promote. **GUILD-style allocation**: each round splits the oracle budget by family weakness. Optional **RECAP-lite** quality token per segment. Ledger JSON per round. Port the design of the PiPER post-training pipeline (gate, ledger, held-out set, promote-best) | On the mock with an ACT student, 3 automatic rounds raise closed-loop success monotonically, with no human input |
| W5 | Grounded masking | C | P1 | (a) Offline instruction → TaskSpec parser (closed vocabulary + regex noun fallback; no LLM API). (b) Benchmark segmenters on accuracy and latency: SAM3 text prompt (if licence and access allow), SAM2 + OWLv2, Florence-2, Grounding-DINO-tiny, LiquidAI LFM3-VL-2B as a box grounder (check its licence), colour heuristics. (c) Detect on the first frame, then track cheaply (a TARS-style CPU tracker or SAM video propagation). (d) `paint()` + mask-noise augmentation (erode/dilate, dropout, shift). (e) Reverse-video autolabel tool for the provided tele-op set *if it is real footage* | Chosen segmenter ≥ 0.8 IoU on mock GT masks; first frame ≤ 2 s, later frames ≤ 30 ms on an H100 proxy; a train/infer parity test proves byte-identical paint |
| W6 | Inference wrapper and ChunkScheduler | B | P1 | Chunk length adaptive by phase: long (12–16) in free space, short (2–4) near contact or while the gripper changes, decided by gripper state, distance from ee to target, and spread across 2 seeded samples (a cheap GeoAAC proxy). Overlapping-chunk blending or RTC (LeRobot has RTC). Safety: clip, grasp-confirm (hold until measured `gripper` stops changing), stall detection → re-plan | On the mock, adaptive chunking beats fixed-1 and fixed-16 on success at equal wall time; there are no contract violations over 1,000 calls |
| W7 | Robustness suite and checkpoint selector | C | P1 | Perturbation battery: lighting, textures, camera extrinsics, JPEG quality, 1–2-step action latency, gripper delay and slip, mass and friction, table height ±1 cm. Score = mean success on held-out perturbations. Report `Δ = clean − perturbed` per checkpoint | One command produces a table for N checkpoints; the selector picks the real-final checkpoint |
| W9 | Residual precision head (stretch, starts only after G3) | B + Ian | P2 | DICE-RL-style: the VLA stays frozen; a small residual MLP plus a critic is trained with sparse sim success reward on the grasp, stack and tip phases; the critic sees augmented images, the actor sees clean ones (2610.05994). Ship it inside `rc_policy` only if the organisers allow non-VLA parts (INTEL Q3); otherwise feed its successful rollouts back into W4 as DAgger data (REPAIR/PLD style) | Precision-phase success on held-out seeds rises with no drop on the other phases |
| W8 | Lab notebook and pitch | Ian | P2 | A static page built from the ledgers: episodes generated, DAgger rounds, success per round, masked vs unmasked, clean vs perturbed Δ, chunk ablation (numbers-first, in the style of the TARS and EVA slides) | Rebuilds in one command |

Optional extras, only if ahead: FLUX-generated table and background textures fed into DR (bounty
story for BFL); Project Sim assets for object variety; Cosmos Transfer on rendered frames (expensive);
BEHAVIOR-style per-family specialist checkpoints routed by `task_id`, with the generalist used for `hidden`.

## 5. The 24.5 h runbook, with decision gates

| Time | Do | Gate |
|---|---|---|
| Sat 09:30–12:00 | Kick-off: get answers to INTEL §6; clone the engine and runner; swap `MockCellEnv` → `RcEngineEnv`; check the oracle on the real tasks | Oracle running on the engine |
| 12:00–14:00 | **Baseline on the board**: SmolVLA fine-tuned on the provided tele-op set through our container. Factory starts producing oracle demos | **G0 (14:00)**: one scored submission exists |
| 14:00–17:00 | Oracle ≥ 90% per public family; factory at full rate on Modal/Spark; first SmolVLA run on oracle demos; segmenter chosen | **G1 (17:00)**: ≥ 2k clean demos; segmenter picked |
| 17:00–21:00 | π0.5 run #1 and SmolVLA run #2 in parallel; DAgger round 1 on the cheap student | **G2 (21:00)**: pick the backbone by closed-loop sim score on seeds held out from training |
| 21:00–03:00 | Automatic DAgger rounds 2–3 overnight (one person stays awake). Masked vs unmasked ablation. Chunk scheduler tuned | **G3 (03:00)**: best sim checkpoint submitted |
| 03:00–08:00 | Big-backbone run #2 on aggregated data; robustness suite on all candidates | **G4 (08:00)**: real-final checkpoint chosen by perturbed score |
| 08:00–12:30 | Final submissions; freeze at 11:30; notebook page; practise the 2-minute explanation | **G5 (11:30)**: frozen |

Compute rule: the FAQ implies only 2–3 big runs fit the budget. The flywheel iterates on the cheap
student (minutes per round); the big backbone trains only at G2 and after G3, on the aggregated data.

## 6. Rules for agents

- Each workstream works in its own folder under `rc/`. Never edit another stream's folder or `rc/common/` without posting on the team board first.
- Use uv for every Python environment; Python 3.12 to match the image. Code must run on **arm64 (GB10)** and amd64.
- Inference code may import only what the pinned image ships (INTEL §3). Run the selfcheck before claiming done.
- No network calls in `rc_policy/`. All weights go under `/weights`. Never commit weights, tokens or keys.
- Ask a human before spending Modal credits beyond smoke runs, and before pushing anything to a public HF repo.
- Commits credit the team members only (no AI co-author trailers).
- Every claim of "works" comes with the command and its output (success rate, seeds, wall time).
- Keep the organisers' rehearsal repos read-only references. They carry no licence, so re-implement rather than copy code.

## 7. Kick-off order for the agents (now → Friday)

1. W0 contract kit and fake runner (blocks everyone's testing)
2. W1 MockCell + EnvAdapter (blocks W2, W4, W6 and W7)
3. In parallel once W1 has a first version: W2 oracle and factory · W3 Modal trainers · W5 perception bench
4. W4 flywheel on the mock with an ACT student
5. W6 chunk scheduler · W7 robustness suite · W8 notebook
6. Friday evening dry run: mock → factory → train (tiny) → container → fake runner → ledger → page, end to end
