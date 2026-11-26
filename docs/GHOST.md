# GHOST v1: Goal-Highlighted Observations for Sim-to-real Transfer

The engineering spec every workstream builds against. It replaces the earlier "masked VLA + DAgger" plan.
`docs/BRIEF.md` keeps the workstream history, and `PLAN.md` is the human-readable version of this file.

## 1. Audit of the previous plan (what was wrong, what changed)

| # | Problem in v0 plan | Fix in GHOST v1 |
|---|---|---|
| 1 | Ten workstreams for four people in 24.5 h | Five owners on one critical path (section 6); W8/W9 become stretch work |
| 2 | Masking is not new (TARS and SST did it in Shanghai), and hidden tasks relied on parsing language | **Goal-diff grounding plus a ghost overlay**: the goal image says *what* moves and *where to*, so no language is needed |
| 3 | Training on GT masks but inferring on SAM 3 masks gives a train/test mismatch | **Segmenter-in-the-loop training**: training views are painted from the *same* SAM 3 pipeline run on sim renders. GT only measures segmenter error and calibrates mask-noise augmentation |
| 4 | Fixed chunk rules | **Phase head** trained on free sim stage labels (progress graph) sets the chunk horizon and gates gripper events |
| 5 | "Pick the checkpoint by perturbation" was vague | **Reality Gap Forecaster**: calibrated per-checkpoint forecast of real success with an interval, *registered before the final*, which matches the event's Δ-reality column |
| 6 | Real 2F-140 is slower and grasps "are configured to slip" | Grasp-confirm guard in the safety layer, slip DR in the sim, and **regrasp recovery demos** from the oracle |
| 7 | SAM 3 every step is too slow at 20 Hz | SAM 3 at step 0 and on events (grasp, release, every N steps); cheap mask propagation in between |
| 8 | Language-only conditioning for 11+ task variants | The painted view makes the task *object-agnostic* ("move the highlighted thing onto its ghost"). One policy covers lift, pick, place, stack and tip |

## 2. The pipeline

```
 judged /act envelope ──► GROUND ──────────────► PAINT ─────────────► POLICY ─────────► CHUNK+SAFETY ──► reply
 (3 views + wrist,        SAM 3 text prompts      background ×0.15     SmolVLA (student)  phase head picks
  instruction, goal,      + goal-image diff       + desaturate          π0.5 (final)       1–16 steps; clip;
  proprio)                + robot mask            target outline A      painted 3rd-person grasp-confirm;
                          (step 0 + events,       destination outline B + raw wrist        regrasp trigger
                           propagated between)    GHOST = target's      + proprio
                                                  goal appearance at    + grounded text
                                                  its goal location     ("[red cup] → [green plate]")
```

### 2.1 GROUND (rc/perception)
- **Text route**: parse the instruction into a target phrase and a destination phrase (closed vocabulary first, then a regex noun-phrase fallback). SAM 3 promptable concept segmentation on each third-person view gives the target and destination masks.
- **Goal route (new)**: SAM 3 segments the same concepts *and* all objects ("object" prompt) in the current view and in the goal image. Instances are matched across the two by appearance and colour. An instance that **moved** between current and goal is the target; its goal-image mask is the **ghost**; whatever sits under or around the ghost is the destination.
- **Consensus**: when both routes run, the target is the instance both agree on. If they disagree, the goal route wins on *what* and the text route on *which noun* (logged as low confidence).
- **No goal image** (it may be absent on the real arm): the ghost is *synthesised*. The target silhouette is translated to the destination centroid (lifted for `lift`, rotated 90° for `tip`). Training mixes both ghost sources, so the policy never depends on the goal image being there.
- **Robot mask**: SAM 3 "robot arm" plus "gripper". The robot always stays visible, because the policy servoes against its own hand.
- **Timing**: full SAM 3 at step 0. Re-ground on gripper events (close/open detected from proprio) and every 40 steps. Between those, masks are propagated: the target mask follows the gripper's image motion once grasped, and static masks stay fixed.
- **Backends**: `sam3` (transformers 5.22 `Sam3Model`, in the judged image), `gt` (sim truth, for measurement only), `color` (HSV fallback, CPU-cheap). Same output type: `rc.common.types.Grounding`.

### 2.2 PAINT (rc/perception/paint.py, ONE function for training and inference)
- Background: ×0.15 brightness, 70% desaturated (SST used ×0.1; we keep a little context for depth cues).
- Target: original pixels plus a 2 px cyan outline. Destination: original pixels plus a 2 px yellow outline.
- Robot: original pixels.
- Ghost: the goal-image pixels of the target, alpha 0.5, at the goal location, with a 2 px magenta outline.
- Wrist camera: raw in v1. Experiment: the same paint driven by wrist-projected masks.
- Mask-noise augmentation *during training only*: erode/dilate ±3 px, 5% drop of a whole mask for one step, ±4 px shift. Its magnitudes are calibrated from measured SAM 3 vs GT error in the sim.

### 2.3 POLICY (rc/policy)
- **Student**: SmolVLA (450M), fine-tuned in minutes to an hour per flywheel round.
- **Final**: π0.5 (3.6B) trained on the aggregated, painted data, at most twice.
- **Inputs**: painted overhead/left/right, raw wrist, 20-d proprio, grounded text such as `"pick [red cup] → place on [green plate]"`.
- **Output**: absolute joint targets (6) and gripper, converted to clipped `joint_delta`.
- **Phase head**: a 2-layer MLP on the VLA's pooled features plus proprio, trained on stage labels from the sim progress graph. Output is a phase distribution.
- **Baselines kept for ablations**: ACT (same inputs), and `geom`, a SAM 3 + calibrated-camera + IK scripted policy. `geom` also serves as Plan B if scripted components are allowed.

### 2.4 CHUNK + SAFETY (rc/policy/chunker.py, safety.py)
- **Horizon by phase**: transport 16, approach 12, pre-grasp, place and release 4, during a gripper event 2. Scaled down further when two seeded flow samples disagree, a cheap version of GeoAAC.
- **Grasp-confirm**: after a close command, hold the arm until the measured gripper opening stops changing (at most 10 steps).
- **Slip detection**: the phase says "transported" but the gripper is fully closed, or the target has stopped following the gripper. Trigger a regrasp by forcing the phase back to "pre-grasp".
- **Clipping and memo**: clip to ±0.05, keep within the workspace box, memoise `(episode_id, step)`, and seed all sampling from it.

## 3. Data engine (rc/sim, rc/oracle, rc/data, rc/flywheel)
- **MockCell** (pre-event stand-in for `rc_engine`): MuJoCo UR10e (same reach class as the UR12e) + Robotiq 2F-85 stand-in. Task families matching the organisers' ids, 4 cameras plus goal renders, GT segmentation, snapshot/restore, `DRConfig`.
- **Oracle**: privileged closed-loop IK waypoints, a skill library (approach, grasp, lift, carry, place, release, tip, stack, **regrasp**), and a **progress graph** with a snapshot per stage. On Saturday, a coding agent writes oracles for new tasks ("agent-compiled", accepted at ≥ 90% over 20 seeds).
- **Factory**: oracle × DR × DART noise × slip injection. Quality gate. LeRobot v3 dataset with raw views, painted views (segmenter-in-the-loop), GT masks, stage labels and the grounding source.
- **Flywheel (SimPT-style)**: roll out the student, the oracle labels every visited state, and on failure it recovers from the most advanced snapshot first, then falls back to earlier ones. GUILD allocation by family weakness. Optional RECAP-lite quality token. Ledger per round, posted to the portal.

## 4. Reality Gap Forecaster (rc/robust)
- **Battery**: perturbation axes approximating the real cell.
  - Camera extrinsics ±2 cm/±3°, intrinsics ±5%, white balance and exposure, JPEG 60–90, sensor noise
  - Action latency 0–2 steps, gripper speed ×0.5, friction ±30%, table height ±1 cm
  - SAM 3 grounding instead of GT, distractor objects
- **Model**: success under each axis, combined with per-axis weights (the expected real shift on each axis is a prior we set, then tune once the real arm is seen at the final) → forecast mean and 80% interval.
- **Selection**: the real-final checkpoint is the one with the best *lower bound*, not the best clean sim score.
- **Pitch**: post the forecast on the portal (and the team board) before 15:00 Sunday, then compare with the real score. "We predicted our own reality gap" is the event's theme.

## 5. Stretch (only after gate G3)
- DICE-RL-style residual precision head on grasp, stack and tip. The VLA stays frozen; a residual MLP and a critic train on sparse sim success, with augmentation on the critic only. This is aimed at the organiser's own research interest.

## 6. Owners on the day (critical path)

| Owner | Folders | Saturday job |
|---|---|---|
| Sim lead | `rc/sim`, `rc/oracle`, `rc/data` | Swap MockCell for `rc_engine`; oracle ≥ 90% per family; factory running |
| Perception lead | `rc/perception` | SAM 3 grounding on real engine renders; measure error; calibrate noise |
| Training lead | `rc/train`, `rc/flywheel` | SmolVLA rounds, π0.5 runs on Modal, ledger |
| Ian (lead) | `rc/policy`, `rc/runner`, `rc/robust`, `submission/`, `portal/`, docs | Submissions, gates, forecaster, story |

## 7. Measurable claims we will show
1. Grounding accuracy of SAM 3 vs GT in the sim (IoU, target-identity accuracy), text route vs goal route vs consensus.
2. Policy success with raw views, painted views, and painted views plus ghost: clean, and under the perturbation battery.
3. Flywheel curve: success per round, plus human labels used (zero).
4. Chunking: phase-adaptive vs fixed-1 vs fixed-16 at equal wall time.
5. Forecast vs actual real score.
