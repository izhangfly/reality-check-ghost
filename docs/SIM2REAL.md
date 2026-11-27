# Sim-to-real playbook: what goes into the policy, and why it doesn't cost sim score

The rule for everything here: either it only **widens the training distribution** (simulated scenes stay inside it,
so the sim score holds), or it's **inference-time logic that does nothing in a clean sim run** and only switches on
when something real goes wrong. Anything that measurably lowers the sim score is off by default.

Status: **measured** = numbers from rehearsal (cup lift, ACT, laptop). **Built** = code and tests, not yet
measured closed-loop. Numbers are successes on unseen layouts.

## 1. What the policy sees

| Technique | Why it helps on the real arm | Status |
|---|---|---|
| GHOST painting: background dimmed, target, destination and ghost outlined, robot kept | The real lab looks nothing like the sim render; painted views look similar in both | **Measured**: 7/20 painted vs 0/20 raw, same data |
| SAM 3 grounding, in every camera | Works on real images without fine-tuning | **Measured**: 3/10 live vs 4/10 with exact masks |
| Ghost drawn from the instruction when no goal image arrives | The real final may not send one | Built, half the training views use it |
| Wrist camera dropped | The one unpainted view, so the biggest render-vs-real gap | **Default, on a prior.** In sim, no difference beyond run-to-run spread: no wrist 37, 9, 6, 0 of 60; raw wrist 16, 6 |
| Wrist camera painted like the others (target, destination, gripper; no ghost) | Keeps the close-up of the grasp without the raw render | **Measured: no gain**, 3 and 11 of 60 vs 6 and 0 without a wrist on the same data. Off; would add a SAM 3 call per request (`factory --paint-wrist` if revisited) |
| Missing camera becomes a black frame | The real cell may have fewer cameras, or one may freeze | **Measured: not enough.** A missing camera drops the model to 0/20; train on exactly the real cell's cameras |

## 2. Training-time robustness (widens the distribution)

| Technique | Command | Status |
|---|---|---|
| Domain randomisation: lighting, textures, camera pose and field of view, friction, table height, image noise, distractors, JPEG quality, action latency, gripper speed | `factory --dr default` or `strong`, or `camera` (camera geometry pushed further) | Built. Camera preset: suggestive (camera shift 3/16 to 6/16, field of view 4/16 to 1/16) |
| Image augmentation: colour jitter and ±5° / ±5% affine | `train --augment` | Measured: no gain (5/20 vs 7/20; flat under camera and lighting changes). Off by default |
| View dropout: blank a random camera in 10% of samples | `train --view-dropout 0.1` | Measured: 1/20 with a camera removed (0/20 without dropout). Too weak at 10% |
| Proprio noise: real joint velocities are noisy, simulated ones aren't | `train --state-noise 1` | Built and verified (noise std matches design) |
| Disturbed demos (DART) and injected slips with regrasps | `factory --dart 0.003 --slip 0.2` | Built (slips fixed 26 Nov) |
| Mask errors like SAM 3's in training views | factory with `RC_VIEWS_BACKEND=gt` (calibrated noise), or `sam3` on a GPU | Built |
| Correction rounds (states the policy itself drives into, labelled by the expert) | `tools/overnight.sh` | Built; only after the student reaches the object (rehearsal: early rounds did nothing) |

## 3. Inference-time safeguards (no-ops in a clean sim run)

| Safeguard | Status |
|---|---|
| Grasp-confirm: after closing, wait for the slow 2F-140 to settle before lifting | Built |
| Joint-step clip (≤ 0.05 rad), workspace bounds, hold still on perception failure | Built |
| Re-ground when the target is lost (after 4, 8, 16, 32 steps), not while grasped | Built |
| Soft blending between consecutive action chunks (smooth on hardware) | Built |
| Re-planning frequency: shorter chunks keep the policy closed-loop | Measured: worse for ACT (5/20 and 4/20 vs 7/20). Adaptive stays |
| Retries answered identically (memoised by episode and step) | Built, part of the contract |

## 4. Choosing the real-arm model

- Real-arm checkpoint chosen separately from the sim submission (the organisers allow it).
- Reality-gap forecaster: every candidate is run under a pre-registered prior over real-cell differences, and the
  one with the best **lower bound** goes to the real arm, not the best sim score. Measured end to end.
- Sensitivity sweeps show what to fix: in rehearsal, camera pose and field of view hurt most.

## 5. Sunday checks on the real cell (if the organisers let us see anything before the final)

- From the first requests' logs: which cameras arrive, gripper reading direction (1 = open?), joint order, `ee_pos`
  frame (the palm, 0.107 m from the flange, in sim).
- If a camera is missing, the view-dropout model is the safer pick.

## 6. Not doing, and why

- Heavy randomisation that lowers the sim score: the qualifier is scored in sim.
- System identification or real-to-sim reconstruction: no access to the real cell before the final.
- World-action models: too slow for 20 Hz in the judged container.
