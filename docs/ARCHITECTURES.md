# Recent robot training and post-training architectures: what fits Reality Check

The question: which of the 2025–26 training and post-training recipes are worth building in **24.5 h with
4 people**, on a **UR12e sim → real** task, in a **judged container that is offline and ships only
`lerobot[smolvla,pi,diffusion]` 0.7.0** (INTEL §3)?

## 0. A signal about the judges

Desmond Zee designs the technical side of this hack. His public GitHub from Sep–Nov 2026:

| Repo | What he did |
|---|---|
| `desmondzee/dice-rl-wam` | **DICE-RL residual RL on a frozen LingBot-VA prior** (Robbyant's video-action model) on LIBERO-10, SFT then residual and critic MLPs, run on **Modal** |
| `FastWAM`, `FasterWAM` | Forks of **World Action Model** papers (2603.16666, 2608.04404) |
| `WAM-H3` | A WAM on the MiniMax-H3 33B omni-transformer, trained with LoRA on LIBERO |
| `ICL-so101` | Zero-WAM inference on an SO-101 MuJoCo model |
| `reality-check-demo` | The hack's own rehearsal (ACT → DAgger → perception + IK) |

So the people scoring "approach" care about **residual RL on frozen generative priors** and **world-action
models**. Whatever we build, the pitch should say where we sit relative to those two lines.

## 1. The map

| Family | Representative 2025–26 work | Core idea | In judged image? | 24 h cost | Verdict |
|---|---|---|---|---|---|
| Flow-matching VLA, SFT | π0.5 (`lerobot/pi05_base`, 3.6B), SmolVLA (450M); BEHAVIOR 1st place 2025/2026 (2512.06951, 2611.14432) | Behaviour-clone action chunks on a VLM backbone. BEHAVIOR's lesson: *undertraining* was the main loss, so train longer with less gradient noise | ✅ | Medium | **ADOPT**: backbone |
| Automated intervention post-training in sim | **SimPT** (2610.29161): privileged-state *progress graph*, stable snapshots, expert recovers from the most advanced stage possible, retrain, evaluate. Classic DAgger / HG-DAgger | The student fails, the expert corrects from where it failed, aggregate and retrain | ✅ (training-side) | Low | **ADOPT**: core flywheel (W4) |
| Guided collection | **GUILD** (2611.05368), **AdaRSI** probes (2610.20474) | Decide *what* to collect next from data-value estimates | ✅ | Low | **ADOPT**: allocation rule in W4 |
| Advantage-conditioned learning | **RECAP / π\*0.6** (2511.14759), RePO-VLA (2605.09410) | Label every transition good or bad (by value or advantage), condition the policy on it, ask for "good" at inference. Lets you train on failures too | ✅ (it is only a prompt or token) | Low–medium | **STRETCH-LITE**: a quality token in the prompt. Oracle and DAgger labels = good; student segments before failure = bad |
| Residual RL on a frozen prior | **DICE-RL** (2603.10263, the organiser's own repo), PLD probe-learn-distill, ResiP / Policy Decorator, **REPAIR** (2611.02777: distil RL specialists into the VLA for precision-critical phases) | Keep the VLA frozen; learn a small residual and critic with sim reward where the VLA is imprecise (grasp, stack, tip); then ship the residual or distil it back | ✅ (small MLP) | Medium–high | **STRETCH (best judge story)**: precision-phase residual after G3 |
| Noise-space RL | DSRL (steer the input noise of a frozen diffusion/flow policy with RL) | RL over the latent noise, leaving weights untouched; very sample-efficient | ✅ | Medium | Alternative to residual RL; pick only one |
| Full on-policy RL of the VLA | RLinf πRL / ReinFlow, SimpleVLA-RL, **RL-Co sim-real co-training** (2602.12628), hierarchical advantage weighting (2606.17043) | PPO/GRPO-style updates of the whole 3B flow policy in parallel sims | Training-side only | **High** (GPU-hours, infra) | **SKIP** the RL. Keep RL-Co's *anchor* idea: always mix the provided tele-op set into SFT batches |
| World Action Models | LingBot-VA (2601.21998), Fast-WAM, Faster-WAM, DreamZero, UniWALM, Rolling-WAM | Co-train video prediction with actions; Fast-WAM shows the benefit comes mostly from *training-time* video modelling | ❌ (not in image; heavy) | High | **SKIP**, but name it in the pitch as the next step |
| World-model RL | WoVR (in RLinf), VLA-RFT | Use a learned world model as the simulator for RL | — | High | **SKIP**: we have a real simulator |
| Sim-only VLA with privileged VQA | **SimVLA** (2610.11248): composed atomic-skill data plus *SimVQA* from privileged state, zero-shot sim → real | Keep language and visual grounding alive while training on sim actions | ✅ | Medium | **OPTIONAL**: only if hidden tasks depend on language grounding |
| Augmentation for post-training | "How (and How Not) to Use Data Augmentation in VLA Post-Training" (2610.05994) | For **RL**: augment the *critic* only; augmenting the actor collapsed training (+7.8 pts OOD for π0.5) | ✅ | Free | **ADOPT as a rule**: in residual RL, clean actor inputs and augmented critic. For SFT, domain randomisation stays in the data |
| Mid-level visual representation | MILER (2609.20747); TARS Qwen masking, SST SAM3 masking | Feed the policy a simplified, domain-invariant view | ✅ if the segmenter ships in `/weights` | Medium | **ADOPT**: W5 |
| Real-time and adaptive chunking | LeRobot **RTC**, **πR²** (2607.26055), **GeoAAC** (2609.20776), BEHAVIOR soft inpainting (predict 30, execute 26), async inference | Hide latency and stay reactive; vary the chunk horizon by phase or uncertainty | ✅ (RTC is in LeRobot) | Low | **ADOPT**: W6 |
| Agent-compiled experts | **RAPID** (2609.30249), AdaRSI, SimPT's *agent-compiled* progress graph | A coding agent writes or repairs the scripted expert for a new task | Dev-time only | Low | **ADOPT**: when a new task appears, an agent writes its oracle in minutes |
| Offline checkpoint proxies | Sensorimotor Alignment S² (2610.31670) | Rank checkpoints without rollouts | ✅ | Low | **OPTIONAL** (W7) |

## 2. The recommended stack, in one picture

```
SFT  (π0.5 or SmolVLA, chosen at G2; trained *long enough*, the BEHAVIOR lesson)
 ├── data: agent-compiled oracle demos × domain randomisation × DART noise     (W2, RAPID/AdaRSI)
 ├── + provided tele-op set mixed into every batch as an anchor                (RL-Co idea)
 ├── + automated intervention rounds: progress graph, snapshots, oracle recovery
 │     from the most advanced stage, GUILD-style allocation by weakness        (W4 = SimPT)
 ├── + optional quality token on every segment (good / bad)                    (RECAP-lite)
 └── inputs: masked third-person views + raw wrist (same paint())              (W5 = MILER/TARS/SST)
INFERENCE: RTC or adaptive chunk length (GeoAAC proxy), soft-inpainting overlap, safety layer   (W6)
SELECT:   real-final checkpoint by perturbed-sim score (+ S² as a tie-break)                    (W7)
STRETCH:  residual precision head (DICE-RL-style, critic-only augmentation),
          then ship it, or distil it back à la REPAIR/PLD                                       (W9)
```

## 3. Why this order (the reasoning)

1. **We have an exact expert**, so imitation with on-policy correction (DAgger/SimPT) gets far more per
   GPU-hour than RL. RL earns its place only where the expert is weak or where we want to optimise
   robustness directly, which is exactly what residual RL on precision phases targets.
2. **Real-final success depends on the visual gap and on contact timing**, not on squeezing the last sim percent.
   Masking, domain randomisation and robustness-based selection go after the real column. RECAP and residual RL go after the sim column.
3. **Only what runs offline inside the pinned image counts.** That rules out WAMs and GR00T for the judged
   policy, whatever their benchmark numbers.
4. **The story maps onto the judges' interests.** "We used the organisers' own lesson (BC drifts) and automated
   the fix (SimPT-style corrections with no human); then a DICE-RL-style residual for the precision phases"
   speaks directly to the person who designed the challenge.

## 4. Added to the BRIEF

- **W4** follows the SimPT design: a progress graph of stages from privileged state, snapshot per stage,
  recovery from the most advanced stage first, plus GUILD allocation and optional quality tokens.
- **W9 (new, stretch, after G3)**: a residual precision head. A frozen VLA plus a small residual MLP and critic,
  sparse sim success reward on the grasp, stack and tip phases, augmentation on the critic only, ships as part of
  `rc_policy` only if the organisers allow it (INTEL Q3). Otherwise its rollouts are distilled back into the VLA as extra DAgger data.
- **W2**: oracles for new tasks are *agent-compiled* (a coding agent writes the oracle from the task
  description, the privileged-state API and the existing skills library; accepted when ≥ 90% success over 20 seeds).

## Sources
- SimPT https://arxiv.org/abs/2610.29161 · GUILD https://arxiv.org/abs/2611.05368 · AdaRSI https://arxiv.org/abs/2610.20474
- DICE-RL https://arxiv.org/abs/2603.10263 · REPAIR https://arxiv.org/abs/2611.02777 · RECAP/π*0.6 https://www.pi.website/blog/pistar06 · RePO-VLA https://arxiv.org/abs/2605.09410
- RL-Co https://arxiv.org/abs/2602.12628 · RLinf https://github.com/RLinf/RLinf · SimpleVLA-RL https://github.com/PRIME-RL/SimpleVLA-RL
- Augmentation in VLA post-training https://arxiv.org/abs/2610.05994 · SimVLA https://arxiv.org/abs/2610.11248
- LingBot-VA https://arxiv.org/abs/2601.21998 · Fast-WAM https://arxiv.org/abs/2603.16666 · Faster-WAM https://arxiv.org/abs/2608.04404
- πR² https://arxiv.org/abs/2607.26055 · GeoAAC https://arxiv.org/abs/2609.20776 · LeRobot RTC https://huggingface.co/docs/lerobot/en/rtc
- BEHAVIOR 2025 https://arxiv.org/abs/2512.06951 · BEHAVIOR 2026 https://arxiv.org/abs/2611.14432 · S² https://arxiv.org/abs/2610.31670
- Organiser repos: github.com/desmondzee/{dice-rl-wam, FastWAM, FasterWAM, WAM-H3, ICL-so101}
