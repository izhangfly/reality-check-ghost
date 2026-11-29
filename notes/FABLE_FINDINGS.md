# Judge-vs-harness findings (Tejas's agent, "Fable hidden-fix"), 29 Nov 01:30-03:20

Scope: the gap between our harnesses (a fresh policy per episode, in-process) and the judge (official runner,
4 reps per task through one policy server after 3 warm-up `/act` calls). All measurements below use the official
runner + engine b19c5a6 + image rc-policy v13 on Modal (`tools/champion_gate_modal.py` with the per-rep restart
option added in this branch), weights HF 3e3a6a1. Stand-in tasks are our own (`configs/champion_gate/standins`).
Nothing here uses hidden task ids, names or per-task scores as an input.

Each item says whether it is **measured**, **reported by someone else**, or a **hypothesis**.

## 1. Episode-state leak across reps (audit #15) - measured, fixed

- Mechanism (code reading, `rc/perception/fastener_source.py`, `rc/oracle/fastener_teacher.py` release): the
  engine ends a rep the moment it succeeds; the teacher sends `RELEASED` only after the gripper opens and a hold.
  So a *successful* rep leaves either `held = pK` (no periodic refresh in the next rep until its first grasp) or
  a queued `released` hint (at step 1 of the next rep, part `pK`'s track is written onto the palm's xy at home).
  Part names `p0..pN` are reused every rep. Harnesses that build a new Estimator per episode cannot see it.
- Measured, same 32 scenes per arm (8 stand-ins x 4 reps, seeds 7310-7383, one eval rep per task with the tripod
  at the 5 cm bound, L40S):

  | arm | mean pts | success |
  |---|---|---|
  | sequential, build-sub15L 5f29189 (as judged) | 78.18 | 27/32 |
  | fresh policy server per rep, build-sub15L | 82.44 | 28/32 |
  | sequential + reset (ee19d4c) | 82.38 | 28/32 |

  Judge-only failures fixed: `v4_44_multi2o_0` seeds 7371 and 7373 (7.5 pts, doneness 0.5, step limit, vs ~91 /
  ~79). Judge-only slowdowns fixed: on-bolt washer 7351 (780 vs 249 steps), 7353 (497 vs 208). The 16 single-part
  tray reps are identical in all arms.
- Fix: `Estimator._reset_episode()` (ee19d4c, shipped in SUB14LR / SUB17 as 3316646) and, on top,
  `perception.new_episode()` called by the policy on a new episode id or step 0, which builds a new Estimator
  (57c0c66). 57c0c66 replayed on slice B: 69.57 vs fresh 69.66 vs sequential baseline 59.57. On top of SUB17
  (branch `fable-sub18-candidate` @ 29ab118) it is a no-harm change: 23 of 24 sequential reps identical to SUB17
  to 0.1 pt and to the step; the one differing rep was a transport timeout on the SUB17 arm (section 2).
- Test: `tests/test_perception_episode_reset.py` (7 pass; 5 fail with `RC_EPISODE_RESET=0`).
- Judged outcome (reported on the board, not measured by me): SUB14LR (with the reset) did not move hidden 3 / 4. So the leak is real and fixed, but it is
  **not** what loses those reps.

## 2. `policy_timeout` is a lost TCP connect, not compute - measured

- 64 sequential b&n reps (7004-7007 x16, SUB17 4041c08, L40S) with the transport error captured and a
  stack-dump watchdog inside the policy: one rep lost (7006, step 164). The runner recorded `ConnectTimeout`,
  5001 ms, single attempt; read timeout for that call was 87.7 s; policy process alive. The watchdog dump 4.3 s
  into the wait shows no request in `act()` and only the server's main thread idle in `select()`. The server
  logged exactly the completed calls. The other 63 reps are step-identical; slowest `/act` 697 ms.
- Why it bites: the image's `rc_runtime` server is a `ThreadingHTTPServer` whose handler sets
  `close_connection = True`, so every `/act` is a new TCP connection (~1,200 per rep). In judged mode
  `rc_runner` uses connect timeout 5 s, `retries=0`, and reports any httpx transport error as `policy_timeout`.
- Rate across all my runs: 4 lost connects in about 181,000 `/act` calls (about 1 in 45,000). For a 24-rep
  submission that is at least one lost rep roughly 1 time in 4 to 5, at random. Earlier hits: `v4_45` seeds 7381
  (step 356) and 7380 (step 289), `v4_44` seed 7372 (step 236); each ran 5.1-5.8 s longer than its steps explain.
  The judged SUB14LR b&n loss (step 206) and its gate's 7004 (step 204) have the same signature (reported by the
  orchestrator; I did not see those logs).
- Not caused by our policy: a compute guard would not help.
- Options, **none built**: (a) `action_chunk` of k (contract allows 1-16) cuts connections by k, but the teacher
  is closed-loop per step, so it needs its own A/B; (b) the contract's entry-program form allows our own
  keep-alive server (~1 connect per rep), which replaces the server in the judged path and needs a full gate;
  (c) report it to the organisers as a runner defect (a human decision).
- Unexplained: all six known hits fall at steps 164-356 of a rep. I could not observe below the socket.
- Correction of my own earlier statements: I first called the first hit a one-off container hiccup, then quoted
  "about 6% per rep on `v4_45`". Both were wrong; the rate above replaces them.

## 3. RC_CALIB_WIDE2 on on-bolt washers (SUB16 aef71ab vs SUB17 4041c08) - measured, small n

- The two built trees differ in one file (`vision.py`). A third arm, the SUB17 tree with `RC_CALIB_WIDE2=0`,
  equals the SUB16 tree on 24 of 24 reps, so the flag is a clean switch and runs are deterministic across L40S
  containers: every difference below is caused by WIDE2.
- `v4_26` (washer_m16 on bolt_m16), seeds 7000-7003 and 7350-7353: 11/16 in both arms. Public profile 7/8 -> 5/8
  (lost 7002, 7351; mean 69.4 -> 56.2). Eval profile 4/8 -> 6/8 (gained 7000, 7350, 7353, lost 7002; mean
  37.6 -> 62.6). Under the judged 3 public : 1 eval mix: 61.4 -> 57.8 pts per rep.
- `v4_28` public 7000-7003: 4/4 both, 82.8 -> 92.6. b&n 7004-7007: 4/4 both, within 1 pt.
- Reading: not a collapse; WIDE2 is not neutral on public-profile scenes of this form. With 8 scenes per cell the
  size and sign of the population effect are not established. Alex's `v4_26` s7000 regression was not
  reproduced on L40S (SUB17 passes 7000 on both profiles).

## 4. "RTX PRO b&n fails ~20%" - not reproduced on SUB17; explained by the leak (reported + my partial evidence)

- Strict-precision test, one RTX PRO 6000 Blackwell container, SUB17, policy restarted per rep: 7105, 7109, 7116,
  7122 and controls 7104, 7106 all pass (84-87 pts) both as shipped and with TF32 off + deterministic cuDNN.
  On byte-identical input images the detector differs by 2e-5 to 6e-5 in confidence and at most 0.005 px in box
  corners. `RC_FP32_STRICT` is not a fix. The same seeds on L40S land within a few steps and 0.1 pt.
- Hypothesis I posted: the 5/24 seen on SUB13b / SUB14L is the leak of section 1 (pre-reset builds run
  sequentially), not the GPU. **Confirmation is Antigone's, not mine** (board 7249944128, as relayed by the
  orchestrator): SUB14L seed 7122 = 7.5 / 1200 with `release_unseen(p0)` at tick 1; SUB17 = 84.4. My own
  reset-off / reset-on test on the RTX PRO was cancelled before it got a container, so I have no direct
  measurement of it.

## 5. Other results

- Raised-plane washer rescue (Antigone), ported as `fable-washer-plane-sub17` @ e15a2a7, default off
  (`RC_WASHER_SUPPORT_PLANE=1`): 18 of 18 off/on pairs identical on `v4_09`, `v4_21`, `v4_26`, `v4_28`. No harm, no
  benefit shown; her rescue scene is on a different stand-in and was not replayed. Not in any candidate.
- Match-guard stack + Gyro-3 blocked-descent, ported as `fable-sub18-guards` @ 649b3df. SUB17 has none of the
  sub15 matcher stack, so "the touched-only match guard" means #205 + `RC_LYING_REST` + `RC_MATCH_GUARD`.
  b&n 7001/7003/7005/7007 on both profiles: 8/8 in base, +guard, +guard+blocked-descent (guard arm step-identical
  to base on 7 of 8). Slice B with both on: gained `v4_26` 7351, lost `v4_28` 7360, not attributable. Left out of
  SUB18 by agreement.
- Deterministic stand-in failures seen on every arm and not investigated: `v4_45_multi2o_1` seed 7381 (public,
  0 at the step limit); `v4_26` on-bolt washer loses 5 of 16 reps on SUB17.
- Judged plan (`rc_runner/judged_plan.py`): seeds and the eval-rep index are a hash of the event secret and the
  task id, so every submission replays the same 4 scenes per task.

## 6. What this does and does not say about hidden 3 / 4

Not explained by anything above. The leak is fixed and they did not move; the transport loss is random and they
are stable across submissions. What remains consistent with a stable one-rep loss is a deterministic failure on
one fixed scene per task (for example the eval-profile rep, where the tripod calibration work is aimed).

## 7. Mistakes and limits of this work

- Two in-process trace runs (RTX PRO and L40S) crash-looped for about 17 minutes because I did not pass the
  engine's `PUBLISHED_FROM` marker; no data, about $1.7 wasted, and an RTX PRO container tied up. The
  perception-vs-truth trace I announced for seed 7116 therefore does not exist.
- One launch failed on a shell quoting error; one arm of the guard A/B died on Modal's app-create rate limit and
  I noticed late; a first attempt at the candidate branch silently did nothing and I briefly ran tests on the
  wrong branch.
- Most comparisons use 8-32 scenes per arm on L40S, in separate containers. They show collapses and exact
  identities well; they cannot rank small effects.
- Modal spend: my own estimate from container minutes, about $21 of a $26 cap; I did not read it off a bill.

## Branches

| branch | head | content |
|---|---|---|
| `fable-hidden-fix` (PR #233, base build-sub15L) | this file's commit | reset + new Estimator per episode, test, harness restart option, trace default off |
| `fable-sub18-candidate` | 29ab118 | 4041c08 (SUB17) + 57c0c66 |
| `fable-sub18-guards` | 649b3df | candidate + match-guard stack + Gyro-3 guards (default off) |
| `fable-washer-plane-sub17` | e15a2a7 | 4041c08 + Antigone's washer support plane (default off) |
