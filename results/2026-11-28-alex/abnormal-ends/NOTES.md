# Abnormal hidden endings (#92): official-runner replay of sub3

Sub3 (d14cf01 + kestrel-loop 7f85d5c) scored 47.49. Its hidden `ended_early` (aggregate) was `policy_timeout` = 2 and
every other category 0.

## How the runner ends a rep as policy_timeout (pack 60b22ac)
- `rc_runner/episode.py` `_bounded_act` sends each /act with `timeout = remaining /act budget` (connect timeout
  `min(5 s, ...)`), `retries=0`. That per-request `httpx.Timeout` replaces the 10 s `--act-timeout` default.
- So a slow call on its own does NOT end a rep as `policy_timeout`. It uses up budget, and a call that runs past the
  budget ends as `act_budget_exceeded` (0 on hidden).
- `policy_timeout` = an httpx `TransportError` before the budget runs out: connect (TCP + TLS handshake) over 5 s,
  or a connection closed or reset with no response.
- `rc_runtime` (pulled from the v13 image) is a `ThreadingHTTPServer` on HTTP/1.0, so every call opens a new
  connection. With `RC_POLICY_TLS_CERT/KEY` set (the judged path), the server does each TLS handshake in a new
  thread with `settimeout(5)`.

## Replay set-up
- Tools: `tools/abn_replay_modal.py`, a copy of `champion_gate_modal.py` that adds: N arms in parallel in ONE
  container, each with its own engine and policy; a TLS mode (`arm@tls`); and per-rep collection of the probe record.
- Probe: `tools/abn_probe.py`, measurement only, never shipped. It records per-call phase timers, a stack sampler for
  slow calls, accept->act latency, GIL gaps, gc pauses, thread counts, and the teacher events and plan.
- Analysis: `tools/abn_analyze.py`.
- Official engine + runner, rc-policy-v13 image, 90 s budget.
- Our own stand-ins only (hl1 / v4 / coverage_v1; <= 2 goals), fresh seeds 3400-3499, 3 public : 1 eval-like.
- Modal gave H100 (no RTX PRO 6000 capacity). With several arms in parallel, the timings include contention.

## 1. Three arms, same reps, same container (n=60 paired): `three_arm_n60.txt`
| arm | mean pts [95% CI] | success | zero reps (< 1 pt) |
|---|---|---|---|
| sub2 (a1194a8) | 16.0 [7.1, 24.8] | 9/60 | 35 |
| sub3 (d14cf01) | 24.2 [14.4, 34.0] | 15/60 | 22 |
| sub3 + #86 (27337d9 on d14cf01) | 36.7 [25.6, 47.8] | 23/60 | 13 |

Paired differences:
- #86 - sub3 = +12.5 [+4.3, +20.6] (11 better, 0 worse).
- sub3 - sub2 = +8.3 [+0.3, +16.2].

Zero reps by first mechanism (any-label counts in brackets):
| mechanism | sub2 | sub3 | sub3 + #86 |
|---|---|---|---|
| protective stop (pre-governor) | 23 | 0 | 0 |
| plan vs task mismatch (goal kits or count; planner or perception) | 1 [10] | 10 | 5 |
| touch reject -> "no other X candidate, goal skipped" | 0 | 6 [12] | 0 |
| ordered never-skip-ahead stuck | 0 | 1 [6] | 1 [2] |
| planner empty | 4 | 1 | 1 |
| branch-26 compute cap (lean) | 0 | 1 | 0 |
| policy_timeout / single /act > 10 s | 0 | 0 | 0 |
| other (step_limit, no flag) | 7 | 3 | 6 |

## 2. Per-phase max single /act (probe)
- Max single call per rep:
  - sub3: p50 0.94 s, p95 2.58 s, max 4.25 s.
  - #86: max 4.11 s.
  - sub2: max 4.63 s.
  - No call reached 5 s in 180 reps.
- Calls over 1 s (n=392), by dominant phase: full look / `estimate_scene` 145 (19 of them at step 0), `ctrl_step` 110.
- Hot frames:
  - Full looks: `vision.py:_fill_convex_hull_local` (228 samples) and `_connected_components`.
  - ctrl_step: `fastener_geom.rot_err` under `fastener_arm._dls/solve` (70 samples) and `arm.robot_spheres` (39).
- Every call over 3 s is in `fastener_teacher.orient_part` (IK solve x seeds + collisions). The wall-clock bound
  there checks between candidates only, so one candidate can push a call past it.
- /act total per rep: sub3 p50 19.8 s, p95 38.7 s, max 41.3 s. The branch-26 guard (35 s) fired a few times.

## 3. Transport probes and the deadline wrapper (`tls_deadline_n35.txt`, n=35 paired)
| arm | mean | policy_timeout | accept->act (TLS incl) max | GIL gap max | gc max | threads max |
|---|---|---|---|---|---|---|
| sub3 (HTTP) | 43.1 | 0/37 | 0.09 s | 0.36 s | 0.27 s | 53 |
| sub3 over TLS | 43.1 | 0/35 | 0.11 s | 0.31 s | 0.28 s | 53 |
| sub3 + deadline 3 s, TLS | 40.5 | **2/36** | 0.12 s | 0.21 s | 0.27 s | 54 |

- The two timeouts: `tr050_washer_hole` s3476 (step 76) and `tr006_bolt_bore` s3480 (step 233), in the same
  container. Their max /act was 0.51 s and 1.57 s, so these were fast calls.
- The policy log of that arm shows no handshake failure, no "client closed" line and no traceback. The deadline never
  fired, since no call was over 3 s.
- The runner messages were lost when the app was stopped.
- Verdict: the worker-thread wrapper is unsafe over TLS. It ships OFF (`RC_TEACHER_CALL_DEADLINE_S=0`) and must not
  be enabled.
- Sub3/sub4 create no threads of their own, so this race does not apply to them as shipped.
- What the replay shows: a threading change in the policy process can produce `policy_timeout` on the judged
  transport with no slow call.
- Plain sub3, over HTTP or TLS, never timed out here: 0 in 146 reps (plus 0 in 60 reps of sub3 + #86).
- Forcing the deadline to 0.5 s (4 paired reps, HTTP) capped every call at 0.51 s with no failures, so the
  hold/late-delivery path itself works.
